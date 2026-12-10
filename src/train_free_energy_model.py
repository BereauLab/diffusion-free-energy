import copy
import datetime
import hashlib
import json
import os
import pathlib
import random
from sched import scheduler
import time
from typing import Any, Dict, List, Optional

import h5py
import hydra
import numpy as np
import rootutils
import torch
import torch.optim as optim
from filelock import FileLock, Timeout
from omegaconf import DictConfig, OmegaConf
from scipy.integrate import simpson

from src.models.components.free_energy_model import ExcessFreeEnergyEnsembleModel, ExcessFreeEnergyGPModel, ExcessFreeEnergyModel
from src.utils.hash import gauge_checkpoint_name, hash_free_energy_config
from src.utils.uniform_sample import uniform_sample_polygon_2d

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def split_indices(n_total: int, validation_split: float = 0.1, num_data_points: Optional[int] = None,
                  subset_seed: int = 42):
    """Training / validation split of the (filtered) dataset.

    The validation set is always the first `validation_split` fraction of a seed-42 shuffle of the full
    dataset, independent of num_data_points and subset_seed, so validation losses stay comparable.
    The training set is the first `num_data_points` of the remaining points (all if None); for a fixed
    subset_seed, smaller caps are subsets of larger ones. subset_seed != 42 re-shuffles only the
    training pool (different subsets of the same size). Note: calls the global `random.seed(42)`.

    Returns (train_indices, val_indices, n_available_for_training).
    """
    indices = list(range(n_total))
    split = int(np.floor(validation_split * n_total))
    random.seed(42)
    random.shuffle(indices)
    val_indices, pool = indices[:split], indices[split:]
    if subset_seed != 42:
        pool = list(pool)
        random.Random(subset_seed).shuffle(pool)
    if num_data_points is not None:
        if num_data_points <= 0:
            raise ValueError(f"num_data_points must be positive, got {num_data_points}")
        if num_data_points > len(pool):
            print(f"WARNING: num_data_points={num_data_points} exceeds the {len(pool)} available training points "
                  "-- training on all of them")
    train_indices = pool[:num_data_points] if num_data_points is not None else pool
    return train_indices, val_indices, len(pool)


# finite-difference stencils (offsets in units of the step h, coefficients); order k approximates h^k f^(k)
FD_STENCILS = {
    1: ((0, -1.0), (1, 1.0)),
    2: ((-1, 1.0), (0, -2.0), (1, 1.0)),
    3: ((-1, -1.0), (0, 3.0), (1, -3.0), (2, 1.0)),
}


def smoothness_collocation_points(train_x: torch.Tensor, n_points: int) -> torch.Tensor:
    """Random points between training inputs: convex combinations of random pairs (covers the interior of
    the sampled domain in any dimension, also for non-rectangular sampling regions)."""
    n = train_x.shape[0]
    a = train_x[torch.randint(0, n, (n_points,), device=train_x.device)]
    b = train_x[torch.randint(0, n, (n_points,), device=train_x.device)]
    lam = torch.rand(n_points, 1, device=train_x.device, dtype=train_x.dtype)
    return lam * a + (1 - lam) * b


def finite_difference_smoothness(model, x: torch.Tensor, steps, lo, hi, order: int = 3, axis_weights=None):
    """Smoothness penalty sum_d w_d * mean_x (Delta_d^order f(x) / h_d^order)^2 ~ sum_d w_d <(d^order f / dx_d^order)^2>.

    steps: per-axis step h_d (<= 0 skips the axis); lo/hi: per-axis bounds, the stencil points are kept inside
    [lo, hi] by shifting x. order 3 penalises changes of curvature only (first and second derivatives stay
    unbiased); order 2 would bias curvature (Cv, spinodals) and order 1 slopes (mu, P, U) toward zero.
    """
    stencil = FD_STENCILS[order]
    o_min, o_max = min(o for o, _ in stencil), max(o for o, _ in stencil)
    total = x.new_zeros(())
    for d, h in enumerate(steps):
        if h <= 0:
            continue
        xd = x.clone()
        xd[:, d] = torch.clamp(xd[:, d], lo[d] - o_min * h, hi[d] - o_max * h)
        diff = 0.0
        for o, c in stencil:
            xs = xd.clone()
            xs[:, d] = xs[:, d] + o * h
            diff = diff + c * model(xs)
        w = 1.0 if axis_weights is None else float(axis_weights[d])
        total = total + w * (diff / h**order).pow(2).mean()
    return total


def write_model_info(model_path, info: dict) -> pathlib.Path:
    """JSON with the settings and data sizes of a saved free-energy model, next to the .pt file."""
    info_path = pathlib.Path(model_path).with_suffix(".json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2, default=str)
    return info_path

# this import registers custom omegaconf resolvers
import src.utils.omegaconf_resolvers
from src.models.diffusion_module import DiffusionModule
from src.utils import extras


def _train_single_model(
    free_energy_model,
    is_gp,
    nn_input,
    free_energy,
    train_indices,
    val_indices,
    volume,
    pressure_,
    internal_energy_,
    Cv_,
    gamma_v_,
    label="",
    num_epochs=100000,
    smoothness=None,
    derivative_weights=None,
    huber_delta=1.0,
):
    """Train one free-energy model (MLP via gradient descent, or GP via its own
    fit()) and return (best_model, best_val_loss, best_epoch).

    Called once for a single model, or once per ensemble member.

    smoothness: optional dict (weight, order, step_fraction, points[, axis_weights]) -- adds
    weight * finite_difference_smoothness at fresh random points between the training inputs every epoch
    (MLPs only; weight 0 or None leaves training unchanged).

    huber_delta: delta of the Huber loss on the free energy per volume (training and validation, i.e. also the
    choice of the best epoch); 1.0 (default) is quadratic for all usual residuals, ~0.03 makes the few extreme rows
    count only linearly. The pressure / internal-energy and penalty terms keep delta = 1.
    """
    criterion = torch.nn.HuberLoss()
    criterion_f = torch.nn.HuberLoss(delta=huber_delta)
    prefix = f"[{label}] " if label else ""

    if is_gp:
        free_energy_model.fit(nn_input[train_indices, :], free_energy[train_indices])

        free_energy_model.eval()
        with torch.no_grad():
            # validate a float64 copy: in float32 the prediction (a sum over all training points with large, nearly
            # cancelling weights) is dominated by round-off (~0.3 per volume for 8192 points); the saved model stays
            # float32 (to_float64() at evaluation, as in the notebooks)
            gp64 = copy.deepcopy(free_energy_model).to_float64()
            val_outputs = gp64(nn_input[val_indices, :])
            val_loss = criterion_f(val_outputs, free_energy[val_indices])
            del gp64

        best_model = free_energy_model
        best_val_loss = val_loss.item()
        best_epoch = 0
        print(f"{prefix}GP fit finished. Validation loss: {best_val_loss:.6f}")
        return best_model, best_val_loss, best_epoch

    optimizer = torch.optim.AdamW(
        free_energy_model.parameters(), lr=0.001, weight_decay=0.01
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10000, gamma=0.9)

    # training loop (num_epochs, default 100000)
    smooth_w = 0.0 if smoothness is None else float(smoothness.get("weight", 0.0))
    if smooth_w > 0:
        x_tr = nn_input[train_indices, :]
        s_lo, s_hi = x_tr.min(0).values, x_tr.max(0).values
        s_steps = [float(smoothness.get("step_fraction", 0.02)) * float(hi_ - lo_) for lo_, hi_ in zip(s_lo, s_hi)]
        s_order = int(smoothness.get("order", 1))
        s_points = int(smoothness.get("points", 1024))
        s_axis_w = smoothness.get("axis_weights", None)

    laplace_weight = 0.0
    internal_energy_weight = 0.0
    pressure_weight = 0.0
    deriv_rows = train_indices
    if derivative_weights is not None:
        # config options; only rows with finite, plausible pressure and internal energy enter these terms
        pressure_weight = float(derivative_weights.get("pressure_weight", 0.0))
        internal_energy_weight = float(derivative_weights.get("internal_energy_weight", 0.0))
        if pressure_weight > 0 or internal_energy_weight > 0:
            ok = derivative_weights["valid_rows"]
            deriv_rows = [i for i in train_indices if ok[i]]
            print(f"{prefix}pressure/internal-energy terms on {len(deriv_rows)} of {len(train_indices)} training rows "
                  f"({len(train_indices) - len(deriv_rows)} with non-finite or implausible values excluded)")
    isochoric_heat_capacity_weight = 0.0
    thermal_pressure_coefficient_weight = 0.0
    df2_d_rho2_weight = 0.0
    positive_isochoric_heat_capacity_weight = 0.0

    for epoch in range(num_epochs):
        free_energy_model.train()
        optimizer.zero_grad()
        outputs = free_energy_model(nn_input[train_indices, :])

        temp_strength = 1.0
        density_strength = 1.0

        loss = criterion_f(outputs*temp_strength*density_strength, free_energy[train_indices]*temp_strength*density_strength)
        last_loss = loss.item()

        add_to_print = ""

        if pressure_weight > 0:
            _loss = criterion(pressure_[deriv_rows], free_energy_model.pressure(nn_input[deriv_rows, :-1], nn_input[deriv_rows, -1]))
            loss = _loss * pressure_weight + loss
            add_to_print += f", pressure_loss: {_loss.item():.4f}"

        if internal_energy_weight > 0:
            _loss = criterion(internal_energy_[deriv_rows] / volume, free_energy_model.internal_energy(nn_input[deriv_rows, :-1], nn_input[deriv_rows, -1]) / volume)
            loss = _loss * internal_energy_weight + loss
            add_to_print += f", energy_loss: {_loss.item():.4f}"

        if laplace_weight > 0:
            # Laplacian of the model output
            def compute_laplace(model, x):
                x.requires_grad_(True)
                output = model(x)
                grads = torch.autograd.grad(outputs=output, inputs=x, grad_outputs=torch.ones_like(output), create_graph=True)[0]
                laplace = 0
                for i in range(x.shape[1]):
                    grad_i = grads[:, i].view(-1, 1)
                    second_grads = torch.autograd.grad(outputs=grad_i, inputs=x, grad_outputs=torch.ones_like(grad_i), create_graph=True)[0]
                    laplace += second_grads[:, i].view(-1, 1)
                return laplace
            laplace = compute_laplace(free_energy_model, nn_input[train_indices, :])
            _loss = criterion(laplace, torch.zeros_like(laplace))
            loss = loss + laplace_weight * _loss
            add_to_print += f", laplace_loss: {_loss.item():.4f}"

        if df2_d_rho2_weight > 0:
            df2_d_rho2 = free_energy_model.df2_d_rho2(nn_input[train_indices, :-1], nn_input[train_indices, -1])

            # calculate the min of 0 and df2_d_rho2
            min_df2 = torch.min(df2_d_rho2, torch.zeros_like(df2_d_rho2))

            # multiply by zero if T < 1.1
            min_df2 = torch.where(nn_input[train_indices, -1].view(-1, 1) < 1.1, torch.zeros_like(min_df2), min_df2)

            _loss = criterion(min_df2, torch.zeros_like(min_df2))
            loss = loss + df2_d_rho2_weight * _loss
            add_to_print += f", d2f_drho2_loss: {_loss.item():.4f}"

        if isochoric_heat_capacity_weight > 0:
            Cv_pred = free_energy_model.isochoric_heat_capacity(nn_input[train_indices, :-1], nn_input[train_indices, -1])

            # calculate the min of 0 and Cv_pred
            min_Cv = torch.min(Cv_pred, torch.zeros_like(Cv_pred))
            _loss = criterion(min_Cv, torch.zeros_like(min_Cv))
            loss = loss + isochoric_heat_capacity_weight * _loss
            add_to_print += f", Cv_loss: {_loss.item():.4f}"

        if smooth_w > 0:
            x_col = smoothness_collocation_points(x_tr, s_points)
            _loss = finite_difference_smoothness(free_energy_model, x_col, s_steps, s_lo, s_hi, s_order, s_axis_w)
            loss = loss + smooth_w * _loss
            add_to_print += f", smoothness: {_loss.item():.4g}"

        loss.backward()
        optimizer.step()
        scheduler.step()

        # validate
        free_energy_model.eval()
        with torch.no_grad():
            val_outputs = free_energy_model(nn_input[val_indices, :])
            val_loss = criterion_f(val_outputs, free_energy[val_indices])
            # print validation loss every 100 epochs
            val_loss_add = f", Val_Loss: {val_loss.item():.6f}"

            # save the best model
            if epoch == 0:
                best_val_loss = val_loss.item()
                best_model = copy.deepcopy(free_energy_model)
                best_epoch = epoch
            else:
                if val_loss.item() < best_val_loss:
                    best_val_loss = val_loss.item()
                    best_epoch = epoch
                    best_model = copy.deepcopy(free_energy_model)

        if (epoch + 1) % 100 == 0:
            print(f"{prefix}Epoch [{epoch + 1}/{num_epochs}], Loss: {last_loss:.4f}" + add_to_print + val_loss_add, end="\r")

    return best_model, best_val_loss, best_epoch


def train_free_energy_model(
    checkpoint_path: str,
    cfg: DictConfig,
) -> None:

    # an ensemble config (configs/free_energy_model/ensemble_*.yaml) carries a
    # `num_members` key alongside a `member` sub-config -- train_free_energy_model.py
    # detects that instead of instantiating cfg.free_energy_model directly, since an
    # ensemble is built from `num_members` independently-trained instances of `member`,
    # not from one hydra.utils.instantiate call.
    is_ensemble = "num_members" in cfg.free_energy_model
    if is_ensemble:
        num_members = cfg.free_energy_model.num_members
        member_cfg = cfg.free_energy_model.member
        prototype_model = hydra.utils.instantiate(member_cfg)
    else:
        prototype_model = hydra.utils.instantiate(cfg.free_energy_model)

    is_gp = isinstance(prototype_model, ExcessFreeEnergyGPModel)
    free_energy_cfg = cfg.free_energy_dataset

    hash_value = hash_free_energy_config(
        free_energy_cfg,
        cfg.get("mala_kappa", None),
        use_gauge=cfg.get("use_gauge", False),
        corrector_method=cfg.get("corrector_method", "mala_legacy"),
        ghmc_alpha=cfg.get("ghmc_alpha", 0.9),
        integrate_to_zero=cfg.get("integrate_to_zero", False),
    )

    equilibrium_steps = cfg.get("equilibrium_steps", 0)
    num_data_points = cfg.get("num_data_points", None)

    print("running with equilibrium steps: ", equilibrium_steps)
    if is_ensemble:
        print(f"running in ensemble mode with {num_members} members")

    h5_filename = f"dataset_added_properties_{hash_value}.h5" if equilibrium_steps == 0 else f"dataset_added_properties_{hash_value}_{equilibrium_steps}.h5"
    if cfg.get("endpoint_fep", False):
        h5_filename = h5_filename[: -len(".h5")] + "_fep.h5"
    if cfg.get("reweight_observables", False):
        h5_filename = h5_filename[: -len(".h5")] + "_rw.h5"
    if cfg.get("free_energy_error", False):            # dataset with per-row errors (add_props free_energy_error)
        h5_filename = h5_filename[: -len(".h5")] + "_err.h5"
    path = pathlib.Path(checkpoint_path)
    path_ = path.parent.parent / "free_energy_dataset_added_props"
    h5_path = path_ / h5_filename

    if prototype_model.num_species == 1:
        model_type = "pure"
    else:
        model_type = "mixture"

    with h5py.File(h5_path, "r") as f:
        Ns = f["data"][:, 0]
        temperatures = f["data"][:, 1]
        free_energies = f["data"][:, 2]
        if model_type == "mixture":
            concentration_1 = f["data"][:, 3]
            concentration_2 = f["data"][:, 4]
            pressures = f["data"][:, 5]
            internal_energies = f["data"][:, 6]
            Cvs = f["data"][:, 7]
            gamma_vs = f["data"][:, 8]
        else:
            pressures = f["data"][:, 3]
            internal_energies = f["data"][:, 4]
            Cvs = f["data"][:, 5]
            gamma_vs = f["data"][:, 6]

    # define concentration list should be a list of lists
    if model_type == "mixture":
        concentrations = [[c1.item(), c2.item()] for c1, c2 in zip(concentration_1, concentration_2)]
    else:
        concentrations = [[1.0] for _ in range(len(Ns))]

    upper_threshold = 500
    lower_threshold = -500

    print(f"Dataset has Size {free_energies.size} before removal")

    # if free energies are above threshold remove from dataset
    Ns = Ns[free_energies <= upper_threshold]
    temperatures = temperatures[free_energies <= upper_threshold]
    concentrations = [concentrations[i] for i in range(len(free_energies)) if free_energies[i] <= upper_threshold]
    pressures = pressures[free_energies <= upper_threshold]
    internal_energies = internal_energies[free_energies <= upper_threshold]
    Cvs = Cvs[free_energies <= upper_threshold]
    gamma_vs = gamma_vs[free_energies <= upper_threshold]
    free_energies = free_energies[free_energies <= upper_threshold]

    # if they are smaller than the threshold also
    Ns = Ns[free_energies >= lower_threshold]
    temperatures = temperatures[free_energies >= lower_threshold]
    concentrations = [concentrations[i] for i in range(len(free_energies)) if free_energies[i] >= lower_threshold]
    pressures = pressures[free_energies >= lower_threshold]
    internal_energies = internal_energies[free_energies >= lower_threshold]
    Cvs = Cvs[free_energies >= lower_threshold]
    gamma_vs = gamma_vs[free_energies >= lower_threshold]
    free_energies = free_energies[free_energies >= lower_threshold]

    print(f"Dataset has Size {free_energies.size} after removal")

    volume = prototype_model.volume

    print("Prepare data...")
    X = []
    Y = []
    concentration_list = []
    internal_energy_list = []
    pressure_list = []
    Cv_list = []
    gamma_v_list = []

    for i in range(len(Ns)):
        n = Ns[i]
        t = temperatures[i]
        f = free_energies[i]
        c = concentrations[i]
        i_e = internal_energies[i]
        p = pressures[i]
        cv = Cvs[i]
        gamma = gamma_vs[i]

        X_density = [n / volume * conc for conc in c]
        X.append([*X_density, float(t)])
        Y.append(-f / volume)  # divide by the volume minus because of integral convention
        concentration_list.append(c)
        internal_energy_list.append(i_e)
        pressure_list.append(p)
        Cv_list.append(cv)
        gamma_v_list.append(gamma)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # full-batch training tensors
    nn_input = torch.Tensor(X).to(dtype=torch.float32, device=device)
    free_energy = torch.Tensor(Y).to(dtype=torch.float32, device=device).view(-1, 1)
    internal_energy_ = (
        torch.Tensor(internal_energy_list).to(dtype=torch.float32, device=device).view(-1, 1)
    )
    pressure_ = torch.Tensor(pressure_list).to(dtype=torch.float32, device=device).view(-1, 1)
    Cv_ = torch.Tensor(Cv_list).to(dtype=torch.float32, device=device).view(-1, 1)
    gamma_v_ = torch.Tensor(gamma_v_list).to(dtype=torch.float32, device=device).view(-1, 1)

    # generate validation set
    validation_split = 0.1
    dataset_size = nn_input.shape[0]
    subset_seed = cfg.get("subset_seed", 42)
    train_indices, val_indices, n_available = split_indices(dataset_size, validation_split, num_data_points, subset_seed)
    print(f"Training on {len(train_indices)} of {n_available} available points "
          f"(num_data_points={num_data_points}, subset_seed={subset_seed}), {len(val_indices)} validation points")

    num_epochs = int(cfg.get("num_epochs", 100000))
    huber_delta = float(cfg.get("huber_delta", 1.0))
    if huber_delta != 1.0:
        print(f"Huber delta of the free-energy loss: {huber_delta}")
    smoothness = {
        "weight": cfg.get("smoothness_weight", 0.0),
        "order": cfg.get("smoothness_order", 3),
        "step_fraction": cfg.get("smoothness_step_fraction", 0.02),
        "points": cfg.get("smoothness_points", 1024),
        "axis_weights": cfg.get("smoothness_axis_weights", None),
    }
    if smoothness["axis_weights"] is not None:
        smoothness["axis_weights"] = list(smoothness["axis_weights"])
    # pressure / internal-energy terms (default off). Rows whose stored P or U is non-finite or implausibly
    # large (e.g. averages that include configurations with overlapping particles) are left out of these
    # terms only; they still enter the free-energy loss.
    max_abs = float(cfg.get("derivative_data_max_abs", 50.0))
    p_np = pressure_.detach().cpu().numpy().reshape(-1)
    u_np = (internal_energy_.detach().cpu().numpy().reshape(-1)
            / np.maximum(nn_input[:, :-1].sum(1).detach().cpu().numpy() * volume, 1.0))   # per particle
    derivative_weights = {
        "pressure_weight": cfg.get("pressure_weight", 0.0),
        "internal_energy_weight": cfg.get("internal_energy_weight", 0.0),
        "valid_rows": np.isfinite(p_np) & np.isfinite(u_np) & (np.abs(p_np) <= max_abs) & (np.abs(u_np) <= max_abs),
    }
    if smoothness["weight"] and smoothness["weight"] > 0:
        print(f"Smoothness penalty: {smoothness}" + (" (ignored by the GP model)" if is_gp else ""))

    print("Start Training...")

    if is_ensemble:
        members = []
        for i in range(num_members):
            print(f"\n=== Training ensemble member {i + 1}/{num_members} ===")
            member_model = prototype_model if i == 0 else hydra.utils.instantiate(member_cfg)
            member_model.to(device)
            trained, member_val_loss, member_epoch = _train_single_model(
                member_model, is_gp, nn_input, free_energy, train_indices, val_indices, volume,
                pressure_, internal_energy_, Cv_, gamma_v_, label=f"member {i + 1}/{num_members}",
                num_epochs=num_epochs, smoothness=smoothness, derivative_weights=derivative_weights,
                huber_delta=huber_delta,
            )
            print(f"Member {i + 1}/{num_members} finished: best validation loss {member_val_loss:.6f} at epoch {member_epoch}")
            members.append(trained)

        best_model = ExcessFreeEnergyEnsembleModel(members)
        criterion = torch.nn.HuberLoss(delta=huber_delta)
        best_model.eval()
        with torch.no_grad():
            val_outputs = best_model(nn_input[val_indices, :])
            best_val_loss = criterion(val_outputs, free_energy[val_indices]).item()
        best_epoch = None
        print(f"Ensemble validation loss (mean prediction): {best_val_loss:.6f}")
    else:
        prototype_model.to(device)
        best_model, best_val_loss, best_epoch = _train_single_model(
            prototype_model, is_gp, nn_input, free_energy, train_indices, val_indices, volume,
            pressure_, internal_energy_, Cv_, gamma_v_, num_epochs=num_epochs, smoothness=smoothness,
            derivative_weights=derivative_weights, huber_delta=huber_delta,
        )

    print("Training finished.")

    # validation loss with delta = 1 (the default loss) as well, comparable between models trained with any huber_delta
    best_model.eval()
    with torch.no_grad():
        eval_model = copy.deepcopy(best_model).to_float64() if hasattr(best_model, "to_float64") else best_model
        val_huber_delta1 = torch.nn.HuberLoss()(eval_model(nn_input[val_indices, :]).view(-1, 1).float(),
                                                free_energy[val_indices]).item()
        del eval_model

    # save the model
    save_path = path.parent.parent / "free_energy_models"
    os.makedirs(save_path, exist_ok=True)

    # check if .run_counter file exists
    run_counter_path = save_path / ".run_counter"
    if not run_counter_path.exists():
        with open(run_counter_path, "w") as f:
            f.write("1")
            counter = 0
    else:
        with open(run_counter_path, "r") as f:
            counter = int(f.read().strip())
        with open(run_counter_path, "w") as f:
            f.write(str(counter + 1))

    model_filename = f"{counter:02d}_free_energy_model_{hash_value}.pt" if equilibrium_steps == 0 else f"{counter:02d}_free_energy_model_{hash_value}_{equilibrium_steps}.pt"
    model_path = save_path / model_filename
    torch.save(best_model, model_path)
    print(f"Model saved to {model_path}, best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")
    info_path = write_model_info(model_path, {
        "model_file": model_filename,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint_path),
        "dataset_file": str(h5_path),
        "dataset_hash": hash_value,
        "equilibrium_steps": equilibrium_steps,
        "num_data_points": num_data_points,
        "subset_seed": subset_seed,
        "n_train": len(train_indices),
        "n_available_for_training": n_available,
        "n_val": len(val_indices),
        "validation_split": validation_split,
        "best_val_loss": float(best_val_loss),
        "huber_delta": huber_delta,
        "val_huber_delta1": float(val_huber_delta1),
        "best_epoch": best_epoch,
        "is_gp": is_gp,
        "num_epochs": num_epochs,
        "smoothness": smoothness,
        "pressure_weight": derivative_weights["pressure_weight"],
        "internal_energy_weight": derivative_weights["internal_energy_weight"],
        "derivative_data_max_abs": max_abs,
        "is_ensemble": is_ensemble,
        "dataset_flags": {k: cfg.get(k, None) for k in ("use_gauge", "corrector_method", "ghmc_alpha",
                                                         "integrate_to_zero", "endpoint_fep")},
        "free_energy_model": OmegaConf.to_container(cfg.free_energy_model, resolve=True),
        "free_energy_dataset": OmegaConf.to_container(cfg.free_energy_dataset, resolve=True),
    })
    print(f"Model info written to {info_path}")

@hydra.main(version_base="1.3", config_path="../configs", config_name="train_free_energy_model.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Entry point: train the free-energy surface for the run log_number.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # find checkpoint path
    log_number = cfg.get("log_number", None)
    assert log_number is not None, "log_number must be specified in the config."

    # find the folder in logs/train/runs/ that starts with the given log_number
    base_path = os.path.join(
        rootutils.find_root(__file__, indicator=".project-root"),
        "logs",
        "train",
        "runs",
    )
    matching_folders = [f for f in os.listdir(base_path) if f.startswith(f"{log_number}_")]
    if len(matching_folders) == 0:
        raise ValueError(f"No folder found starting with {log_number}_ in {base_path}")
    elif len(matching_folders) > 1:
        raise ValueError(
            f"Multiple folders found starting with {log_number}_ in {base_path}: {matching_folders}"
        )
    run_folder = matching_folders[0]
    # use_gauge: datasets sampled with the post-hoc fitted gauge checkpoint (src/learn_gauge.py); true or a gauge name
    checkpoint_name = gauge_checkpoint_name(cfg.get("use_gauge", False))
    path_checkpoint = os.path.join(base_path, run_folder, "checkpoints", checkpoint_name)

    train_free_energy_model(
        checkpoint_path=path_checkpoint,
        cfg=cfg,
    )

if __name__ == "__main__":
    main()
