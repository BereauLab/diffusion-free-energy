import hashlib
import os
import pathlib
import random
import time
from typing import Any, Dict, List, Optional

import h5py
import hydra
import numpy as np
import rootutils
import torch
from filelock import FileLock, Timeout
from omegaconf import DictConfig
from scipy.integrate import simpson

import torch._dynamo as dynamo
dynamo.config.capture_scalar_outputs = True
dynamo.config.capture_dynamic_output_shape_ops = True

from src.utils.hash import free_energy_dataset_filename, gauge_checkpoint_name, hash_free_energy_config
from src.utils.uniform_sample import uniform_sample_polygon_2d

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

# this import registers custom omegaconf resolvers
import src.utils.omegaconf_resolvers
from src.models.diffusion_module import DiffusionModule
from src.utils import extras

max_retries = 5
initial_delay = 0.5
backoff_factor = 2.0
max_delay = 10.0
jitter = 0.2


def realized_composition(N: int, N1: int) -> tuple:
    """Fractions (c1, c2) with exactly N1 particles of species 0 as built by DiffusionNet.sample,
    which assigns int(N * c1) particles to species 0 and the rest to species 1. c1 = N1 / N, nudged
    up by the smallest float step where floating point would make int(N * c1) round down to N1 - 1."""
    c1 = N1 / N
    while int(N * c1) < N1:
        c1 = float(np.nextafter(c1, 1.0))
    return c1, 1.0 - c1


def integrate_dlogz(d_log_z_mean, diffusion_steps: int, integrate_to_zero: bool = False) -> float:
    """Free energy from the mean TI integrand on the diffusion grid (Simpson's rule, dx = 1/diffusion_steps).

    Default: the integrand at t = 1, 1 - dt, ..., dt (diffusion_steps points), i.e. the integral over
    [dt, 1], which omits the last interval [0, dt] (the paper uses integrate_to_zero).
    integrate_to_zero: plus the integrand at t = 0 on the final samples (diffusion_steps + 1 points),
    i.e. the integral over [0, 1]; needs an even diffusion_steps for plain composite Simpson.
    """
    d_log_z_mean = np.asarray(d_log_z_mean)
    if integrate_to_zero:
        if diffusion_steps % 2:
            raise ValueError(f"integrate_to_zero needs an even number of diffusion_steps, got {diffusion_steps}")
        if len(d_log_z_mean) != diffusion_steps + 1:
            raise ValueError(f"expected {diffusion_steps + 1} integrand points, got {len(d_log_z_mean)}")
    return float(simpson(d_log_z_mean, dx=1 / diffusion_steps))


def integrate_dlogz_per_sample(d_log_z, diffusion_steps: int, integrate_to_zero: bool = False) -> np.ndarray:
    """TI integral of every sample's own trajectory: d_log_z has shape (integrand points, samples), the same grid
    as `integrate_dlogz`. Simpson's rule is linear, so the mean over samples equals `integrate_dlogz` of the mean
    integrand (the stored free energy), and std / sqrt(samples) is the standard error of that value."""
    d_log_z = np.asarray(d_log_z, dtype=np.float64)
    expected = diffusion_steps + 1 if integrate_to_zero else diffusion_steps
    if integrate_to_zero and diffusion_steps % 2:
        raise ValueError(f"integrate_to_zero needs an even number of diffusion_steps, got {diffusion_steps}")
    if d_log_z.shape[0] != expected:
        raise ValueError(f"expected {expected} integrand points, got {d_log_z.shape[0]}")
    return simpson(d_log_z, dx=1 / diffusion_steps, axis=0)


def sample_full_state_point(sample_polygon, x_range, volume: float) -> tuple:
    """sample_mode "full": (density, temperature) uniform in sample_polygon (vertices as
    [density, temperature], same as "liquid_gas"), mole fraction of species 0 uniform in x_range.

    Returns (N, temperature, (c1, c2)) with the *realized* composition N1 / N (N1 = round(x N)), so
    the stored concentration equals the simulated one (the "concentration" mode stores the requested
    value, which can be up to 1/N above the simulated int(N c1) / N)."""
    lo, hi = float(x_range[0]), float(x_range[1])
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"x_range must satisfy 0 <= lo <= hi <= 1, got {x_range}")
    rho_T = uniform_sample_polygon_2d(np.array(sample_polygon), 1)
    temperature = float(rho_T[0, 1])
    N = max(1, int(rho_T[0, 0] * volume))
    N1 = int(round(np.random.uniform(lo, hi) * N))
    return N, temperature, realized_composition(N, N1)

def create_free_energy_dataset(
    checkpoint_path: str,
    num_points: int,
    batch_size: int,
    num_batches: int,
    equilibrium_steps: int,
    free_energy_cfg: DictConfig,
    mala_kappa_cfg: Optional[DictConfig] = None,
    use_gauge: bool = False,
    corrector_method: str = "mala_legacy",
    ghmc_alpha: float = 0.9,
    integrate_to_zero: bool = False,
    free_energy_error: bool = False,
) -> None:
    """integrate_to_zero: evaluate the TI integrand also at t = 0 on the final samples and integrate
    over [0, 1] instead of [dt, 1] (see integrate_dlogz; needs even diffusion_steps, e.g. 50).
    Default False.
    free_energy_error: also store, per row i, the TI integral of every sample's trajectory
    ("ti_per_sample_<i>", see integrate_dlogz_per_sample) and its standard error of the mean
    ("free_energy_ti_sem", one value per row). Written to a separate file with suffix "_err" (same hash);
    the "data" layout is the same. Default False."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if integrate_to_zero and free_energy_cfg.diffusion_steps % 2:
        raise ValueError(
            f"integrate_to_zero needs an even number of diffusion_steps, got {free_energy_cfg.diffusion_steps}"
        )

    # load the model from checkpoint
    model = DiffusionModule.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.to(device)
    torch.set_default_device(device)
    net = model.net

    path = pathlib.Path(checkpoint_path)
    path = path.parent.parent / "free_energy_dataset"
    path.mkdir(parents=True, exist_ok=True)

    diffusion_steps = free_energy_cfg.diffusion_steps
    volume = free_energy_cfg.volume
    sample_polygon = free_energy_cfg.sample_polygon
    sample_mode = free_energy_cfg.sample_mode
    sample_mode_args = free_energy_cfg.sample_mode_args

    # create a hash for the h5 file based on the parameters
    hash_value = hash_free_energy_config(
        free_energy_cfg,
        mala_kappa_cfg,
        use_gauge=use_gauge,
        corrector_method=corrector_method,
        ghmc_alpha=ghmc_alpha,
        integrate_to_zero=integrate_to_zero,
    )

    mala_kappa_enabled = mala_kappa_cfg is not None and mala_kappa_cfg.get("enabled", False)
    h5_filename = free_energy_dataset_filename(hash_value, equilibrium_steps, free_energy_error)
    h5_path = path / h5_filename
    h5_lock_path = path / f"{h5_filename}.lock"

    for i in range(num_points):
        # sample parameters based on the sample_mode
        if sample_mode == "liquid_gas":
            # (density, temperature) uniform in sample_polygon
            temperature_and_N = torch.tensor(
                uniform_sample_polygon_2d(np.array(sample_polygon), 1)
            )

            temperature = float(temperature_and_N[0, 1].item())
            N = int(temperature_and_N[0, 0] * volume)
            concentration = sample_mode_args["concentration"]

            # Ensure N is at least 1
            if N == 0:
                N = 1
        elif sample_mode == "concentration":
            concentration_and_N = torch.tensor(
                uniform_sample_polygon_2d(np.array(sample_polygon), 1)
            )

            N = sample_mode_args["N"]

            temperature = concentration_and_N[0, 1]
            concentration_1 = concentration_and_N[0, 0]
            concentration_2 = 1.0 - concentration_1
            concentration = (float(concentration_1.item()), float(concentration_2.item()))

        elif sample_mode == "full":
            # density, temperature and composition (binary mixtures), see sample_full_state_point
            N, temperature, concentration = sample_full_state_point(
                sample_polygon, sample_mode_args["x_range"], volume
            )

        else:
            raise ValueError(f"Unsupported sample_mode: {sample_mode}")

        d_log_z_list = []
        energy_list = []
        last_positions = []
        last_species = []

        for j in range(num_batches):
            print(
                f"Point {i+1}/{num_points}, Batch {j+1}/{num_batches}, Temperature: {temperature:.4f}, N: {N}, Concentration: {concentration}",
                end="\r",
            )

            sample_kwargs = dict(
                concentration=concentration,
                temperature=temperature,
                return_everything=True,
                equilibrium_steps=equilibrium_steps,
                use_adaptive_step_size=False,
                adaptive_snr=0.16,
                only_last_timestep=False,
                corrector_method=corrector_method,
                evaluate_final=integrate_to_zero,
                mala_init_dt=1e-5,
                mala_target_accept=0.574,
                ghmc_alpha=ghmc_alpha,
            )
            if mala_kappa_enabled:
                rho = N / volume
                sample_kwargs["mala_kappa"] = (
                    mala_kappa_cfg.slope * (rho / temperature) + mala_kappa_cfg.intercept
                )

            output = net.sample(
                batch_size,
                N,
                diffusion_steps,
                **sample_kwargs,
            )
            d_log_z_list.append(output[6])
            energy_list.append(output[4][-1])

            positions = output[3][-1].view(batch_size, N, 3)
            last_positions.append(positions.detach().cpu())
            species = output[1].view(batch_size, N)
            last_species.append(species.detach().cpu())

        lock = FileLock(h5_lock_path)
        delay = initial_delay
        attempt = 0

        while attempt < max_retries:
            try:
                with lock.acquire(timeout=1):
                    with h5py.File(h5_path, "a") as f:
                        if "data" in f:
                            dset = f["data"]
                        else:
                            dset = f.create_dataset(
                                "data",
                                shape=(0, 3 + len(concentration)),
                                maxshape=(None, 5),
                                chunks=(64, 4),
                                dtype="f4",
                            )

                        # calculate free energy with the simpson integrator
                        d_log_z = torch.cat(d_log_z_list, dim=1).cpu().numpy()
                        d_log_z_mean = np.mean(d_log_z, axis=1)
                        free_energy = integrate_dlogz(d_log_z_mean, diffusion_steps, integrate_to_zero)
                        if integrate_to_zero:
                            f.attrs["integrates_to_zero"] = True

                        # append N, T, F (= -F_ex) [, c1, c2]
                        if isinstance(dset, h5py.Dataset):
                            dset.resize((dset.shape[0] + 1), axis=0)
                            dset[-1, 0] = N
                            dset[-1, 1] = float(temperature)
                            dset[-1, 2] = free_energy
                            if len(concentration) == 2:
                                dset[-1, 3] = concentration[0]
                                dset[-1, 4] = concentration[1]

                            f.create_dataset(
                                f"samples_{dset.shape[0] - 1}",
                                shape=(batch_size * num_batches, N, 3),
                            )
                            f[f"samples_{dset.shape[0] - 1}"][:] = torch.cat(last_positions, dim=0)

                            f.create_dataset(
                                f"species_{dset.shape[0] - 1}",
                                shape=(batch_size * num_batches, N),
                            )
                            f[f"species_{dset.shape[0] - 1}"][:] = torch.cat(last_species, dim=0)

                            if free_energy_error:
                                row = dset.shape[0] - 1
                                ti = integrate_dlogz_per_sample(d_log_z, diffusion_steps, integrate_to_zero)
                                f.create_dataset(f"ti_per_sample_{row}", data=ti)
                                if "free_energy_ti_sem" not in f:
                                    f.create_dataset("free_energy_ti_sem", shape=(0,), maxshape=(None,), dtype="f8")
                                sem = f["free_energy_ti_sem"]
                                old = sem.shape[0]
                                sem.resize((row + 1,))
                                sem[old:row] = np.nan        # rows without per-sample values (none in a fresh file)
                                sem[row] = ti.std(ddof=1) / np.sqrt(ti.size) if ti.size > 1 else np.nan
                        else:
                            raise TypeError(
                                "The 'data' object in the HDF5 file is not a resizable Dataset."
                            )
                attempt = max_retries  # Exit the retry loop after successful write

            except Timeout:
                # Could not acquire lock right now
                attempt += 1
                if attempt > max_retries:
                    print(f"[writer] failed to acquire lock after {max_retries} retries.")

                # compute sleep with jitter
                jitter_val = random.uniform(-jitter, jitter) * delay
                sleep_time = min(max(delay + jitter_val, 0.0), max_delay)
                print(f"[writer] lock busy — retry {attempt}/{max_retries} in {sleep_time:.2f}s")
                time.sleep(sleep_time)

                # increase delay for next attempt
                delay = min(delay * backoff_factor, max_delay)

    print("Finished creating free energy dataset.")


@hydra.main(version_base="1.3", config_path="../configs", config_name="free_energy_dataset.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Entry point: create the TI free-energy dataset for the run log_number.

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
    # use_gauge: sample with the post-hoc fitted gauge checkpoint (src/learn_gauge.py); true or a gauge name
    use_gauge = cfg.get("use_gauge", False)
    checkpoint_name = gauge_checkpoint_name(use_gauge)
    path_checkpoint = os.path.join(base_path, run_folder, "checkpoints", checkpoint_name)

    create_free_energy_dataset(
        checkpoint_path=path_checkpoint,
        num_points=cfg.num_points,
        batch_size=cfg.batch_size,
        num_batches=cfg.num_batches,
        equilibrium_steps=cfg.equilibrium_steps,
        free_energy_cfg=cfg.free_energy_dataset,
        mala_kappa_cfg=cfg.get("mala_kappa", None),
        use_gauge=use_gauge,
        corrector_method=cfg.get("corrector_method", "mala_legacy"),
        ghmc_alpha=cfg.get("ghmc_alpha", 0.9),
        integrate_to_zero=cfg.get("integrate_to_zero", False),
        free_energy_error=cfg.get("free_energy_error", False),
    )


if __name__ == "__main__":
    main()
