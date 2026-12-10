import os
import pathlib
import shutil
from typing import Optional

import h5py
import hydra
import numpy as np
import rootutils
import torch
from omegaconf import DictConfig

from src.utils.hash import free_energy_dataset_filename, gauge_checkpoint_name, hash_free_energy_config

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


def added_props_filename(
    hash_value: str,
    equilibrium_steps: int = 0,
    pa_hybrid_mutation_steps: Optional[int] = None,
    endpoint_fep: bool = False,
    reweight_observables: bool = False,
    free_energy_error: bool = False,
) -> str:
    """Name of the added-properties file; endpoint_fep=True appends "_fep", reweight_observables=True
    appends "_rw", free_energy_error=True appends "_err"."""
    if pa_hybrid_mutation_steps is not None:
        stem = f"dataset_added_properties_{hash_value}_pahybrid_m{pa_hybrid_mutation_steps}"
    elif equilibrium_steps == 0:
        stem = f"dataset_added_properties_{hash_value}"
    else:
        stem = f"dataset_added_properties_{hash_value}_{equilibrium_steps}"
    return (stem + ("_fep" if endpoint_fep else "") + ("_rw" if reweight_observables else "")
            + ("_err" if free_energy_error else "") + ".h5")


def _logmeanexp(a: torch.Tensor) -> float:
    return float(torch.logsumexp(a, dim=0) - np.log(a.shape[0]))


@torch.no_grad()
def endpoint_du(net, samples, species, temperature, device, chunk=64) -> np.ndarray:
    """du_j = E_LJ(x_j) - U(x_j, t=0) for every stored configuration (float64), U = net.energy / sigma(0) and
    E_LJ the model's own target system (box units, before any rescaling). exp(-du/T) are the weights that
    turn averages over the stored t = 0 samples into averages in the LJ ensemble (all equal for pinned models)."""
    dtype = next(net.parameters()).dtype
    samples = torch.as_tensor(np.asarray(samples), dtype=dtype)
    species = torch.as_tensor(np.asarray(species))
    T = float(temperature)
    out = []
    for k in range(0, samples.shape[0], chunk):
        pos, spec = samples[k : k + chunk], species[k : k + chunk]
        B, n = pos.shape[0], pos.shape[1]
        x = pos.reshape(B * n, 3).to(device)
        s = spec.reshape(-1).long().to(device)
        batch = torch.arange(B, device=device).repeat_interleave(n)
        t = torch.zeros(B, device=device, dtype=dtype)
        e_lj = net.get_energy_target_system(x, s, batch, t).double()
        u0 = (net.energy(x, s, batch, t, torch.full((B,), T, device=device, dtype=dtype)) / net.sigma(t)).double()
        out.append((e_lj - u0).cpu().numpy())
    return np.concatenate(out)


def weighted_observables(energies, pressures, du, temperature):
    """Pressure, internal energy, Cv and gamma_v as weighted averages with w_j = exp(-du_j / T) (the LJ
    ensemble from samples of the model at t = 0), plus the effective sample size (sum w)^2 / sum w^2.
    Configurations with zero weight (e.g. overlapping particles, huge du) do not contribute, even if their
    energy or pressure is not finite."""
    T = float(temperature)
    e, p, du = (np.asarray(v, dtype=np.float64) for v in (energies, pressures, du))
    lw = -(du - np.min(du[np.isfinite(du)])) / T
    w = np.where(np.isfinite(lw), np.exp(lw), 0.0)
    use = (w > 0) & np.isfinite(e) & np.isfinite(p)
    w = np.where(use, w, 0.0)
    w = w / w.sum()
    e0, p0 = np.where(use, e, 0.0), np.where(use, p, 0.0)
    mean_e, mean_p = float(w @ e0), float(w @ p0)
    cv = float(w @ (e0 - mean_e) ** 2) / T**2
    gamma_v = float(w @ ((e0 - mean_e) * (p0 - mean_p))) / T**2
    ess = float(1.0 / np.sum(w**2))
    return mean_p, mean_e, cv, gamma_v, ess


@torch.no_grad()
def endpoint_fep_terms(net, samples, species, temperature, diffusion_steps, device, chunk=64, n_start=256,
                       return_per_sample=False):
    """Exact end corrections for the TI free energy stored by create_free_energy_dataset.py.

    The stored F is the Simpson integral of <dU/dt> over the evaluated grid t = 1, 1 - dt, ..., dt
    (dt = 1/diffusion_steps), i.e. F_TI = T log Z(dt) - T log Z(1). The stored samples are the final
    configurations, which the last iteration moved (and, for equilibrium_steps > 0, equilibrated) to t = 0.
    With integrate_to_zero the stored F already covers [0, 1]; `last` is then only kept as a cross-check
    (see add_props_free_energy_dataset).
    F = T log Z_LJ / Z_ideal = F_TI + last + end + start with
      last  = T log Z(0)/Z(dt)    = -T log < exp(-(U(x,dt) - U(x,0))/T) >_{x ~ samples}
      end   = T log Z_LJ/Z(0)     =  T log < exp(-(E_LJ(x) - U(x,0))/T) >_{x ~ samples}   (FEP at the last step)
      start = T log Z(1)/Z_ideal  =  T log < exp(-U(x,1)/T) >_{x ~ uniform}
    For pinned interpolations (U(x,0) = E_LJ, U(x,1) = 0) end and start vanish exactly, only the
    O(dt) last interval remains. U = net.energy / sigma(t), E_LJ = the model's own target system.
    Returns (last, end, start, std(E_LJ - U(x,0))/T, ESS). The last two are reliability diagnostics of the
    one-sided endpoint average: for Gaussian du roughly exp(std^2) samples are needed; ESS = (sum w)^2 / sum w^2
    with w = exp(-du/T) is the number of samples that effectively contribute (robust to outliers such as
    overlapping configurations with huge E_LJ, which get w = 0 and inflate the std).
    return_per_sample: additionally return {"du", "dlast", "u1"} (numpy, per configuration) for error estimates
    (see `free_energy_bootstrap_sem`).
    """
    T = float(temperature)
    dt = 1.0 / diffusion_steps

    def energies(pos, spec, t_value, physical=False):
        B, n = pos.shape[0], pos.shape[1]
        x = pos.reshape(B * n, 3).to(device)
        s = spec.reshape(-1).long().to(device)
        batch = torch.arange(B, device=device).repeat_interleave(n)
        t = torch.full((B,), float(t_value), device=device)
        if physical:
            return net.get_energy_target_system(x, s, batch, torch.zeros_like(t)).double()
        temp = torch.full((B,), T, device=device)
        return (net.energy(x, s, batch, t, temp) / net.sigma(t)).double()

    dtype = next(net.parameters()).dtype
    samples = torch.as_tensor(np.asarray(samples), dtype=dtype)
    species = torch.as_tensor(np.asarray(species))
    du, dlast = [], []
    for k in range(0, samples.shape[0], chunk):
        pos, spec = samples[k : k + chunk], species[k : k + chunk]
        u0 = energies(pos, spec, 0.0)
        du.append(energies(pos, spec, 0.0, physical=True) - u0)
        dlast.append(energies(pos, spec, dt) - u0)
    du, dlast = torch.cat(du), torch.cat(dlast)

    u1 = []
    n_particles = samples.shape[1]
    for k in range(0, n_start, chunk):
        b = min(chunk, n_start - k)
        spec = species[:1].expand(b, n_particles)
        u1.append(energies(torch.rand(b, n_particles, 3, dtype=dtype), spec, 1.0))
    u1 = torch.cat(u1)

    last = -T * _logmeanexp(-dlast / T)
    end = T * _logmeanexp(-du / T)
    start = T * _logmeanexp(-u1 / T)
    lw = -du / T
    w = torch.exp(lw - lw.max())
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    terms = (last, end, start, float(du.std() / T) if du.numel() > 1 else 0.0, ess)
    if return_per_sample:
        return terms + ({"du": du.cpu().numpy(), "dlast": dlast.cpu().numpy(), "u1": u1.cpu().numpy()},)
    return terms


def _logmeanexp_rows(a: np.ndarray) -> np.ndarray:
    m = np.max(a, axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.mean(np.exp(a - m), axis=1, keepdims=True)))[:, 0]


def free_energy_bootstrap_sem(ti, temperature, du=None, dlast=None, u1=None, add_last=True, n_boot=200, seed=0):
    """Bootstrap standard errors of a stored free energy F = mean(ti) [+ last] + end + start (the terms of
    `endpoint_fep_terms`). ti, du, dlast belong to the same configurations and are resampled together (keeps
    their correlation); u1 (uniform start configurations) independently. du = None: TI part only.
    Returns (sem_total, sem_ti, sem_fep) with sem_fep the error of last + end + start alone.
    The bootstrap only covers the statistical error: the log-mean-exp of the endpoint terms is also biased
    (low ESS), and with few effective samples the bootstrap underestimates the scatter."""
    T = float(temperature)
    ti = np.asarray(ti, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ti.size, size=(n_boot, ti.size))
    f_ti = ti[idx].mean(1)
    sem_ti = float(f_ti.std(ddof=1))
    if du is None:
        return sem_ti, sem_ti, np.nan
    du, dlast = np.asarray(du, dtype=np.float64), np.asarray(dlast, dtype=np.float64)
    fep = T * _logmeanexp_rows(-du[idx] / T)
    if add_last:
        fep = fep - T * _logmeanexp_rows(-dlast[idx] / T)
    if u1 is not None and len(u1) > 1:
        u1 = np.asarray(u1, dtype=np.float64)
        fep = fep + T * _logmeanexp_rows(-u1[rng.integers(0, u1.size, size=(n_boot, u1.size))] / T)
    total = f_ti + fep
    ok = np.isfinite(total)
    return float(total[ok].std(ddof=1)), sem_ti, float(fep[np.isfinite(fep)].std(ddof=1))

def add_props_free_energy_dataset(
    checkpoint_path: str,
    free_energy_cfg: DictConfig,
    equilibrium_steps: int = 0,
    pa_hybrid_mutation_steps: Optional[int] = None,
    mala_kappa_cfg: Optional[DictConfig] = None,
    use_gauge: bool = False,
    corrector_method: str = "mala_legacy",
    ghmc_alpha: float = 0.9,
    endpoint_fep: bool = False,
    integrate_to_zero: bool = False,
    reweight_observables: bool = False,
    free_energy_error: bool = False,
    free_energy_error_bootstrap: int = 200,
) -> None:
    """endpoint_fep: replace the stored TI free energy by F_TI + last-interval + endpoint FEP + start terms
    (see `endpoint_fep_terms`) and write to a separate file with suffix "_fep". Default False.
    reweight_observables: pressure, internal energy, Cv and gamma_v as weighted averages with
    w = exp(-(E_LJ - U(x, 0)) / T) over the stored configurations (see `weighted_observables`), i.e. in the LJ
    ensemble instead of the model's t = 0 distribution; for unpinned models this also drops configurations
    with overlapping particles. The plain averages and the weights' effective sample size are stored as
    extra datasets; file suffix "_rw". No effect on pinned models beyond round-off (all weights equal)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load the model from checkpoint
    model = DiffusionModule.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.to(device)
    torch.set_default_device(device)

    target_system = model.net.target_system

    # get the path to the free energy dataset
    # create a hash for the h5 file based on the parameters
    hash_value = hash_free_energy_config(
        free_energy_cfg,
        mala_kappa_cfg,
        use_gauge=use_gauge,
        corrector_method=corrector_method,
        ghmc_alpha=ghmc_alpha,
        integrate_to_zero=integrate_to_zero,
    )
    if pa_hybrid_mutation_steps is not None:
        h5_filename = f"free_energy_dataset_{hash_value}_pahybrid_m{pa_hybrid_mutation_steps}.h5"
    else:
        h5_filename = free_energy_dataset_filename(hash_value, equilibrium_steps, free_energy_error)
    path = pathlib.Path(checkpoint_path)
    path_ = path.parent.parent / "free_energy_dataset"
    h5_path = path_ / h5_filename

    tmp_h5_path = h5_path.with_name(h5_path.stem + "_tmp" + h5_path.suffix)

    # copy the existing dataset to a temporary file
    shutil.copy(
        h5_path,
        tmp_h5_path,
    )

    if endpoint_fep:
        # on the same snapshot (tmp copy) as the properties below, so rows match even if the dataset is
        # still being appended to; must run before target_system is rescaled to LJ units (the model
        # energy uses box units)
        with h5py.File(tmp_h5_path, "r") as f:
            # datasets created with integrate_to_zero already contain [0, dt] in their TI integral
            last_in_dataset = bool(f.attrs.get("integrates_to_zero", False))
            n_rows = f["data"].shape[0]
            fep_terms = np.full((n_rows, 5), np.nan)   # last, end, start, std(du)/T, ESS
            for i in range(n_rows):
                if f"samples_{i}" not in f:
                    continue
                print(f"Endpoint FEP {i + 1}/{n_rows}", end="\r")
                fep_terms[i] = endpoint_fep_terms(
                    model.net, f[f"samples_{i}"][:], f[f"species_{i}"][:], f["data"][i, 1],
                    free_energy_cfg.diffusion_steps, device,
                )
        n_missing = int(np.isnan(fep_terms[:, 0]).sum())
        if n_missing:
            print(f"\nWARNING: {n_missing} rows without samples keep the uncorrected TI free energy")
        print(f"\nEndpoint FEP: mean correction {np.nanmean(fep_terms[:, int(last_in_dataset):3].sum(1)):+.4f}"
              f"{' (last interval already in the dataset)' if last_in_dataset else ''}, "
              f"min ESS {np.nanmin(fep_terms[:, 4]):.1f} (samples effectively used by the endpoint average)")

    du_rows = None
    if reweight_observables:
        # per-configuration E_LJ - U(x, 0) on the same snapshot, before target_system is rescaled
        with h5py.File(tmp_h5_path, "r") as f:
            du_rows = [None] * f["data"].shape[0]
            for i in range(f["data"].shape[0]):
                if f"samples_{i}" in f:
                    print(f"Reweighting weights {i + 1}/{f['data'].shape[0]}", end="\r")
                    du_rows[i] = endpoint_du(model.net, f[f"samples_{i}"][:], f[f"species_{i}"][:], f["data"][i, 1], device)
        print()

    sem_rows = None
    if free_energy_error:
        # standard errors of the stored free energy per row (bootstrap over the row's configurations), with the
        # endpoint terms if endpoint_fep (then computed again with the per-sample values, same samples)
        # must run before target_system is rescaled to LJ units below (E_LJ in du is evaluated in box units)
        with h5py.File(tmp_h5_path, "r") as f:
            last_in_ti = bool(f.attrs.get("integrates_to_zero", False))
            n_rows = f["data"].shape[0]
            sem_rows = np.full((n_rows, 3), np.nan)   # total, TI part, endpoint terms
            for i in range(n_rows):
                if f"ti_per_sample_{i}" not in f or f"samples_{i}" not in f:
                    continue
                print(f"Free energy errors {i + 1}/{n_rows}", end="\r")
                ti = f[f"ti_per_sample_{i}"][:]
                if endpoint_fep:
                    *_, per = endpoint_fep_terms(model.net, f[f"samples_{i}"][:], f[f"species_{i}"][:], f["data"][i, 1],
                                                 free_energy_cfg.diffusion_steps, device, return_per_sample=True)
                    sem_rows[i] = free_energy_bootstrap_sem(ti, f["data"][i, 1], per["du"], per["dlast"], per["u1"],
                                                            add_last=not last_in_ti, n_boot=free_energy_error_bootstrap,
                                                            seed=i)
                else:
                    sem_rows[i] = free_energy_bootstrap_sem(ti, f["data"][i, 1], n_boot=free_energy_error_bootstrap, seed=i)
        n_missing = int(np.isnan(sem_rows[:, 0]).sum())
        print(f"\nFree energy errors: median SEM {np.nanmedian(sem_rows[:, 0]):.4f}"
              + (f", {n_missing} rows without per-sample values (NaN)" if n_missing else ""))

    # cutoff in units of sigma (positions are scaled to a box of length 6 = 6 sigma below); untruncated targets:
    # 3 sigma. Read before sigma / truncation_distance are rescaled.
    rc_sigma = float(target_system.truncation_distance) * 6.0 if hasattr(target_system, "truncation_distance") else 3.0
    print(f"pressure / internal energy with the cutoff r_c = {rc_sigma:g} sigma")

    # LJ units: sigma = 1 (2x2 matrix for the mixture, scalar otherwise)
    if hasattr(target_system, "sigma"):
        if isinstance(target_system.sigma, torch.Tensor):
            target_system.sigma = torch.tensor([[1.0, 1.0], [1.0, 1.0]]).to(device)
        else:
            target_system.sigma = 1.0

    if hasattr(target_system, "truncation_distance"):
        target_system.truncation_distance = rc_sigma

    with h5py.File(tmp_h5_path, "r") as f:
        data = np.array(f["data"])
        Ns = data[:, 0]
        temperatures = data[:, 1]
        free_energies = data[:, 2]
        if data.shape[1] > 4:
            concentration_1 = data[:, 3]
            concentration_2 = data[:, 4]
        pressures = []
        internal_energies = []
        Cvs = []
        gamma_vs = []
        plain_obs, obs_ess = [], []   # only filled with reweight_observables

        for i in range(len(Ns)):
            print(
                f"Processing sample {i+1}/{len(Ns)}, N={Ns[i]}, Free Energy={free_energies[i]:.4f}",
                end="\r",
            )

            if f"samples_{i}" not in f:
                pressures.append(-1e10)  # indicate missing data with large negative pressure
                internal_energies.append(-1e10)
                Cvs.append(-1e10)
                gamma_vs.append(-1e10)
                if reweight_observables:
                    plain_obs.append([-1e10] * 4)
                    obs_ess.append(np.nan)
                continue

            samples = np.array(f[f"samples_{i}"])
            species = np.array(f[f"species_{i}"])
            n = Ns[i]

            pressure_list = []
            energy_list = []
            for j, pos in enumerate(samples):
                T = temperatures[i]

                species_i = torch.Tensor(species[j]).long()

                pos = pos * 6
                pos = torch.Tensor(pos)
                pos.requires_grad_(True)
                box_size = torch.Tensor([6.0])
                box_size.requires_grad_(True)

                pos_expanded = pos.unsqueeze(1) - pos.unsqueeze(0)
                pos_expanded = pos_expanded - box_size * torch.round(pos_expanded / box_size)
                dist = torch.sum(pos_expanded.pow(2), dim=-1)

                mask = torch.eye(len(pos)).to(pos.device)
                # pairs beyond r_c = rc_sigma are excluded
                cutoff_mask = (dist < rc_sigma**2).to(pos.device)
                R2 = dist + mask
                energy = (target_system.U_ij(R2, species_i, 0.0) * (1 - mask) * cutoff_mask).sum()

                dU_dx, dU_dL = torch.autograd.grad(energy, [pos, box_size])

                energy_list.append(energy.item() + (3 / 2) * n * T)

                rho = n / (box_size**3)

                pressure = (
                    rho * T
                    - (dU_dx * pos).sum() / (3 * box_size**3)
                    - (1 / (3 * box_size**2)) * dU_dL
                )
                pressure_list.append(pressure.item())

            pressures.append(np.mean(pressure_list))
            internal_energies.append(np.mean(energy_list))

            # calculate isochoric heat capacity
            Cv = (1 / temperatures[i] ** 2) * (
                np.mean(np.array(energy_list) ** 2) - np.mean(np.array(energy_list)) ** 2
            )
            Cvs.append(Cv)

            # calculate the thermal pressure coefficient
            gamma_v = (1 / temperatures[i] ** 2) * (
                np.mean(np.array(energy_list) * np.array(pressure_list))
                - np.mean(np.array(energy_list)) * np.mean(np.array(pressure_list))
            )
            gamma_vs.append(gamma_v)

            if reweight_observables:
                plain_obs.append([pressures[-1], internal_energies[-1], Cvs[-1], gamma_vs[-1]])
                p_w, e_w, cv_w, g_w, ess = weighted_observables(energy_list, pressure_list, du_rows[i], temperatures[i])
                pressures[-1], internal_energies[-1], Cvs[-1], gamma_vs[-1] = p_w, e_w, cv_w, g_w
                obs_ess.append(ess)

    pressures = np.array(pressures)
    internal_energies = np.array(internal_energies)
    Cvs = np.array(Cvs)
    gamma_vs = np.array(gamma_vs)

    print(f"Dataset has Size: {free_energies.size}")
    print("finished calculating properties")

    save_path = path_.parent / "free_energy_dataset_added_props"
    save_path.mkdir(parents=True, exist_ok=True)
    path = added_props_filename(hash_value, equilibrium_steps, pa_hybrid_mutation_steps, endpoint_fep,
                                reweight_observables, free_energy_error)
    free_energies_ti = free_energies
    if endpoint_fep:
        # the last interval is only added if the dataset's own integral stops at dt (no double counting);
        # otherwise the FEP value is kept as a cross-check of the dataset's Simpson treatment of [0, dt]
        added = fep_terms[:, :3].copy()
        if last_in_dataset:
            added[:, 0] = 0.0
        correction = np.nan_to_num(added.sum(1), nan=0.0)
        free_energies = free_energies_ti + correction
    with h5py.File(save_path / path, "w") as f:
        if reweight_observables:
            # data columns hold the reweighted observables; the plain averages are kept for comparison
            plain_obs = np.array(plain_obs)
            f.attrs["observables_reweighted"] = True
            for k, name in enumerate(("pressure_unweighted", "internal_energy_unweighted", "Cv_unweighted",
                                      "gamma_v_unweighted")):
                f.create_dataset(name, data=plain_obs[:, k])
            f.create_dataset("observable_ess", data=np.array(obs_ess))
        if endpoint_fep:
            # extra datasets only; the "data" layout is the same as without the flag
            f.create_dataset("free_energy_ti", data=free_energies_ti)
            f.create_dataset("fep_last_interval", data=added[:, 0])
            if last_in_dataset:
                f.attrs["last_interval_in_dataset"] = True
                f.create_dataset("fep_last_interval_check", data=fep_terms[:, 0])
            f.create_dataset("fep_end", data=fep_terms[:, 1])
            f.create_dataset("fep_start", data=fep_terms[:, 2])
            f.create_dataset("fep_du_std_over_T", data=fep_terms[:, 3])
            f.create_dataset("fep_ess", data=fep_terms[:, 4])
        if free_energy_error:
            # standard error of the stored free energy column (same units and sign convention), per row
            f.create_dataset("free_energy_sem", data=sem_rows[:, 0])
            f.create_dataset("free_energy_sem_ti", data=sem_rows[:, 1])
            if endpoint_fep:
                f.create_dataset("free_energy_sem_fep", data=sem_rows[:, 2])
            f.attrs["free_energy_error_bootstrap"] = int(free_energy_error_bootstrap)
        f.create_dataset(
            "data",
            data=np.vstack(
                [
                    Ns,
                    temperatures,
                    free_energies,
                    concentration_1,
                    concentration_2,
                    pressures,
                    internal_energies,
                    Cvs,
                    gamma_vs,
                ]
            ).T
            if data.shape[1] > 4
            else np.vstack(
                [Ns, temperatures, free_energies, pressures, internal_energies, Cvs, gamma_vs]
            ).T,
        )

    print(
        "Wrote new dataset with added properties to "
        + str(path)
    )

    # delete the temporary copied file
    os.remove(tmp_h5_path)


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="add_props_free_energy_dataset.yaml"
)
def main(cfg: DictConfig) -> Optional[float]:
    """Entry point: add observables (and endpoint-FEP terms) to the dataset of the run log_number.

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
    # use_gauge: the post-hoc fitted gauge checkpoint (src/learn_gauge.py); true or a gauge name
    use_gauge = cfg.get("use_gauge", False)
    checkpoint_name = gauge_checkpoint_name(use_gauge)
    path_checkpoint = os.path.join(base_path, run_folder, "checkpoints", checkpoint_name)

    add_props_free_energy_dataset(
        checkpoint_path=path_checkpoint,
        free_energy_cfg=cfg.free_energy_dataset,
        equilibrium_steps=cfg.get("equilibrium_steps", 0),
        pa_hybrid_mutation_steps=cfg.get("pa_hybrid_mutation_steps", None),
        mala_kappa_cfg=cfg.get("mala_kappa", None),
        use_gauge=use_gauge,
        corrector_method=cfg.get("corrector_method", "mala_legacy"),
        ghmc_alpha=cfg.get("ghmc_alpha", 0.9),
        endpoint_fep=cfg.get("endpoint_fep", False),
        integrate_to_zero=cfg.get("integrate_to_zero", False),
        reweight_observables=cfg.get("reweight_observables", False),
        free_energy_error=cfg.get("free_energy_error", False),
        free_energy_error_bootstrap=cfg.get("free_energy_error_bootstrap", 200),
    )


if __name__ == "__main__":
    main()
