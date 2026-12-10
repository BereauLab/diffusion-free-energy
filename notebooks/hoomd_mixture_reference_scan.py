"""
HOOMD reference points for viz_observables_mixture_rc2p5.ipynb: pressure, internal energy, isochoric heat capacity and
thermal pressure coefficient of the symmetric binary LJ mixture the diffusion model of run 001 (lj_mixture) was trained on.

Physical setup (identical to the training data, see LJMixtureModelTruncated defaults and the eps double counting
of the MCMC sampler / DiffusionNet.get_energy_target_system): eps_11 = eps_22 = 0.8, eps_12 = 0.56 (effective),
sigma = 1 for all pairs, truncated (NOT shifted) at r_c (--rc; default 3 sigma, the paper's mixture uses --rc 2.5),
cubic box L = 6 (V = 216) -- the same finite box and particle numbers as the training data, so finite-size effects
(including phase separation inside the box) are the same as for the model.

Observables (canonical ensemble, NVT MTTK):
  P        = rho T + <W>/V + dP_imp      W/V: configurational (virial) pressure = HOOMD pressure - (2/3) KE / V
  U        = <PE> + 3/2 N T
  Cv       = 3/2 N + Var(PE) / T^2
  gamma_v  = rho + Cov(W/V, PE) / T^2
dP_imp is the impulsive correction of the truncated potential: the jump of u at r_c contributes to the
thermodynamic pressure -dF/dV (which is what a free-energy model gives, P = sum_i rho_i mu_i - f), but not to the
virial pressure HOOMD reports (forces only from the continuous part):
  dP_imp = (2 pi / 3) r_c^3 T sum_ab rho_a rho_b g_ab(r_c-) (exp(u_ab(r_c) / T) - 1)     (~ -0.25 rho^2 for 11 at r_c = 3)
(from P/T = rho + (2 pi/3) sum rho rho int r^3 y d exp(-u/T)/dr dr, g = y exp(-u/T)), with g_ab(r_c-) measured in the shell [R_SHELL, r_c) during production. Its (tiny) T dependence through g is not
included in gamma_v. Both pressures are stored (pressure, pressure_virial).

Errors: block averages (N_BLOCKS blocks of the production run), std of the block estimates / sqrt(N_BLOCKS).

Usage (needs HOOMD-blue):
  python notebooks/hoomd_mixture_reference_scan.py --rc 2.5 [--workers 16]      (the paper's mixture)
Results are saved after every state point; a rerun skips the points already in the output file.
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

L = 6.0
VOLUME = L**3
SIGMA = 1.0
EPS = {(0, 0): 0.8, (1, 1): 0.8, (0, 1): 0.56}
R_CUT = 3.0 - 1e-3          # r_c <= L/2 for the minimum image convention; set with --rc
DT = 0.0015
TAU = 0.2

MELT_T, MELT_STEPS = 2.0, 20000
EQUIL_STEPS = 100000
PROD_SPACING = 100
PROD_SAMPLES = 4000
SNAPSHOT_EVERY = 10         # g_ab(r_c) from every 10th sample
N_BLOCKS = 20
R_SHELL = 2.85

# state points (x = fraction of species 0): density sweeps at x = 1/2, temperature sweeps at fixed N, composition sweeps
FIXED_TEMPS = [0.70, 0.80, 0.90]
DENSITY_SWEEP = np.linspace(0.05, 0.80, 14)
FIXED_N = [44, 86, 130]                     # rho ~ 0.2, 0.4, 0.6
TEMP_SWEEP = np.linspace(0.65, 1.00, 8)
X_SWEEP_N, X_SWEEP_N1 = 130, [0, 13, 26, 39, 52, 65]

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "pressure_internal_energy_hoomd_cache")
OUT_PATH = f"{OUT_DIR}/hoomd_mixture_reference_points_rc3p0.npz"


def set_cutoff(rc):
    """Cutoff r_c (sigma) of the truncated potential; output file hoomd_mixture_reference_points_rc<r_c>.npz."""
    global R_CUT, R_SHELL, OUT_PATH
    R_CUT = min(rc, L / 2) - 1e-3
    R_SHELL = R_CUT - 0.15
    OUT_PATH = f"{OUT_DIR}/hoomd_mixture_reference_points_rc{f'{rc:.1f}'.replace('.', 'p')}.npz"
KEYS = ["N", "N1", "x", "T", "rho", "pressure", "pressure_err", "pressure_virial", "dP_impulsive",
        "internal_energy", "internal_energy_err", "Cv", "Cv_err", "gamma_v", "gamma_v_err", "g_rc", "kinetic_temperature"]


def state_points():
    pts = []
    for T in FIXED_TEMPS:
        for rho in DENSITY_SWEEP:
            n = max(2, 2 * round(rho * VOLUME / 2))
            pts.append((n, n // 2, float(T)))
    for n in FIXED_N:
        for T in TEMP_SWEEP:
            pts.append((n, n // 2, round(float(T), 4)))
    for T in FIXED_TEMPS:
        for n1 in X_SWEEP_N1:
            pts.append((X_SWEEP_N, n1, float(T)))
    return list(dict.fromkeys(pts))


def u_lj(r, eps):
    sr6 = (SIGMA / r) ** 6
    return 4 * eps * (sr6**2 - sr6)


def pair_shell_counts(pos, typeid):
    """Ordered pair counts with R_SHELL <= r < R_CUT for the species pairs (0,0), (1,1), (0,1)."""
    d = pos[:, None, :] - pos[None, :, :]
    d -= L * np.round(d / L)
    r = np.sqrt((d**2).sum(-1))
    shell = (r >= R_SHELL) & (r < R_CUT)
    np.fill_diagonal(shell, False)
    a, b = typeid[:, None], typeid[None, :]
    return np.array([(shell & (a == 0) & (b == 0)).sum(), (shell & (a == 1) & (b == 1)).sum(),
                     (shell & (a == 0) & (b == 1)).sum()])


def block_stats(values_fn, *series):
    """Estimate on the whole run and its error from N_BLOCKS blocks."""
    full = values_fn(*series)
    blocks = [values_fn(*[s[k * len(s) // N_BLOCKS:(k + 1) * len(s) // N_BLOCKS] for s in series])
              for k in range(N_BLOCKS)]
    return full, np.std(blocks, ddof=1) / np.sqrt(N_BLOCKS)


def run_one(args):
    import hoomd
    n, n1, T, seed = args
    rng = np.random.default_rng(seed)
    sim = hoomd.Simulation(device=hoomd.device.CPU(), seed=seed % 65536)
    snap = hoomd.Snapshot()
    snap.particles.N = n
    snap.particles.types = ["A", "B"]
    snap.configuration.box = [L, L, L, 0, 0, 0]
    m = int(np.ceil(n ** (1 / 3)))
    grid = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[rng.choice(len(grid), n, replace=False)]
    snap.particles.position[:] = (grid + 0.5) * (L / m) - L / 2
    typeid = np.zeros(n, dtype=np.uint32)
    typeid[rng.choice(n, n - n1, replace=False)] = 1          # n1 particles of species 0 ("A")
    snap.particles.typeid[:] = typeid
    sim.create_state_from_snapshot(snap)

    lj = hoomd.md.pair.LJ(nlist=hoomd.md.nlist.Cell(buffer=0.0), mode="none")
    for (i, j), e in EPS.items():
        pair = (snap.particles.types[i], snap.particles.types[j])
        lj.params[pair] = dict(epsilon=e, sigma=SIGMA)
        lj.r_cut[pair] = R_CUT
    thermostat = hoomd.md.methods.thermostats.MTTK(kT=MELT_T, tau=TAU)
    nvt = hoomd.md.methods.ConstantVolume(filter=hoomd.filter.All(), thermostat=thermostat)
    sim.operations.integrator = hoomd.md.Integrator(dt=DT, forces=[lj], methods=[nvt])
    thermo = hoomd.md.compute.ThermodynamicQuantities(filter=hoomd.filter.All())
    sim.operations.computes.append(thermo)
    sim.always_compute_pressure = True

    sim.state.thermalize_particle_momenta(filter=hoomd.filter.All(), kT=MELT_T)
    sim.run(MELT_STEPS)
    thermostat.kT = T
    sim.state.thermalize_particle_momenta(filter=hoomd.filter.All(), kT=T)
    sim.run(EQUIL_STEPS)

    pe, w, kt = np.empty(PROD_SAMPLES), np.empty(PROD_SAMPLES), np.empty(PROD_SAMPLES)
    counts = np.zeros(3)
    n_snap = 0
    for k in range(PROD_SAMPLES):
        sim.run(PROD_SPACING)
        pe[k] = thermo.potential_energy
        w[k] = thermo.pressure - (2.0 / 3.0) * thermo.kinetic_energy / VOLUME
        kt[k] = thermo.kinetic_temperature
        if k % SNAPSHOT_EVERY == 0:
            s = sim.state.get_snapshot()
            counts += pair_shell_counts(np.asarray(s.particles.position, dtype=float), np.asarray(s.particles.typeid))
            n_snap += 1

    na = np.array([n1, n - n1])
    shell_vol = 4 * np.pi / 3 * (R_CUT**3 - R_SHELL**3)
    pairs = np.array([na[0] * (na[0] - 1), na[1] * (na[1] - 1), na[0] * na[1]], dtype=float)   # ordered
    expected = pairs / VOLUME * shell_vol * n_snap
    g_rc = np.where(pairs > 0, counts / np.maximum(expected, 1e-300), np.nan)
    u_rc = np.array([u_lj(R_CUT, EPS[(0, 0)]), u_lj(R_CUT, EPS[(1, 1)]), u_lj(R_CUT, EPS[(0, 1)])])
    mult = np.array([1.0, 1.0, 2.0])                         # (0,1) and (1,0)
    dP = (2 * np.pi / 3) * R_CUT**3 * T * np.nansum(mult * pairs / VOLUME**2 * g_rc * (np.exp(u_rc / T) - 1))

    rho = n / VOLUME
    P_conf, P_conf_err = block_stats(np.mean, w)
    PE, PE_err = block_stats(np.mean, pe)
    Cv_ex, Cv_err = block_stats(lambda e: np.var(e) / T**2, pe)
    gam_ex, gam_err = block_stats(lambda a, e: np.cov(a, e)[0, 1] / T**2, w, pe)
    return dict(N=n, N1=n1, x=n1 / n, T=T, rho=rho,
                pressure=rho * T + P_conf + dP, pressure_err=P_conf_err, pressure_virial=rho * T + P_conf,
                dP_impulsive=dP, internal_energy=PE + 1.5 * n * T, internal_energy_err=PE_err,
                Cv=1.5 * n + Cv_ex, Cv_err=Cv_err, gamma_v=rho + gam_ex, gamma_v_err=gam_err,
                g_rc=g_rc, kinetic_temperature=kt.mean())


def load_done():
    if not os.path.exists(OUT_PATH):
        return []
    d = np.load(OUT_PATH)
    return [{k: d[k][i] for k in KEYS} for i in range(len(d["N"]))]


def save(results):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    tmp = OUT_PATH + ".tmp.npz"
    np.savez(tmp, **{k: np.array([r[k] for r in results]) for k in KEYS}, L=L, eps=np.array([0.8, 0.8, 0.56]),
             r_cut=R_CUT, equil_steps=EQUIL_STEPS, prod_samples=PROD_SAMPLES, prod_spacing=PROD_SPACING)
    os.replace(tmp, OUT_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rc", type=float, default=3.0, help="cutoff in sigma (the training data's truncation distance; 2.5 for the paper's mixture)")
    args = ap.parse_args()
    set_cutoff(args.rc)          # before the worker processes are forked
    results = load_done()
    done = {(int(r["N"]), int(r["N1"]), round(float(r["T"]), 4)) for r in results}
    todo = [(n, n1, T, 5000 + i) for i, (n, n1, T) in enumerate(state_points()) if (n, n1, round(T, 4)) not in done]
    print(f"{len(state_points())} state points, {len(done)} done, {len(todo)} to run on {args.workers} workers", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_one, sorted(todo, key=lambda a: -a[0])):   # largest N first
            results.append(r)
            save(results)
            print(f"[{len(results)}/{len(state_points())}] N={r['N']:3d} N1={r['N1']:3d} T={r['T']:.3f}  "
                  f"P={r['pressure']:.4f}+-{r['pressure_err']:.4f} (dP_imp {r['dP_impulsive']:+.4f})  "
                  f"U/N={r['internal_energy'] / r['N']:.4f}  Cv/N={r['Cv'] / r['N']:.3f}+-{r['Cv_err'] / r['N']:.3f}  "
                  f"gamma={r['gamma_v']:.3f}+-{r['gamma_v_err']:.3f}  g_rc={np.round(r['g_rc'], 3)}  "
                  f"kT={r['kinetic_temperature']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {len(results)} points in {OUT_PATH}")


if __name__ == "__main__":
    main()
