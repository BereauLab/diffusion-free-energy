"""
Exact excess free energies of the one-component LJ fluid in the training box (single-species runs), by thermodynamic
integration along a soft-core path with Metropolised MD (HMC): the exact references of Table I (scripts/step_sweep,
scripts/gauge_test) and of the density grid of Fig. 3a.

System: eps = 0.8 (effective), sigma = 1, truncated (not shifted) at r_c = 3 sigma (2.999, minimum image), L = 6 (V = 216).
Path (Beutler soft core, alpha = 0.5), lambda = 0 (ideal gas) -> 1 (the truncated LJ fluid):
    u_lambda(r) = 4 eps lambda [1/s^2 - 1/s],   s = alpha (1 - lambda) + (r / sigma)^6,   r < r_c (0 beyond)
    F_ex = int_0^1 < dU_lambda / dlambda >_lambda dlambda,
    du/dlambda = 4 eps [ (1/s^2 - 1/s) + lambda alpha (2/s^3 - 1/s^2) ].
Sampling at each lambda: HMC -- fresh momenta, a short NVE MD segment in HOOMD with a tabulated u_lambda, accepted with
exp(-dH / T) where H = (exact u_lambda energy, numpy) + kinetic energy; on rejection the old configuration is restored.
So the stationary distribution is exactly the Boltzmann distribution of u_lambda, independent of time step, table
resolution and integrator details. The MD time step is adapted during equilibration to an acceptance of ~0.9.
Integration: composite Simpson over N_LAMBDA uniform windows (and on every 2nd window as a quadrature check).
Forward (lambda 0 -> 1, from random positions) and reverse (1 -> 0, from a melted lattice) runs; their difference is a
check of equilibration (no hysteresis expected).

Output: data/pressure_internal_energy_hoomd_cache/hoomd_pure_hmc_ti_rc3p0.npz with, per (N, T, direction), F_ex, its
statistical error (block standard errors per window, Simpson-weighted), the coarse-grid value, the integrand and the
acceptance. The free-energy dataset stores F = -F_ex (positive): compare that with -F_ex.

Usage (needs HOOMD-blue; CPU):
  python notebooks/hoomd_pure_hmc_ti.py [--workers 18] [--points 120:1.0,180:1.0]
  python notebooks/hoomd_pure_hmc_ti.py --summary
  ... --out data/pressure_internal_energy_hoomd_cache/hoomd_pure_hmc_ti_rc3p0_grid.npz   (separate file, e.g. the
      density grid of the paper figure: N = 22, 43, ..., 194 at T = 0.8, 1.0, 1.2)
Finished (N, T, direction) are skipped on a rerun.
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.integrate import simpson

L, EPS, SIGMA, RC, ALPHA = 6.0, 0.8, 1.0, 3.0 - 1e-3, 0.5
VOLUME = L**3
N_LAMBDA = 129                        # uniform windows incl. both ends (even number of intervals)
EQ_SEGMENTS, PROD_SEGMENTS, BLOCKS = 300, 2000, 10
MD_STEPS, DT0 = 20, 0.004             # MD steps per HMC segment, initial time step
TABLE_POINTS, R_MIN = 3000, 0.2
POINTS = [(n, T) for n in (180, 120, 200) for T in (1.0, 0.8, 1.2)]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "pressure_internal_energy_hoomd_cache", "hoomd_pure_hmc_ti_rc3p0.npz")


def pair_r2(pos):
    d = pos[:, None, :] - pos[None, :, :]
    d -= L * np.round(d / L)
    r2 = (d**2).sum(-1)
    iu = np.triu_indices(len(pos), 1)
    return r2[iu]


def soft(r2, lam):
    """exact u_lambda summed over pairs, and dU/dlambda"""
    r2 = r2[r2 < RC**2]
    s = ALPHA * (1 - lam) + (r2 / SIGMA**2) ** 3
    g = 1 / s**2 - 1 / s
    return 4 * EPS * lam * g.sum(), 4 * EPS * (g + lam * ALPHA * (2 / s**3 - 1 / s**2)).sum()


def table(lam):
    r = np.linspace(R_MIN, RC, TABLE_POINTS)
    s = ALPHA * (1 - lam) + (r / SIGMA) ** 6
    U = 4 * EPS * lam * (1 / s**2 - 1 / s)
    F = -4 * EPS * lam * (-2 / s**3 + 1 / s**2) * 6 * r**5 / SIGMA**6     # -dU/dr
    return dict(r_min=R_MIN, U=list(U), F=list(F))


def run_one(args):
    import hoomd
    n, T, direction, seed = args
    rng = np.random.default_rng(seed)
    sim = hoomd.Simulation(device=hoomd.device.CPU(), seed=seed % 65536)
    snap = hoomd.Snapshot()
    snap.particles.N = n
    snap.particles.types = ["A"]
    snap.configuration.box = [L, L, L, 0, 0, 0]
    if direction == "forward":                                   # ideal gas at lambda = 0: random positions
        snap.particles.position[:] = rng.uniform(-L / 2, L / 2, (n, 3))
    else:                                                        # lattice, melted at lambda = 1 below
        m = int(np.ceil(n ** (1 / 3)))
        grid = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3)
        snap.particles.position[:] = (grid[rng.choice(len(grid), n, replace=False)] + 0.5) * (L / m) - L / 2
    sim.create_state_from_snapshot(snap)
    tab = hoomd.md.pair.Table(nlist=hoomd.md.nlist.Cell(buffer=0.0), default_r_cut=RC)
    nve = hoomd.md.methods.ConstantVolume(filter=hoomd.filter.All())
    integ = hoomd.md.Integrator(dt=DT0, forces=[tab], methods=[nve])
    sim.operations.integrator = integ

    lams = np.linspace(0, 1, N_LAMBDA)
    if direction == "reverse":
        lams = lams[::-1]
    means, sems, accs = np.zeros(N_LAMBDA), np.zeros(N_LAMBDA), np.zeros(N_LAMBDA)
    for i, lam in enumerate(lams):
        tab.params[("A", "A")] = table(lam)
        n_eq = EQ_SEGMENTS * (10 if (i == 0 and direction == "reverse") else 1)
        cur = sim.state.get_snapshot()
        U_cur, dU_cur = soft(pair_r2(np.asarray(cur.particles.position, dtype=float)), lam)
        acc_eq, samples, n_acc = [], [], 0
        for seg in range(n_eq + PROD_SEGMENTS):
            sim.state.thermalize_particle_momenta(filter=hoomd.filter.All(), kT=T)
            start = sim.state.get_snapshot()
            K0 = 0.5 * float((np.asarray(start.particles.velocity) ** 2).sum())
            sim.run(MD_STEPS)
            new = sim.state.get_snapshot()
            K1 = 0.5 * float((np.asarray(new.particles.velocity) ** 2).sum())
            U_new, dU_new = soft(pair_r2(np.asarray(new.particles.position, dtype=float)), lam)
            dH = (U_new + K1) - (U_cur + K0)
            ok = np.isfinite(dH) and (dH <= 0 or rng.random() < np.exp(-dH / T))
            if ok:
                U_cur, dU_cur = U_new, dU_new
            else:
                sim.state.set_snapshot(start)
            if seg < n_eq:
                acc_eq.append(ok)
                if (seg + 1) % 50 == 0:                         # adapt the MD step towards ~0.9 acceptance
                    a = np.mean(acc_eq[-50:])
                    integ.dt = float(np.clip(integ.dt * (1.15 if a > 0.95 else 0.85 if a < 0.8 else 1.0), 5e-4, 0.01))
            else:
                n_acc += ok
                samples.append(dU_cur)
        x = np.array(samples)
        blocks = x[: len(x) // BLOCKS * BLOCKS].reshape(BLOCKS, -1).mean(1)
        j = i if direction == "forward" else N_LAMBDA - 1 - i
        means[j], sems[j], accs[j] = x.mean(), blocks.std(ddof=1) / np.sqrt(BLOCKS), n_acc / PROD_SEGMENTS
    lam_u = np.linspace(0, 1, N_LAMBDA)
    w = simpson(np.eye(N_LAMBDA), x=lam_u, axis=1)               # Simpson weights
    return dict(N=n, T=T, direction=direction, F_ex=float(w @ means), F_ex_err=float(np.sqrt((w**2) @ sems**2)),
                F_ex_coarse=float(simpson(means[::2], x=lam_u[::2])), integrand=means, integrand_sem=sems,
                acceptance=accs)


def load():
    if not os.path.exists(OUT):
        return []
    d = np.load(OUT, allow_pickle=True)
    return list(d["results"])


def save(results):
    tmp = OUT + ".tmp.npz"
    np.savez(tmp, results=np.array(results, dtype=object), L=L, eps=EPS, r_cut=RC, alpha=ALPHA, n_lambda=N_LAMBDA,
             prod_segments=PROD_SEGMENTS, md_steps=MD_STEPS)
    os.replace(tmp, OUT)


def summary():
    res = load()
    print(f"{'N':>4} {'T':>5} {'F_ex forward':>18} {'F_ex reverse':>18} {'mean':>10} {'-F_ex':>9} {'fwd-rev':>8} "
          f"{'quad check':>10} {'acc':>5}")
    keys = sorted({(r["N"], r["T"]) for r in res})
    for n, T in keys:
        d = {r["direction"]: r for r in res if r["N"] == n and r["T"] == T}
        f, b = d.get("forward"), d.get("reverse")
        vals = [x["F_ex"] for x in (f, b) if x]
        errs = [x["F_ex_err"] for x in (f, b) if x]
        m = np.mean(vals)
        fmt = lambda x: f"{x['F_ex']:9.3f}+-{x['F_ex_err']:.3f}" if x else " " * 18
        quad = np.mean([x["F_ex"] - x["F_ex_coarse"] for x in (f, b) if x])
        acc = np.mean([x["acceptance"].mean() for x in (f, b) if x])
        print(f"{n:4d} {T:5.2f} {fmt(f):>18} {fmt(b):>18} {m:10.3f} {-m:9.3f} "
              f"{(f['F_ex'] - b['F_ex']) if (f and b) else float('nan'):8.3f} {quad:10.3f} {acc:5.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--points", default=",".join(f"{n}:{T}" for n, T in POINTS))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=None, help="output npz (default: OUT); a rerun skips the runs already in it")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = os.path.abspath(args.out)
    if args.summary:
        summary(); return
    pts = [(int(a), float(b)) for a, b in (p.split(":") for p in args.points.split(","))]
    results = load()
    done = {(r["N"], r["T"], r["direction"]) for r in results}
    todo = [(n, T, d, 3000 + 17 * i + (d == "reverse")) for i, (n, T) in enumerate(pts) for d in ("forward", "reverse")
            if (n, T, d) not in done]
    print(f"{len(todo)} TI runs on {args.workers} workers -> {OUT}", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_one, sorted(todo, key=lambda a: -a[0])):
            results.append(r)
            save(results)
            print(f"N={r['N']} T={r['T']} {r['direction']}: F_ex = {r['F_ex']:.3f} +- {r['F_ex_err']:.3f} "
                  f"(coarse {r['F_ex_coarse']:.3f}), acceptance {r['acceptance'].mean():.2f} ({time.time() - t0:.0f}s)", flush=True)
    summary()


if __name__ == "__main__":
    main()
