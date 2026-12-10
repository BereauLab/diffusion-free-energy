"""
HOOMD reference points for viz_observables_comparison.ipynb (one-component LJ fluid of the single-species runs), with
run_one of hoomd_mixture_reference_scan.py:

  - same potential and box as the training data: eps = 0.8 (effective), sigma = 1, truncated (not shifted) at r_c = 3 sigma
    (2.999, minimum image), L = 6 (V = 216); the pure fluid is the mixture's run_one with N1 = N (only A-A pairs);
  - melt at T = 2, 100k equilibration steps, 4000 samples every 100 steps;
  - errors: standard errors from 20 blocks;
  - P = thermodynamic pressure incl. the impulsive correction of the cutoff jump, with g(r_c) measured; the raw virial
    pressure is kept as pressure_virial;
  - gamma_v from the configurational pressure fluctuations (Cov(W/V, PE)).

State points (model units): density sweeps (15 densities, rho = 0.02 - 1.0) at T = 0.8, 0.9, ..., 1.2 (Fig. 4 uses
T = 0.8, 1.0, 1.2) and temperature sweeps (15 temperatures, T = 0.8 - 1.2) at N = 40, 60, ..., 200 (used by
scripts/step_sweep/analyze_step_sweep.py).

Usage (needs HOOMD-blue):
  python notebooks/hoomd_pure_reference_scan.py [--workers 16]
Output: data/pressure_internal_energy_hoomd_cache/hoomd_pure_reference_points_rc3p0.npz, saved after every point; a rerun
skips finished points.
"""

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hoomd_mixture_reference_scan as ref  # noqa: E402

RC = 3.0
FIXED_TEMPS = [0.80, 0.90, 1.00, 1.10, 1.20]
DENSITY_SWEEP = np.linspace(0.02, 1.0, 15)
FIXED_N = [40, 60, 80, 100, 120, 140, 160, 180, 200]
TEMP_SWEEP = np.linspace(0.8, 1.2, 15)
OUT_PATH = f"{ref.OUT_DIR}/hoomd_pure_reference_points_rc3p0.npz"


def state_points():
    pts = [(max(2, int(round(rho * ref.VOLUME))), round(float(T), 4)) for T in FIXED_TEMPS for rho in DENSITY_SWEEP]
    pts += [(n, round(float(T), 4)) for n in FIXED_N for T in TEMP_SWEEP]
    return list(dict.fromkeys(pts))


def load():
    if not os.path.exists(OUT_PATH):
        return []
    d = np.load(OUT_PATH)
    return [{k: d[k][i] for k in ref.KEYS} for i in range(len(d["N"]))]


def save(results):
    tmp = OUT_PATH + ".tmp.npz"
    np.savez(tmp, **{k: np.array([r[k] for r in results]) for k in ref.KEYS}, L=ref.L, eps_effective=0.8, sigma=ref.SIGMA,
             r_cut=ref.R_CUT, equil_steps=ref.EQUIL_STEPS, prod_samples=ref.PROD_SAMPLES, prod_spacing=ref.PROD_SPACING)
    os.replace(tmp, OUT_PATH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    ref.set_cutoff(RC)                           # before the worker processes are forked
    results = load()
    done = {(int(r["N"]), round(float(r["T"]), 4)) for r in results}
    pts = state_points()
    todo = [(n, n, T, 20000 + i) for i, (n, T) in enumerate(pts) if (n, T) not in done]
    print(f"{len(pts)} state points, {len(done)} done, {len(todo)} to run on {args.workers} workers -> {OUT_PATH}", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(ref.run_one, sorted(todo, key=lambda a: -a[0])):   # largest N first
            results.append(r)
            save(results)
            print(f"[{len(results)}/{len(pts)}] N={r['N']:3d} T={r['T']:.3f}  P={r['pressure']:.4f}+-{r['pressure_err']:.4f} "
                  f"(dP_imp {r['dP_impulsive']:+.4f})  U/N={r['internal_energy'] / r['N']:.4f}  "
                  f"Cv/N={r['Cv'] / r['N']:.3f}+-{r['Cv_err'] / r['N']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
