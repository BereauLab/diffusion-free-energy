"""
Analysis of the diffusion-step sweep (run_step_sweep.py): per state point and (steps, eq)

  F          mean +- standard error over the batches (dataset convention F = -F_ex, as the HOOMD reference below)
  bias       F - (-F_ex) against the exact HOOMD-HMC TI value (notebooks/hoomd_pure_hmc_ti.py), in units of the
             combined error, where available
  quadrature F_TI of the 500-step runs on every 2nd / 5th / 10th grid point minus the full value: the pure quadrature
             error of the 250 / 100 / 50-step grids; the rest of the change of a real coarse run is sampling lag
  E_pot      potential energy per particle of the final samples (FEP-reweighted) vs HOOMD U/N - 3/2 T
  U_GH       Gibbs-Helmholtz U_ex from F at neighbouring temperatures vs HOOMD (tests the T-dependence of F)
  overlaps   trajectories with overlapping particles ("holes"), cost (model evaluations per trajectory), seconds

Usage: python scripts/step_sweep/analyze_step_sweep.py [--results scripts/gauge_test/data/sweep_gauge.jsonl] [--predictor ode]
(only the runs of one predictor, default sde)
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "data", "pressure_internal_energy_hoomd_cache")


def hoomd_F():
    """{(N, T): (-F_ex, err)} from the HMC TI (mean of forward and reverse)"""
    p = os.path.join(CACHE, "hoomd_pure_hmc_ti_rc3p0.npz")
    if not os.path.exists(p):
        return {}
    res = list(np.load(p, allow_pickle=True)["results"])
    out = defaultdict(list)
    for r in res:
        out[(int(r["N"]), round(float(r["T"]), 3))].append((r["F_ex"], r["F_ex_err"]))
    return {k: (-np.mean([v[0] for v in vals]), np.hypot(np.std([v[0] for v in vals]) / np.sqrt(len(vals)),
                                                         np.sqrt(np.mean([v[1] ** 2 for v in vals]) / len(vals))))
            for k, vals in out.items()}


def hoomd_U():
    """{(N, T): (U_ex/N, err)} from the reference scan"""
    p = os.path.join(CACHE, "hoomd_pure_reference_points_rc3p0.npz")
    if not os.path.exists(p):
        return {}
    d = np.load(p)
    return {(int(n), round(float(T), 3)): (u / n - 1.5 * T, e / n)
            for n, T, u, e in zip(d["N"], d["T"], d["internal_energy"], d["internal_energy_err"])}


def mean_err(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "scripts", "gauge_test", "data", "sweep_gauge.jsonl"))
    ap.add_argument("--predictor", default="sde", choices=["sde", "ode"])
    ap.add_argument("--outlier", type=float, default=50.0, help="|F/N| above this: batch hit a hole, excluded")
    args = ap.parse_args()
    rs = [r for r in map(json.loads, open(args.results)) if r.get("predictor", "sde") == args.predictor]
    bad = [r for r in rs if not np.isfinite(r["F"]) or abs(r["F"] / r["N"]) > args.outlier]
    rs = [r for r in rs if r not in bad]
    print(f"predictor {args.predictor}: {len(rs)} batches used, {len(bad)} excluded (|F/N| > {args.outlier}: overlapping particles)")
    HF, HU = hoomd_F(), hoomd_U()
    groups = defaultdict(list)
    for r in rs:
        groups[(r["N"], round(r["T"], 3), r["steps"], r["eq"])].append(r)

    for n, T in sorted({k[:2] for k in groups}):
        ref = HF.get((n, T))
        hu = HU.get((n, T))
        print(f"\n=== N = {n} (rho = {n / 216:.3f}), T = {T}" + (f"   HOOMD: F = {ref[0]:.3f} +- {ref[1]:.3f}" if ref else "   (no HOOMD F)")
              + (f", U_ex/N = {hu[0]:.4f}" if hu else ""))
        print(f"  {'steps':>5} {'eq':>3} {'cost':>5} {'n':>2} {'F':>16} {'bias':>16} {'E_pot/N - HOOMD':>16} {'overlap':>7} {'s/batch':>7}")
        for (nn, TT, s, e), g in sorted(groups.items(), key=lambda kv: (-kv[0][2], kv[0][3])):
            if (nn, TT) != (n, T):
                continue
            F, Fe = mean_err([r["F"] for r in g])
            bias = f"{F - ref[0]:+7.3f} ({(F - ref[0]) / np.hypot(Fe, ref[1]):+5.1f}σ)" if ref and np.isfinite(Fe) else ""
            ep = [r["E_pot_rw_per_N"] for r in g if r["E_pot_rw_per_N"] is not None]
            de = f"{np.mean(ep) - hu[0]:+.4f}" if hu and ep else ""
            print(f"  {s:5d} {e:3d} {s * (1 + e):5d} {len(g):2d} {F:9.3f}+-{Fe:5.3f} {bias:>16} {de:>16} "
                  f"{sum(r['n_overlap'] for r in g):7d} {np.mean([r['seconds'] for r in g]):7.0f}")
        g500 = groups.get((n, T, 500, 3), [])
        if g500:                                                   # pure quadrature error of coarser grids
            q = {sub: mean_err([r[f"F_TI_sub_{sub}"] - r["F_TI"] for r in g500 if f"F_TI_sub_{sub}" in r])
                 for sub in (250, 100, 50)}
            print("  quadrature error of the 500 x 3 integrand on a coarser grid: "
                  + ", ".join(f"{sub} steps {m:+.3f}+-{er:.3f}" for sub, (m, er) in q.items()))

    print("\n=== Gibbs-Helmholtz U_ex/N = d(F_ex/T)/d(1/T) between T = 0.8, 1.0, 1.2 vs HOOMD (per (steps, eq))")
    for n in sorted({k[0] for k in groups}):
        for s, e in sorted({k[2:] for k in groups if k[0] == n}, key=lambda se: (-se[0], se[1])):
            Fm = {T: np.mean([r["F"] for r in groups[(n, T, s, e)]]) for T in (0.8, 1.0, 1.2) if (n, T, s, e) in groups}
            parts = []
            for T1, T2 in ((0.8, 1.0), (1.0, 1.2)):
                if T1 in Fm and T2 in Fm:
                    u = (-Fm[T2] / T2 + Fm[T1] / T1) / (1 / T2 - 1 / T1) / n          # F stored as -F_ex
                    h = [HU.get((n, T)) for T in (T1, T2)]
                    hm = np.mean([x[0] for x in h]) if all(h) else np.nan
                    parts.append(f"T {T1}-{T2}: {u:+.4f} (HOOMD {hm:+.4f}, diff {u - hm:+.4f})")
            if parts:
                print(f"  N={n} {s:3d} x {e:2d}: " + "; ".join(parts))
    print("\n(HOOMD U at the exact T of the sweep only if the reference scan has that T; the GH difference between T"
          " points also contains the curvature of U(T) over the interval.)")


if __name__ == "__main__":
    main()
