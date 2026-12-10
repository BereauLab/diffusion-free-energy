"""
Liquid-gas critical temperature of the 6 sigma training box for the symmetric binary LJ mixture at x = 1/2, from
pressure isotherms (no thermodynamic integration needed).

At fixed composition the curvature of the free energy per volume is  d2f/drho2 = (1/rho) dP/drho,  with P the
thermodynamic pressure -dF/dV of the box (virial + impulsive correction of the truncated potential; for a finite
periodic box this is exact, including phase-separated states). So the box's spinodal is where an isotherm P(rho) has
negative slope, and T_c(box) is the highest temperature with a loop: the root of  g(T) = min_rho dP/drho.
This is the same criterion the analysis notebooks use for the models (highest T with d2f/drho2 < 0 at x = 1/2), so the
numbers are directly comparable with the raw (not lr-corrected) models of the same cutoff.

Simulation: run_one of hoomd_mixture_reference_scan.py (same potential, box, NVT MTTK, observables, errors), with a
longer production run (slow density fluctuations near T_c). State points: N1 = N2 = N/2 with N = 30, 34, ..., 110
(rho = 0.14 - 0.51, step 0.0185) on isotherms T* = k_B T / eps = 1.02 - 1.12 (step 0.01); model units T = 0.8 T*.

Usage (needs HOOMD-blue):
  python notebooks/hoomd_mixture_critical_scan.py [--rc 2.5] [--workers 16]
  python notebooks/hoomd_mixture_critical_scan.py --rc 2.5 --analyze
Results are saved after every state point; a rerun skips the points already in the output file. --analyze also uses
the x = 1/2 isotherms of hoomd_mixture_reference_points_rc<r_c>.npz if present.

--pure: the one-component LJ fluid of the single-species runs instead (N1 = N, only A-A interactions, eps = 0.8; use
--rc 3.0), isotherms T* = 1.24 - 1.40, output hoomd_pure_critical_scan_rc<r_c>.npz.
--tail (analysis only): add the analytic tail correction f_tail = c rho^2 (c = sum_ij x_i x_j C_ij, as in
TailCorrectedModel), i.e. P + c rho^2, for comparison with lr-corrected models. Without it: the truncated potential.
"""

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hoomd_mixture_reference_scan as ref  # noqa: E402

EPS_UNIT = 0.8                                   # model / HOOMD energy unit = eps (pair double counting)
T_STAR = np.round(np.arange(1.02, 1.1201, 0.01), 3)
T_STAR_PURE = np.round(np.arange(1.24, 1.4001, 0.01), 3)    # covers the truncated (~1.30) and tail-corrected (~1.37) T_c
PURE = False                                     # --pure: one-component fluid
TAIL_C = 0.0                                     # --tail: coefficient c of f_tail = c rho^2 added in the analysis
N_LIST = list(range(30, 111, 4))
PROD_SAMPLES = 16000                             # 4x the reference scan: longer runs near T_c
RHO_FIT = (0.14, 0.52)                           # density window of the per-isotherm fit (around rho_c ~ 0.3)


def out_path(rc):
    return f"{ref.OUT_DIR}/hoomd_{'pure' if PURE else 'mixture'}_critical_scan_rc{f'{rc:.1f}'.replace('.', 'p')}.npz"


def state_points():
    return [(n, n if PURE else n // 2, round(float(EPS_UNIT * ts), 4)) for ts in (T_STAR_PURE if PURE else T_STAR)
            for n in N_LIST]


def tail_coefficient(rc):
    """c of f_tail = c rho^2 at the scan's composition: sum_ij x_i x_j C_ij, C_ij = (8/3) pi eps_ij [(1/3) rc^-9 - rc^-3]"""
    C = lambda e: (8 / 3) * np.pi * e * ((1 / 3) * rc**-9 - rc**-3)
    return C(0.8) if PURE else 0.25 * (2 * C(0.8) + 2 * C(0.56))


def load(path):
    if not os.path.exists(path):
        return []
    d = np.load(path)
    return [{k: d[k][i] for k in ref.KEYS} for i in range(len(d["N"]))]


def save(results, path):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **{k: np.array([r[k] for r in results]) for k in ref.KEYS}, L=ref.L, eps=np.array([0.8, 0.8, 0.56]),
             r_cut=ref.R_CUT, equil_steps=ref.EQUIL_STEPS, prod_samples=ref.PROD_SAMPLES, prod_spacing=ref.PROD_SPACING)
    os.replace(tmp, path)


def run(rc, workers):
    path = out_path(rc)
    results = load(path)
    done = {(int(r["N"]), int(r["N1"]), round(float(r["T"]), 4)) for r in results}
    pts = state_points()
    todo = [(n, n1, T, 9000 + i) for i, (n, n1, T) in enumerate(pts) if (n, n1, round(T, 4)) not in done]
    print(f"{len(pts)} state points, {len(done)} done, {len(todo)} to run on {workers} workers -> {path}", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for r in pool.imap_unordered(ref.run_one, todo):
            results.append(r)
            save(results, path)
            print(f"[{len(results)}/{len(pts)}] N={r['N']:3d} T*={r['T'] / EPS_UNIT:.3f}  P={r['pressure']:.5f}"
                  f"+-{r['pressure_err']:.5f}  ({time.time() - t0:.0f}s)", flush=True)
    print("done")


def isotherms(rc):
    """{T: (rho, P, P_err)} at x = 1/2 from this scan and (if present) the reference scan"""
    rows = load(out_path(rc))
    if not PURE:
        ref_path = f"{ref.OUT_DIR}/hoomd_mixture_reference_points_rc{f'{rc:.1f}'.replace('.', 'p')}.npz"
        rows += [r for r in load(ref_path) if np.isclose(r["x"], 0.5)]
    out = {}
    for r in rows:
        out.setdefault(round(float(r["T"]), 4), []).append(
            (r["rho"], r["pressure"] + TAIL_C * r["rho"] ** 2, max(r["pressure_err"], 1e-4)))
    return {T: tuple(np.array(v).T[:, np.argsort(np.array(v)[:, 0])]) for T, v in sorted(out.items()) if len(v) >= 6}


def min_slope(rho, P, err, deg):
    """minimum of dP/drho of a weighted polynomial fit of P(rho) in RHO_FIT"""
    s = (rho >= RHO_FIT[0]) & (rho <= RHO_FIT[1])
    c = np.polynomial.polynomial.polyfit(rho[s], P[s], deg, w=1 / err[s])
    r = np.linspace(rho[s].min() + 0.02, rho[s].max() - 0.02, 400)            # stay away from the fit edges
    d = np.polynomial.polynomial.polyval(r, np.polynomial.polynomial.polyder(c))
    return d.min(), r[d.argmin()]


def analyze(rc, n_boot=500, seed=0):
    iso = isotherms(rc)
    if not iso:
        print(f"no isotherms for rc = {rc}"); return
    rng = np.random.default_rng(seed)
    print(f"isotherms at x = 1/2 (rc = {rc} sigma): T* = {[round(T / EPS_UNIT, 3) for T in iso]}")
    results = {}
    for deg in (5, 6, 7):
        Ts, g, rmin = [], [], []
        for T, (rho, P, err) in iso.items():
            if ((rho >= RHO_FIT[0]) & (rho <= RHO_FIT[1])).sum() < deg + 3:
                continue
            m, r = min_slope(rho, P, err, deg)
            Ts.append(T / EPS_UNIT); g.append(m); rmin.append(r)
        Ts, g = np.array(Ts), np.array(g)
        if len(Ts) < 3:
            print(f"  polynomial degree {deg}: only {len(Ts)} isotherms with enough points, skipped")
            continue
        if deg == 6:
            for t, gg, r in zip(Ts, g, rmin):
                print(f"  T* = {t:.3f}: min dP/drho = {gg:+.4f} at rho = {r:.3f}")

        def tc(Ts, g):
            # root of a straight-line fit of g(T) through the isotherms near the sign change
            near = np.argsort(np.abs(g))[:max(4, len(g) // 2)]
            a, b = np.polyfit(Ts[near], g[near], 1)
            return -b / a
        T0 = tc(Ts, g)
        boot = []
        for _ in range(n_boot):                    # parametric bootstrap over the pressure errors
            gb = []
            for T, (rho, P, err) in iso.items():
                if ((rho >= RHO_FIT[0]) & (rho <= RHO_FIT[1])).sum() < deg + 3:
                    continue
                gb.append(min_slope(rho, P + err * rng.standard_normal(P.size), err, deg)[0])
            boot.append(tc(Ts, np.array(gb)))
        results[deg] = (T0, np.std(boot))
        print(f"  polynomial degree {deg}: T*_c(box) = {T0:.4f} +- {np.std(boot):.4f} (statistical)")
    if not results:
        return
    vals = np.array([v[0] for v in results.values()])
    stat = max(v[1] for v in results.values())
    print(f"T*_c(6 sigma box, x = 1/2, rc = {rc}) = {vals.mean():.3f} +- {np.hypot(stat, vals.std()):.3f} "
          f"(statistical {stat:.3f}, fit degree {vals.min():.3f}-{vals.max():.3f})")


def _design(rho, tau, d_rho, d_T):
    return np.stack([rho**i * tau**j for i in range(d_rho + 1) for j in range(d_T + 1)], axis=-1)


def _tc_joint(rho, tau, P, w, d_rho, d_T, win, T_ref, scan=np.linspace(-0.06, 0.06, 241)):
    """weighted fit of the surface P(rho, tau) = sum c_ij rho^i tau^j (tau = T* - T_ref) to all isotherms; T_c = root of
    g(tau) = min_rho dP/drho over the window (minus a margin at its edges). Returns (T*_c, rho_c, chi2/dof)."""
    A = _design(rho, tau, d_rho, d_T)
    c, *_ = np.linalg.lstsq(A * w[:, None], P * w, rcond=None)
    chi2 = np.sum(((A @ c - P) * w) ** 2) / max(1, len(P) - len(c))
    r = np.linspace(win[0] + 0.03, win[1] - 0.03, 300)
    C = c.reshape(d_rho + 1, d_T + 1)                                  # C[i, j]: rho^i tau^j
    dC = C[1:] * np.arange(1, d_rho + 1)[:, None]                     # d/drho
    def g(t):
        s = np.polynomial.polynomial.polyval(r, dC @ (t ** np.arange(d_T + 1)))
        return s.min(), r[s.argmin()]
    vals = np.array([g(t)[0] for t in scan])
    k = np.flatnonzero((vals[:-1] < 0) & (vals[1:] >= 0))
    if not k.size:
        return np.nan, np.nan, chi2
    k = k[-1]
    t0 = scan[k] - vals[k] * (scan[k + 1] - scan[k]) / (vals[k + 1] - vals[k])
    return T_ref + t0, g(t0)[1], chi2


def crude_tc(iso, deg=6):
    """per-isotherm minimum slopes, linear interpolation at the sign change (T in T*)"""
    pts = sorted((T / EPS_UNIT, min_slope(rho, P, err, deg)[0]) for T, (rho, P, err) in iso.items()
                 if ((rho >= RHO_FIT[0]) & (rho <= RHO_FIT[1])).sum() >= deg + 3)
    for (t1, g1), (t2, g2) in zip(pts[:-1], pts[1:]):
        if g1 < 0 <= g2:
            return t1 - g1 * (t2 - t1) / (g2 - g1)
    return np.nan


def analyze_joint(rc, T_window=None, T_ref=None, n_boot=300, seed=0):
    """T_c from a joint fit of all isotherms near T_c (instead of one polynomial per isotherm): neighbouring isotherms
    share their information. Systematics: density window, polynomial degree in rho and in T. The bootstrap noise is
    scaled by sqrt(chi2/dof) if the fit residuals exceed the quoted pressure errors."""
    iso = isotherms(rc)
    if T_window is None:                         # +-0.05 around the crude estimate
        t0 = crude_tc(iso)
        T_window, T_ref = (round(t0 - 0.05, 3), round(t0 + 0.05, 3)), round(t0, 2)
    rows = [(r, T / EPS_UNIT, p, e) for T, (rho, P, err) in iso.items() if T_window[0] - 1e-9 <= T / EPS_UNIT <= T_window[1] + 1e-9
            for r, p, e in zip(rho, P, err)]
    rho, Ts, P, err = map(np.array, zip(*rows))
    tau = Ts - T_ref
    rng = np.random.default_rng(seed)
    print(f"joint fit: {len(P)} state points on {len(set(np.round(Ts, 4)))} isotherms, T* = {T_window[0]}-{T_window[1]}"
          f"{f', tail correction c = {TAIL_C:.4f}' if TAIL_C else ', truncated potential (no tail)'}")
    res = []
    for win in ((0.18, 0.46), (0.14, 0.52), (0.22, 0.42)):
        for d_rho in (3, 4, 5, 6):
            for d_T in (1, 2):
                s = (rho >= win[0]) & (rho <= win[1])
                if s.sum() < 3 * (d_rho + 1) * (d_T + 1):
                    continue
                Tc, rc_, chi2 = _tc_joint(rho[s], tau[s], P[s], 1 / err[s], d_rho, d_T, win, T_ref)
                scale = np.sqrt(max(1.0, chi2))
                boot = [_tc_joint(rho[s], tau[s], P[s] + scale * err[s] * rng.standard_normal(s.sum()), 1 / err[s],
                                  d_rho, d_T, win, T_ref)[0] for _ in range(n_boot)]
                sd = np.nanstd(boot)
                res.append((win, d_rho, d_T, Tc, sd, rc_, chi2))
                print(f"  window {win}, degree rho {d_rho}, T {d_T}: T*_c = {Tc:.4f} +- {sd:.4f}, rho_c = {rc_:.3f}, "
                      f"chi2/dof = {chi2:.2f}")
    # keep the fits that describe the data (chi2/dof within a factor 2 of the best) and are not underdetermined
    best = min(r[6] for r in res)
    good = [r for r in res if r[6] <= 2 * max(best, 1.0) and np.isfinite(r[3])]
    T_all, sd_all, rho_all = np.array([r[3] for r in good]), np.array([r[4] for r in good]), np.array([r[5] for r in good])
    stat, syst = np.median(sd_all), T_all.std()
    print(f"{len(good)} of {len(res)} fits with chi2/dof <= {2 * max(best, 1.0):.2f}: "
          f"T*_c(6 sigma box, {'pure' if PURE else 'x = 1/2'}, rc = {rc}{', tail' if TAIL_C else ''}) = {np.median(T_all):.4f} +- {np.hypot(stat, syst):.4f} "
          f"(statistical {stat:.4f}, fit choices {T_all.min():.4f}-{T_all.max():.4f}); "
          f"rho_c = {np.median(rho_all):.3f} ({rho_all.min():.3f}-{rho_all.max():.3f}); "
          f"model units T_c = {EPS_UNIT * np.median(T_all):.4f} +- {EPS_UNIT * np.hypot(stat, syst):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--pure", action="store_true", help="one-component LJ fluid (single-species runs)")
    ap.add_argument("--tail", action="store_true", help="analysis with the analytic tail correction")
    args = ap.parse_args()
    global PURE, TAIL_C
    PURE = args.pure
    TAIL_C = tail_coefficient(args.rc) if args.tail else 0.0
    ref.set_cutoff(args.rc)                      # before the worker processes are forked
    ref.PROD_SAMPLES = PROD_SAMPLES
    if args.analyze:
        analyze(args.rc)
        analyze_joint(args.rc)
    else:
        run(args.rc, args.workers)


if __name__ == "__main__":
    main()
