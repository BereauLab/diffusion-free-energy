"""Gauge ablation from the existing step-sweep data (no new sampling): quadrature error of the TI integral with and
without the fitted gauge.

    python scripts/gauge_test/analyze_gauge.py        (from the repo root, CPU, a few minutes; run 000, LJ fluid)

The gauge is x-independent: with c(t) = N g(t, N) / sigma(t) the model energies satisfy U_without = U_with + c(t), so the
samples are identical and the TI integrand changes by exactly dc/dt, while the endpoint terms change by -c(0) and +c(1):
the total free energy is the same, only the quadrature error differs. For every 500-step run of the step sweep (run 000,
sampled with the sigma-weighted gauge, integrand at t = 1, 1 - dt, ..., 0 stored), the integrand without gauge follows
by adding dc/dt on the grid (optionally also for a second gauge checkpoint, --compare). Each variant is integrated with Simpson on K = 50,
100, 250, 500 points (every 10th / 5th / 2nd / all points) and compared with its exact integral
    int_0^1 <dU/dt>_variant dt = Simpson_500(<dU/dt>_sigw) + [c_variant - c_sigw]_0^1
(the sigw integrand is smooth, Simpson on 500 points is exact for it to << 0.01, see the step-sweep analysis).

Writes a table (per N and averaged) to stdout and, in scripts/gauge_test/data/, gauge_ablation_<run>.json and
integrand_<run>_N180_T1.npz (the data of Fig. 2: TI integrand with and without the gauge; no plot is made here).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.integrate import simpson

ROOT = os.path.abspath(__file__).rsplit("/scripts/", 1)[0]
sys.path.insert(0, ROOT)
from src.models.diffusion_module import DiffusionModule  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="000")
ap.add_argument("--ckpt", default="last_gauge.ckpt", help="gauge the sweep was sampled with")
ap.add_argument("--compare", default="", help="other gauge checkpoint to compare ('' = none)")
ap.add_argument("--sweep", default=f"{ROOT}/scripts/gauge_test/data/sweep_gauge.jsonl")
args = ap.parse_args()
OUT = f"{ROOT}/scripts/gauge_test/data"
os.makedirs(OUT, exist_ok=True)
RUN = glob.glob(f"{ROOT}/logs/train/runs/{args.run}_*")[0]
KS = [50, 100, 250, 500]
EPS = 0.8
torch.set_default_device("cpu")


def load_net(name):
    return DiffusionModule.load_from_checkpoint(f"{RUN}/checkpoints/{name}", map_location="cpu").eval().net


nets = {"sigw": load_net(args.ckpt)}                  # "sigw": the gauge the sweep was sampled with
if args.compare:
    nets["plain"] = load_net(args.compare)


for _n in nets.values():
    _n.gauge.double()                                 # float64: c(t) reaches ~1e5 near t = 0 (1 / sigma ~ 160)


def c_and_dc(net, N, T, t):
    """gauge offset of the model energy U = E / sigma, c(t) = N g(t, N[, T]) / sigma(t), and its exact derivative"""
    t = torch.tensor(np.asarray(t, dtype=float), dtype=torch.float64, requires_grad=True)
    g = net.gauge(t, torch.full(t.shape, N, dtype=torch.float64), torch.full(t.shape, float(T), dtype=torch.float64))
    smin, smax = net.sigma_min, net.sigma_max
    c = N * g / (smin ** (1 - t) * smax ** t)
    dc = torch.autograd.grad(c.sum(), t)[0]
    return c.detach().numpy(), dc.numpy()


rs = [json.loads(line) for line in open(args.sweep)]
raw = [r for r in rs if r["steps"] == 500 and r.get("ckpt") == args.ckpt]
# integrand averaged over the repetitions of a state point (less sampling noise in the subsampled points)
groups = {}
for r in raw:
    groups.setdefault((int(r["N"]), float(r["T"]), r.get("predictor", "sde")), []).append(np.asarray(r["integrand"], float))
runs = [{"N": k[0], "T": k[1], "predictor": k[2], "integrand": np.mean(v, axis=0)} for k, v in sorted(groups.items())]
print(f"{len(raw)} runs with 500 diffusion steps (sigw gauge) -> {len(runs)} state points x predictor (mean over repetitions)")

cache = {}
rows = []
for r in runs:
    N, T = int(r["N"]), float(r["T"])
    g_sigw = np.asarray(r["integrand"], dtype=float)                 # t = 1, ..., 0 (501 points)
    t = np.linspace(1, 0, len(g_sigw))
    if (N, T) not in cache:
        c = {k: c_and_dc(nets[k], N, T, np.array([0.0, 1.0]))[0] for k in nets}
        d = {k: c_and_dc(nets[k], N, T, t)[1] for k in nets}
        cache[(N, T)] = (c, d)
    c, d = cache[(N, T)]
    # integrand without gauge: + dc_sigw/dt; with the plain gauge: + dc_sigw/dt - dc_plain/dt
    variants = {"sigw": g_sigw, "none": g_sigw + d["sigw"]}
    shift = {"sigw": 0.0, "none": c["sigw"][1] - c["sigw"][0]}
    if "plain" in nets:
        variants["plain"] = g_sigw + d["sigw"] - d["plain"]
        shift["plain"] = (c["sigw"][1] - c["sigw"][0]) - (c["plain"][1] - c["plain"][0])
    exact_sigw = simpson(g_sigw[::-1], dx=1 / 500)
    # noise-free part: quadrature error of the gauge term dc/dt alone (what removing the gauge adds)
    terms = {"none": (d["sigw"], c["sigw"])}
    if "plain" in nets:
        terms["plain_minus_sigw"] = (d["sigw"] - d["plain"], c["sigw"] - c["plain"])
    for v, (dd, cc) in terms.items():
        for K in KS:
            step = 500 // K
            r[f"gauge_err_{v}_{K}"] = float(simpson(dd[::-1][::step], dx=1 / K) - (cc[1] - cc[0]))
    row = {"N": N, "T": T, "predictor": r.get("predictor", "sde"),
           **{k: v for k, v in r.items() if k.startswith("gauge_err_")}}
    for v, g in variants.items():
        exact = exact_sigw + shift[v]
        row[f"range_{v}"] = float(np.max(g) - np.min(g))
        for K in KS:
            step = 500 // K
            row[f"err_{v}_{K}"] = float(simpson(g[::-1][::step], dx=1 / K) - exact)   # error of the integral = -error of F
    rows.append(row)
    if (N, T) == (180, 1.0) and row["predictor"] == "sde":
        np.savez(f"{OUT}/integrand_{args.run}_N180_T1.npz", t=t, **{v: g for v, g in variants.items()})

json.dump(rows, open(f"{OUT}/gauge_ablation_{args.run}.json", "w"), indent=1)


def mean_abs(sel, key):
    return np.mean([abs(r[key]) for r in sel])


print("\nmean |quadrature error of F_ex| per box (model units), over temperatures (and predictors, if several)")
VARS = [v for v in ("none", "plain", "sigw") if v in nets or v == "none"]
print(f"{'N':>5} {'K':>4} | " + " ".join(f"{v:>9}" for v in VARS) + "   (none: no gauge; sigw: the sampled gauge)")
for N in sorted({r["N"] for r in rows}) + ["all"]:
    sel = rows if N == "all" else [r for r in rows if r["N"] == N]
    for K in KS:
        print(f"{N:>5} {K:>4} | " + " ".join(f"{mean_abs(sel, f'err_{v}_{K}'):9.3f}" for v in VARS))
print("\nrange of the integrand max - min (model units), mean over runs:")
for v in VARS:
    print(f"  {v:6s}: {np.mean([r[f'range_{v}'] for r in rows]):10.1f}")

print("\nnoise-free quadrature error of the gauge term alone, Simpson_K(dc/dt) - [c(1) - c(0)] (per box, model units)")
print(f"{'N':>5} | " + " ".join(f"{'K = ' + str(K):>9}" for K in KS) + "   (removing the sigw gauge)")
for N in sorted({r["N"] for r in rows}):
    sel = [r for r in rows if r["N"] == N and r["predictor"] == "sde"]
    print(f"{N:>5} | " + " ".join(f"{np.mean([r[f'gauge_err_none_{K}'] for r in sel]):+9.3f}" for K in KS))
