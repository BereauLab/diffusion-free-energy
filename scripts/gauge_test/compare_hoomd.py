"""Gauge ablation against exact TI (single species, run 000), Table I: free energies of 500 x 3, 50 x 40 and 20 x 99 runs
with and without the fitted gauge (scripts/step_sweep/run_step_sweep.py, see README) compared with HOOMD TI with exact
sampling in the same box.

    python scripts/gauge_test/compare_hoomd.py        (from the repo root)

Prints, per state point and as a summary, the error of F_ex per box (eps) = model - exact, mean over the batches, with its
standard error; also the measured difference "with - without gauge" next to the deterministic quadrature bias of the
gauge term (gauge_bias below), as a consistency check. Writes scripts/gauge_test/data/gauge_table.tex (tabular for the
paper).
"""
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

DATA = f"{ROOT}/scripts/gauge_test/data"
EPS = 0.8
FILES = {"gauge": f"{DATA}/sweep_gauge.jsonl", "no gauge": f"{DATA}/sweep_nogauge.jsonl"}
GRIDS = [(500, 3), (50, 40), (20, 99)]
torch.set_default_device("cpu")

ti = np.load(f"{ROOT}/data/pressure_internal_energy_hoomd_cache/hoomd_pure_hmc_ti_rc3p0.npz", allow_pickle=True)
REF = {}
for r in ti["results"]:
    REF.setdefault((int(r["N"]), round(float(r["T"]), 2)), []).append(float(r["F_ex"]))
REF = {k: np.mean(v) for k, v in REF.items()}

# deterministic quadrature bias of the gauge term, for the consistency check
net = DiffusionModule.load_from_checkpoint(glob.glob(f"{ROOT}/logs/train/runs/000_*/checkpoints/last_gauge.ckpt")[0],
                                           map_location="cpu").eval().net
net.gauge.double()


def gauge_bias(N, K):
    def c_dc(t):
        t = torch.tensor(t, dtype=torch.float64, requires_grad=True)
        c = N * net.gauge(t, torch.full(t.shape, float(N), dtype=torch.float64), None, None) \
            / (net.sigma_min ** (1 - t) * net.sigma_max ** t)
        return c.detach().numpy(), torch.autograd.grad(c.sum(), t)[0].numpy()
    c, _ = c_dc(np.array([0.0, 1.0]))
    _, d = c_dc(np.linspace(0, 1, K + 1))
    return -(simpson(d, dx=1 / K) - (c[1] - c[0]))       # bias of F_ex without the gauge


recs = {}
for name, path in FILES.items():
    if not os.path.exists(path):
        print(f"missing {path} -- run scripts/step_sweep/run_step_sweep.py first (see README)")
        continue
    for line in open(path):
        r = json.loads(line)
        recs.setdefault((name, r["steps"], r["eq"], r["N"], round(r["T"], 2)), []).append(-r["F"])   # stored F = -F_ex

res = {}
print(f"{'grid':>7} {'N':>4} {'T*':>5} | " + " ".join(f"{'dF_ex ' + n:>17}" for n in FILES) +
      f" | {'with - without':>14} {'expected':>9}   (eps per box)")
for steps, eq in GRIDS:
    for (N, T) in sorted(REF):
        line = f"{steps:>4}x{eq:<2} {N:>4} {T / EPS:5.2f} | "
        vals = {}
        for name in FILES:
            F = recs.get((name, steps, eq, N, T))
            if not F:
                line += f"{'-':>17} "
                continue
            err = (np.mean(F) - REF[(N, T)]) / EPS
            se = np.std(F, ddof=1) / np.sqrt(len(F)) / EPS if len(F) > 1 else np.nan
            vals[name] = (err, se)
            res.setdefault((name, steps, eq), []).append(err)
            line += f"{err:+9.2f} ± {se:5.2f} "
        if len(vals) == 2:
            line += f"| {vals['gauge'][0] - vals['no gauge'][0]:+14.2f} {-gauge_bias(N, steps) / EPS:+9.2f}"
        print(line)

print("\nsummary over the 9 state points (eps per box): mean error, RMS error")
rows = []
for steps, eq in GRIDS:
    for name in FILES:
        e = res.get((name, steps, eq))
        if e:
            print(f"  {steps:>3} x {eq:<2} {name:9s}: mean {np.mean(e):+6.2f}   RMS {np.sqrt(np.mean(np.square(e))):5.2f}"
                  f"   max |.| {np.max(np.abs(e)):5.2f}   ({len(e)} points)")
            rows.append((steps, eq, name, np.mean(e), np.sqrt(np.mean(np.square(e))), np.max(np.abs(e))))

with open(f"{DATA}/gauge_table.tex", "w") as f:
    f.write("\\begin{tabular}{llrrr}\n diffusion $\\times$ corrector steps & gauge & mean & RMS & max \\\\ \\hline\n")
    for steps, eq, name, m, rms, mx in rows:
        f.write(f" ${steps} \\times {eq}$ & {'yes' if name == 'gauge' else 'no'} & ${m:+.2f}$ & ${rms:.2f}$ & ${mx:.2f}$ \\\\\n")
    f.write("\\end{tabular}\n")
print(f"\nwrote {DATA}/gauge_table.tex")
