"""
Free energies of the LJ fluid (run 000) at the nine test state points for several time grids K x M (diffusion steps x
GHMC corrector steps), with or without the fitted gauge (Table I of the paper; analysis in scripts/gauge_test).

State points (model units, rho = N / 216): N = 120, 180, 200 at T = 0.8, 1.0, 1.2 (T* = 1.0, 1.25, 1.5). Exact
references: HOOMD TI (notebooks/hoomd_pure_hmc_ti.py) and HOOMD U (hoomd_pure_reference_points_rc3p0.npz).
Cost per trajectory ~ K x (1 + M) model evaluations. For each coarser grid K' = 250, 100, 50 that divides K, the
integrand of the run on every (K / K')-th point gives the pure quadrature error of that grid (stored as F_TI_sub_<K'>).

Every run is the pipeline of create_free_energy_dataset.py + add_props (endpoint_fep): GHMC corrector, ghmc_alpha 0.9,
integrate_to_zero, batch of 64, plus the endpoint terms (end + start). One line per run in --out (JSON lines); a rerun
skips finished runs, so the script can be restarted or run in several parallel jobs on different --points / --grid.

Usage (free_energy environment, from the repo root, GPU); the defaults are the settings of Table I (see README):
  python scripts/step_sweep/run_step_sweep.py                        # with gauge -> scripts/gauge_test/data/sweep_gauge.jsonl
  python scripts/step_sweep/run_step_sweep.py --ckpt last.ckpt       # without gauge -> .../sweep_nogauge.jsonl
  python scripts/step_sweep/run_step_sweep.py --points 180:1.0       # a single state point
Options: --run 000  --ckpt last_gauge.ckpt  --reps 4  --batch 64  --chunks 1 (split a batch on small GPUs)
         --grid steps:eq,... (default 500:3,50:40,20:99, the grids of Table I)
         --out (default scripts/gauge_test/data/sweep_gauge.jsonl, or sweep_nogauge.jsonl for --ckpt last.ckpt)
         --predictor sde (reverse SDE, used in the paper) | ode (probability-flow ODE = DDIM eta 0); runs of both
         predictors go into the same --out file and are told apart by their "predictor" field
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import src.utils.omegaconf_resolvers  # noqa: E402,F401  (resolvers used by the checkpoint's hparams)
from src.add_props_free_energy_dataset import endpoint_du, endpoint_fep_terms  # noqa: E402
from src.create_free_energy_dataset import integrate_dlogz  # noqa: E402
from src.models.diffusion_module import DiffusionModule  # noqa: E402

GRID = [(500, 3), (50, 40), (20, 99)]                                       # Table I: K (M + 1) ~ 2000
OUT_DIR = os.path.join(ROOT, "scripts", "gauge_test", "data")
POINTS = [(n, T) for n in (180, 120, 200) for T in (1.0, 0.8, 1.2)]       # exact-reference points first
SUBGRIDS = (250, 100, 50)


def parse_pairs(s, cast=(int, int)):
    return [tuple(c(v) for c, v in zip(cast, p.split(":"))) for p in s.split(",") if p]


def sample_batch(net, n, T, steps, eq, batch, chunks, device, predictor="sde"):
    """one batch of the dataset pipeline: TI integrand per t (mean over samples), per-sample TI integrals, final samples"""
    b = batch // chunks
    dlogz, pos, spec = [], [], []
    for _ in range(chunks):
        out = net.sample(b, n, steps, concentration=[1.0], temperature=T, return_everything=True,
                         equilibrium_steps=eq, use_adaptive_step_size=False, adaptive_snr=0.16,
                         only_last_timestep=False, corrector_method="ghmc", evaluate_final=True,
                         mala_init_dt=1e-5, mala_target_accept=0.574, ghmc_alpha=0.9, predictor=predictor)
        dlogz.append(out[6].detach().cpu())
        pos.append(out[3][-1].view(b, n, 3).detach().cpu())
        spec.append(out[1].view(b, n).detach().cpu())
        del out
        if device == "cuda":
            torch.cuda.empty_cache()
    return torch.cat(dlogz, dim=1).double().numpy(), torch.cat(pos).numpy(), torch.cat(spec).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="000")
    ap.add_argument("--ckpt", default="last_gauge.ckpt", help="checkpoint file in the run's checkpoints/")
    ap.add_argument("--points", default=",".join(f"{n}:{T}" for n, T in POINTS), help="N:T,N:T,... (model units)")
    ap.add_argument("--grid", default=",".join(f"{s}:{e}" for s, e in GRID), help="steps:eq,... (steps even)")
    ap.add_argument("--reps", type=int, default=4, help="independent batches per (point, grid entry)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunks", type=int, default=1, help="split each batch into this many sub-batches (GPU memory)")
    ap.add_argument("--predictor", default="sde", choices=["sde", "ode"], help="reverse SDE or probability-flow ODE")
    ap.add_argument("--out", default=None, help="JSON lines file (default: sweep_gauge.jsonl, or sweep_nogauge.jsonl "
                                                 "for --ckpt last.ckpt, in scripts/gauge_test/data)")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(OUT_DIR, "sweep_nogauge.jsonl" if args.ckpt == "last.ckpt" else "sweep_gauge.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    points = parse_pairs(args.points, (int, float))
    grid = parse_pairs(args.grid)
    assert all(s % 2 == 0 for s, _ in grid), "integrate_to_zero needs an even number of diffusion steps"
    assert args.batch % args.chunks == 0

    runs = glob.glob(os.path.join(ROOT, "logs", "train", "runs", f"{args.run}_*"))
    assert len(runs) == 1, f"run {args.run}: found {runs}"
    ckpt = os.path.join(runs[0], "checkpoints", args.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = DiffusionModule.load_from_checkpoint(ckpt, map_location=device).eval().to(device).net
    torch.set_default_device(device)
    print(f"device {device} ({torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}), checkpoint {ckpt}", flush=True)

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            if r.get("predictor", "sde") == args.predictor:
                done.add((r["N"], r["T"], r["steps"], r["eq"], r["rep"]))
    todo = [(n, T, s, e, rep) for n, T in points for rep in range(args.reps) for s, e in grid
            if (n, T, s, e, rep) not in done]
    print(f"{len(todo)} runs to do, predictor {args.predictor} ({len(done)} already in {args.out})", flush=True)

    for n, T, steps, eq, rep in todo:
        t0 = time.time()
        g, pos, spec = sample_batch(net, n, T, steps, eq, args.batch, args.chunks, device, args.predictor)
        g_mean = g.mean(axis=1)                                         # integrand at t = 1, ..., dt, 0
        f_ti = integrate_dlogz(g_mean, steps, True)
        rec = {"N": n, "T": T, "steps": steps, "eq": eq, "rep": rep, "batch": args.batch, "run": args.run,
               "ckpt": args.ckpt, "predictor": args.predictor, "cost": steps * (1 + eq), "F_TI": f_ti,
               "F_TI_trap": float(np.trapz(g_mean, dx=1 / steps)),
               "F_TI_per_sample_sem": float(np.std([integrate_dlogz(g[:, j], steps, True) for j in range(g.shape[1])],
                                                    ddof=1) / np.sqrt(g.shape[1]))}
        for sub in SUBGRIDS:                                            # pure quadrature error of coarser grids
            if sub < steps and steps % sub == 0:
                rec[f"F_TI_sub_{sub}"] = integrate_dlogz(g_mean[:: steps // sub], sub, True)
        if steps == 500:
            rec["integrand"] = np.round(g_mean, 6).tolist()
        last, end, start, du_std, ess = endpoint_fep_terms(net, pos, spec, T, steps, device)
        du = endpoint_du(net, pos, spec, T, device)
        with torch.no_grad():
            x_ = torch.as_tensor(pos, dtype=next(net.parameters()).dtype).reshape(-1, 3).to(device)
            s_ = torch.as_tensor(spec).reshape(-1).long().to(device)
            b_ = torch.arange(pos.shape[0], device=device).repeat_interleave(n)
            e_lj = net.get_energy_target_system(x_, s_, b_, torch.zeros(pos.shape[0], device=device)).double().cpu().numpy()
        fin = np.isfinite(e_lj) & (e_lj < 0)                            # E_LJ > 0: overlapping particles (a "hole")
        lw = np.where(np.isfinite(du), -(du - np.nanmin(du[np.isfinite(du)])) / T, -np.inf)
        w = np.exp(lw); w = np.where(fin, w, 0.0); w /= max(w.sum(), 1e-300)
        rec.update({"fep_end": end, "fep_start": start, "fep_last": last, "F": f_ti + end + start,
                    "E_pot_per_N": float(np.mean(e_lj[fin]) / n) if fin.any() else None,
                    "E_pot_rw_per_N": float(w @ np.where(fin, e_lj, 0.0) / n),
                    "n_overlap": int((~fin).sum()), "du_std_over_T": du_std, "ess": ess,
                    "seconds": time.time() - t0})
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{args.predictor} N={n} T={T:.2f} steps={steps:3d} eq={eq:2d} rep={rep}: F={rec['F']:.3f} (TI {f_ti:.2f}), "
              f"E_pot/N={rec['E_pot_per_N']}, overlaps={rec['n_overlap']}, ESS={ess:.1f}, {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
