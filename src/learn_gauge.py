"""Fit a fresh gauge offset for an already trained diffusion model.

Denoising score matching only constrains grad_x of the energy, so the network's mean energy at
each diffusion time t is arbitrary. That x-independent offset never changes the score or the
sampled ensembles, but it dominates the TI integrand <dU/dt>. The gauge `GaugeOffset` is an MLP g(t, N[, T][, species fractions]); the
model uses E_nn - N * g.

Because the gauge is invisible to the score (and the joint gauge loss uses a stop-gradient),
fitting it after training on the frozen network is equivalent to training it jointly (for the
unweighted fit; fit.sigma_weighted=true reweights the residual, see below) -- but with a fixed
target, as many samples as wanted, and no shared learning-rate schedule.

Steps:
  1. load `checkpoints/<checkpoint>` of run <log_number> and freeze the network,
  2. noise the run's own training configurations at uniformly drawn t (exactly as in training) and
     record the network's per-particle energy without any gauge (the regression target),
  3. fit a freshly initialised GaugeOffset MLP to it (any gauge already in the model is replaced),
  4. report the leftover offset per density and t range on the validation split (+ plot, csv),
  5. save `checkpoints/<output>` (default last_gauge.ckpt) next to the original, which is left
     untouched; the dataset scripts load it with `use_gauge=true` (last_gauge.ckpt) or
     `use_gauge=<name>` (last_gauge_<name>.ckpt, written with `output=last_gauge_<name>.ckpt`),
  6. self-check: forces identical to the original model, energies shifted by exactly N * g.

Usage:
    python src/learn_gauge.py log_number=000 fit.sigma_weighted=true   (LJ fluid, as in the paper)
    python src/learn_gauge.py log_number=001 fit.sigma_weighted=true   (mixture)
"""

import copy
import datetime
import json
import os
from typing import Optional

import hydra
import numpy as np
import rootutils
import torch
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

# this import registers custom omegaconf resolvers
import src.utils.omegaconf_resolvers  # noqa: E402, F401
from src.models.components.gauge_offset import GaugeOffset  # noqa: E402
from src.models.diffusion_module import DiffusionModule  # noqa: E402
from src.prepare_mcmc_multi_temp import find_run_folder  # noqa: E402
from src.utils import extras  # noqa: E402


@torch.no_grad()
def generate_targets(net, dataloader, num_samples: int, device: str, num_species: int = 1) -> dict:
    """Per-particle network energy (no gauge) of noised configurations at uniformly drawn t.

    Noising follows DiffusionNet.forward: x_t = (x_0 + sigma(t) z) mod 1, one t per configuration.
    Loops over the dataloader as often as needed to collect `num_samples` configurations.
    """
    t_all, n_all, T_all, frac_all, e_all = [], [], [], [], []
    collected = 0
    while collected < num_samples:
        for b in dataloader:
            b = b.to(device)
            B = b.num_graphs
            species = b.species if hasattr(b, "species") else None
            t = torch.rand(B, device=device)
            x = (b.pos + net.sigma(t)[b.batch].unsqueeze(-1) * torch.randn_like(b.pos)) % 1
            e_raw = net.get_energy_network(x, species, b.batch, t, b.temperature, use_gauge=False)
            n = torch.bincount(b.batch, minlength=B)
            t_all.append(t.cpu())
            n_all.append(n.cpu())
            e_all.append((e_raw / n).cpu())
            T_all.append(torch.as_tensor(b.temperature, dtype=t.dtype).reshape(-1).expand(B).cpu())
            if num_species > 1:
                counts = torch.zeros(B, num_species, device=device)
                counts.index_put_(
                    (b.batch, species.long()), torch.ones_like(t[b.batch]), accumulate=True
                )
                frac_all.append((counts / n.unsqueeze(-1)).cpu())
            collected += B
            if collected >= num_samples:
                break
    out = dict(t=torch.cat(t_all), n=torch.cat(n_all), T=torch.cat(T_all), e=torch.cat(e_all))
    out["fractions"] = torch.cat(frac_all) if frac_all else None
    return {k: (v[:num_samples] if v is not None else None) for k, v in out.items()}


def gauge_predict(gauge: GaugeOffset, data: dict, idx=None) -> torch.Tensor:
    sel = lambda v: v if idx is None else v[idx]
    fr = None if data["fractions"] is None else sel(data["fractions"])
    return gauge(sel(data["t"]), sel(data["n"]), sel(data["T"]), fr)


def fit_gauge(
    gauge: GaugeOffset,
    data: dict,
    steps: int,
    batch_size: int,
    lr: float,
    lr_min: float,
    log_every: int = 2000,
    weight_fn=None,
) -> list:
    """Least-squares fit of the per-particle offset (the joint gauge loss when weight_fn is None).

    weight_fn: optional per-sample residual weight w(t) (residual -> w(t) (e - g)); None = unweighted.
    """
    opt = torch.optim.Adam(gauge.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_min)
    n_data = data["t"].shape[0]
    history = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_data, (batch_size,), device=data["t"].device)
        resid = data["e"][idx] - gauge_predict(gauge, data, idx)
        if weight_fn is not None:
            resid = resid * weight_fn(data["t"][idx])
        loss = (resid**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            history.append((step, loss.item()))
            print(
                f"  step {step:6d}  loss {loss.item():.5f}  lr {sched.get_last_lr()[0]:.2e}",
                flush=True,
            )
    return history


@torch.no_grad()
def evaluate(
    gauge: GaugeOffset, data: dict, num_t_bins: int = 50, t_bands=(0.0, 0.05, 0.3, 0.7, 1.0)
) -> tuple:
    """Leftover offset (mean of e - g) per density group and t bin, and a per-band summary."""
    resid = (data["e"] - gauge_predict(gauge, data)).cpu().numpy()
    e = data["e"].cpu().numpy()
    t = data["t"].cpu().numpy()
    n = data["n"].cpu().numpy()
    groups = np.unique(n)
    if len(groups) > 20:  # continuous N: five quantile groups
        edges = np.quantile(n, np.linspace(0, 1, 6))
        gid = np.clip(np.searchsorted(edges, n, side="right") - 1, 0, 4)
        labels = [f"{int(edges[i])}-{int(edges[i + 1])}" for i in range(5)]
    else:
        gid = np.searchsorted(groups, n)
        labels = [str(int(g)) for g in groups]
    t_edges = np.linspace(0, 1, num_t_bins + 1)
    tb = np.clip(np.searchsorted(t_edges, t, side="right") - 1, 0, num_t_bins - 1)
    bins = []
    for g, lab in enumerate(labels):
        for k in range(num_t_bins):
            m = (gid == g) & (tb == k)
            if m.sum() < 5:
                continue
            bins.append(
                dict(
                    N=lab,
                    t=0.5 * (t_edges[k] + t_edges[k + 1]),
                    count=int(m.sum()),
                    target_mean=float(e[m].mean()),
                    leftover=float(resid[m].mean()),
                    spread=float(e[m].std()),
                )
            )
    summary = {}
    for lab in labels:
        for lo, hi in zip(t_bands[:-1], t_bands[1:]):
            vals = [b["leftover"] for b in bins if b["N"] == lab and lo <= b["t"] < hi]
            if vals:
                summary[f"N={lab} t=[{lo},{hi})"] = dict(
                    leftover_rms=float(np.sqrt(np.mean(np.square(vals)))),
                    leftover_max=float(np.max(np.abs(vals))),
                )
    return bins, summary, float(np.mean(resid**2))


def save_gauge_checkpoint(
    src_path: str, out_path: str, gauge: GaugeOffset, gauge_loss_weight: float, meta: dict
) -> None:
    """Copy of the source checkpoint with the gauge set on the pickled DiffusionNet
    (hyper_parameters)
    and its weights in the state_dict. Works for models trained with or without a gauge."""
    ck = torch.load(src_path, map_location="cpu", weights_only=False)
    net = ck["hyper_parameters"]["net"]
    gauge_cpu = copy.deepcopy(gauge).cpu()
    net.gauge = gauge_cpu
    net.gauge_loss_weight = gauge_loss_weight
    net.last_gauge_loss = None
    sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith("net.gauge.")}
    sd.update({f"net.gauge.{k}": v.clone() for k, v in gauge_cpu.state_dict().items()})
    ck["state_dict"] = sd
    ck["gauge_fit"] = meta
    torch.save(ck, out_path)


@torch.no_grad()
def self_check(
    src_path: str, out_path: str, device: str, n: int = 60, num_graphs: int = 4
) -> dict:
    """Forces of the new checkpoint must equal the original's; energies differ by N * g."""
    orig = DiffusionModule.load_from_checkpoint(src_path, map_location=device).net.eval()
    new = DiffusionModule.load_from_checkpoint(out_path, map_location=device).net.eval()
    gen = torch.Generator(device="cpu").manual_seed(0)
    pos = torch.rand(num_graphs * n, 3, generator=gen).to(device)
    batch = torch.arange(num_graphs, device=device).repeat_interleave(n)
    species = torch.zeros(num_graphs * n, dtype=torch.long, device=device)
    t = torch.linspace(0.05, 0.9, num_graphs, device=device)
    T = torch.ones(num_graphs, device=device)
    with torch.enable_grad():
        f_orig, _ = orig.force(pos.clone(), species, T, batch, t.clone(), use_gauge=False)
        f_new, _ = new.force(pos.clone(), species, T, batch, t.clone())
    e_raw = new.get_energy_network(pos, species, batch, t, T, use_gauge=False)
    e_new = new.get_energy_network(pos, species, batch, t, T)
    offset = new.gauge_offset_energy(species, batch, t, T)
    return dict(
        max_force_diff=float((f_orig - f_new).abs().max()),
        max_force=float(f_orig.abs().max()),
        max_energy_shift_error=float((e_raw - e_new - offset).abs().max()),
    )


def save_plot(bins: list, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = sorted({b["N"] for b in bins}, key=lambda s: float(s.split("-")[0]))
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for k, lab in enumerate(labels):
        bb = sorted((b for b in bins if b["N"] == lab), key=lambda b: b["t"])
        col = cmap(k / max(len(labels) - 1, 1))
        t = [b["t"] for b in bb]
        axes[0].plot(
            t, [b["target_mean"] for b in bb], "-", color=col, lw=1.5, label=f"N={lab} network"
        )
        axes[0].plot(t, [b["target_mean"] - b["leftover"] for b in bb], "--", color=col, lw=1.2)
        axes[1].plot(
            t, [b["leftover"] for b in bb], "o-", ms=3, color=col, lw=1.2, label=f"N={lab}"
        )
    axes[0].set_title("network mean energy / N (solid) vs. gauge (dashed)", fontsize=11)
    axes[1].axhspan(-0.05, 0.05, color="0.85", zorder=0, label="±0.05")
    axes[1].axhline(0, color="0.3", lw=0.8)
    axes[1].set_title("leftover offset per particle (validation)", fontsize=11)
    for ax in axes:
        ax.set_xlabel("t")
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(fontsize=7, frameon=False, ncol=2)
    axes[0].set_ylabel("per-particle energy")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def learn_gauge(cfg: DictConfig) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    run_folder = find_run_folder(str(cfg.log_number))
    src_path = str(run_folder / "checkpoints" / cfg.checkpoint)
    out_path = str(run_folder / "checkpoints" / cfg.output)
    report_dir = run_folder / "gauge_fit"
    report_dir.mkdir(exist_ok=True)
    print(f"run folder: {run_folder}\nsource checkpoint: {src_path}\noutput: {out_path}")

    # 1. frozen network
    net = DiffusionModule.load_from_checkpoint(src_path, map_location=device).net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    num_species = getattr(net.energy_net, "num_species", 1)

    # 2. targets from the run's own data
    run_cfg = OmegaConf.load(run_folder / ".hydra" / "config.yaml")
    run_cfg.data.batch_size = cfg.targets.batch_size
    dm = hydra.utils.instantiate(run_cfg.data)
    dm.prepare_data()
    dm.setup("fit")
    print(
        f"generating {cfg.targets.num_samples} training / {cfg.targets.num_val_samples} "
        "validation targets ..."
    )
    train = generate_targets(
        net, dm.train_dataloader(), cfg.targets.num_samples, device, num_species
    )
    val = generate_targets(
        net, dm.val_dataloader(), cfg.targets.num_val_samples, device, num_species
    )
    train = {k: (v.to(device) if v is not None else None) for k, v in train.items()}
    val = {k: (v.to(device) if v is not None else None) for k, v in val.items()}

    # 3. fresh gauge
    gauge = GaugeOffset(
        hidden_dim=cfg.gauge.hidden_dim,
        num_layers=cfg.gauge.num_layers,
        n_ref=cfg.gauge.n_ref,
        use_temperature=cfg.gauge.use_temperature,
        num_species=num_species,
    ).to(device)
    print(
        f"fitting GaugeOffset ({cfg.gauge.num_layers}x{cfg.gauge.hidden_dim}, "
        f"{sum(p.numel() for p in gauge.parameters())} parameters) for {cfg.fit.steps} steps ..."
    )
    # sigma_weighted: fit the offset in model-energy units U = E/sigma(t), i.e. residual * sigma_min/sigma(t).
    # Needed when the network energy enters U without a vanishing prefactor at small t
    # (interpolation_float="none"), where a leftover offset is amplified by 1/sigma(t) (up to sigma_max/sigma_min).
    weight_fn = None
    if cfg.fit.get("sigma_weighted", False):
        weight_fn = lambda t: net.sigma_min / net.sigma(t)
        print("sigma-weighted fit: residual * sigma_min / sigma(t)")
    history = fit_gauge(
        gauge, train, cfg.fit.steps, cfg.fit.batch_size, cfg.fit.lr, cfg.fit.lr_min,
        weight_fn=weight_fn,
    )

    # 4. report on the validation split
    bins, summary, val_mse = evaluate(gauge, val)
    print("\nleftover offset per particle on the validation split (target: |leftover| <~ 0.05):")
    for key, v in summary.items():
        print(f"  {key:28s} rms {v['leftover_rms']:.3f}   max {v['leftover_max']:.3f}")
    print(f"validation loss (incl. configuration-to-configuration spread): {val_mse:.4f}")
    with open(report_dir / f"{cfg.output}.bins.json", "w") as fh:
        json.dump(bins, fh)
    save_plot(bins, str(report_dir / f"{cfg.output}.png"))

    # 5. save
    meta = dict(
        source_checkpoint=cfg.checkpoint,
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        config=OmegaConf.to_container(cfg, resolve=True),
        val_loss=val_mse,
        summary=summary,
        history=history,
    )
    save_gauge_checkpoint(src_path, out_path, gauge, getattr(net, "gauge_loss_weight", 1.0), meta)
    with open(report_dir / f"{cfg.output}.summary.json", "w") as fh:
        json.dump({k: v for k, v in meta.items() if k != "history"}, fh, indent=2)
    print(f"saved {out_path}\nreport: {report_dir}")

    # 6. self-check
    check = self_check(src_path, out_path, device)
    print(
        f"self-check: max |force difference| {check['max_force_diff']:.2e} "
        f"(max |force| {check['max_force']:.2e}), "
        f"max energy-shift error {check['max_energy_shift_error']:.2e}"
    )
    return dict(summary=summary, val_loss=val_mse, check=check)


@hydra.main(version_base="1.3", config_path="../configs", config_name="learn_gauge.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    extras(cfg)
    learn_gauge(cfg)


if __name__ == "__main__":
    main()
