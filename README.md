# Learning free-energy equations of state from energy-based diffusion models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and data for the paper *Learning free-energy equations of state from energy-based diffusion models*
(G. Gerhartz, T. Bereau, in preparation).

![Overview of the method](assets/fig1.png)

An energy-based diffusion model, trained on equilibrium configurations at a **single temperature**, defines for every state point a path of distributions from the ideal gas to the target system. Thermodynamic integration along this path, with Metropolis-adjusted (GHMC) correctors at every intermediate time and free-energy perturbation at both ends, gives absolute free energies at thousands of state points across densities, temperatures and compositions. A smooth free-energy surface fitted to these estimates yields all thermodynamic observables by automatic differentiation and phase diagrams by a convex-hull construction. The repository contains everything needed to reproduce the results of the paper for the one-component Lennard-Jones fluid and a symmetric binary Lennard-Jones mixture.

## Installation

```bash
conda env create -f environment.yaml
conda activate free_energy
```

This installs all dependencies and the package itself (`pip install -e .`). The results were obtained with Python 3.10, PyTorch 2.5.1, Lightning 2.5.0 and PyTorch Geometric 2.6.1 on a single GPU. The reference simulations in `notebooks/hoomd_*.py` need [HOOMD-blue](https://hoomd-blue.readthedocs.io) (we used 6.0, CPU) in a separate environment.

## Quick start: reproduce the figures from the included data

The trained models, the free-energy datasets and the reference results of the paper are included, so the analysis can be run directly:

```bash
cd notebooks
jupyter notebook viz_observables_comparison.ipynb      # LJ fluid: Figs. 3 and 4
jupyter notebook viz_observables_mixture_rc2p5.ipynb   # mixture: Figs. 5-7, Table II
```

Running the notebooks from top to bottom displays the paper figures and prints the values of Table II.

## Full pipeline

The two systems are run with the same five steps; the run directories are numbered in the order of training (`log_number=000` for the LJ fluid, `001` for the mixture, as in `logs/`). The defaults of steps 2–5 are the settings of the paper (σ-weighted gauge fit; K = 50 diffusion steps, M = 40 GHMC corrector steps, TI over the full interval [0, 1] with the gauge and endpoint FEP; Huber loss with δ = 0.03 and smoothness weight 10⁻⁸), with the LJ fluid as the default system; for the mixture only the sampled region, the free-energy model and the number of training points are given.

**1. Train the diffusion model.** The MCMC training data (T\* = 1.25, N = 40, 80, ..., 200; for the mixture also x = 0.2, 0.4, 0.6, 0.8) are generated automatically on the first run and cached in `data/`.

```bash
python src/train.py experiment=lj_fluid       # -> logs/train/runs/000__experiment-lj_fluid
python src/train.py experiment=lj_mixture     # -> logs/train/runs/001__experiment-lj_mixture
```

**2. Fit the gauge** (an x-independent offset of the network energy that keeps the TI integrand small and smooth).

```bash
python src/learn_gauge.py log_number=000
python src/learn_gauge.py log_number=001
```

**3. Free-energy dataset**: TI along the diffusion path with K = 50 diffusion steps and M = 40 GHMC corrector steps, 64 trajectories per state point, at state points drawn uniformly in the region of interest. Every call adds `num_points` (default 2048) state points to the same file, so the command can be repeated or run in parallel (the file is protected by a lock). The included datasets of the paper contain 5090 (LJ) and 14 071 (mixture) state points, of which 4096 and 12 288 are used to fit the free-energy surface (step 5, after a held-out validation set of 10%).

```bash
python src/create_free_energy_dataset.py log_number=000
python src/create_free_energy_dataset.py log_number=001 free_energy_dataset=mixture_full_both
```

**4. Endpoint free-energy perturbation** (and observables from the samples).

```bash
python src/add_props_free_energy_dataset.py log_number=000
python src/add_props_free_energy_dataset.py log_number=001 free_energy_dataset=mixture_full_both
```

**5. Fit the free-energy surface** (ensemble of five MLPs, Huber loss, small third-order smoothness penalty).

```bash
python src/train_free_energy_model.py log_number=000
python src/train_free_energy_model.py log_number=001 free_energy_dataset=mixture_full_both \
    free_energy_model=ensemble_two_species_symmetric num_data_points=12288
```

Dataset and model files are named by a hash of the sampling settings (e.g. `..._cd926455641a..._40_fep.h5`); with the commands above the hashes of the included files are reproduced, so step 5 can also be run on the included free-energy datasets (`free_energy_dataset_added_props/`). Step 4 rewrites the free-energy dataset of the same hash completely, so running it for the included runs replaces the included dataset by one computed from your own step 3. Steps 3–5 must use the same sampling settings: an override of one of them (e.g. `equilibrium_steps`) has to be given to all three scripts.

## Accuracy of the estimator (Table I, Fig. 2)

Free energies of the LJ fluid at nine state points for three time grids K x M, with and without the gauge, compared with exact TI in the same box:

```bash
python scripts/step_sweep/run_step_sweep.py --run 000 --ckpt last_gauge.ckpt --grid 500:3,50:40,20:99 --reps 4 \
    --out scripts/gauge_test/data/sweep_gauge.jsonl
python scripts/step_sweep/run_step_sweep.py --run 000 --ckpt last.ckpt --grid 500:3,50:40,20:99 --reps 4 \
    --out scripts/gauge_test/data/sweep_nogauge.jsonl
python scripts/gauge_test/compare_hoomd.py       # Table I
python scripts/gauge_test/analyze_gauge.py       # data of Fig. 2: TI integrand with and without the gauge
```

## Units and conventions

- All quantities are stored in model units. The LJ well depth enters the configs as `eps = 0.4`, but the pair energy
  is summed over ordered pairs, so the effective well depth is ε = 0.8 model units. Reduced units follow as
  T\* = T / 0.8, F/ε = F / 0.8, P\* = P / 0.8; densities are ρ\* = N / 216 (box length L = 6σ).
- Positions are stored in box units (L = 1); lengths in the configs (`truncation_distance`, network cutoff) are
  therefore given in units of L.
- The datasets store F = −F_ex, the negative excess free energy of the whole box.

## Citation

```bibtex
@article{gerhartz2026learning,
  title   = {Learning free-energy equations of state from energy-based diffusion models},
  author  = {Gerhartz, Gerrit and Bereau, Tristan},
  year    = {2026},
  note    = {in preparation}
}
```

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
