# Small-Scale PINN Study: Hirota Rogue Wave

This repository contains a compact experimental study inspired by Sun, Tian, and Li, “The data-driven rogue waves of the Hirota equation by using Mix-training PINNs approach,” *Physica D* 465 (2024), 134202. It is a small pilot, not a full reproduction of the paper.

## Research question

With a fixed label budget, how do standard PINN, mix-training PINN (MTPINN), and prior-information mix-training PINN (PMTPINN) compare on the first-order rogue wave of the Hirota equation? Accuracy is measured both over the full domain and in the localized high-amplitude peak region.

## Main result

Across three seeds, MTPINN changed full-domain relative L2 error only slightly versus PINN (0.5803 vs 0.5857). PMTPINN lowered peak-region relative L2 error by about 42.6% (0.6935 vs 1.2073), while raising full-domain relative L2 error by about 30.9% (0.7665 vs 0.5857). The observed result is a local-versus-global accuracy tradeoff in this small setting. PMTPINN receives 60 exact-solution labels selected from the high-gradient region, so that prior information is part of the method and must be disclosed.

See [reports/SMALL_SCALE_RESULTS.md](reports/SMALL_SCALE_RESULTS.md) for the full interpretation and per-seed summary.

## Study setup

- First-order rogue-wave solution of the focusing Hirota equation, alpha = 1
- Three seeds: 11, 23, and 37
- Same 3-hidden-layer, 24-unit tanh network for all methods
- 180 labeled points and 192 interior PDE collocation points per method
- 15 L-BFGS iterations followed by 450 Adam steps
- Dense evaluation on a 121 x 121 grid; peak region defined by exact |q| >= 2
- Float64 substitution of the reference wave gave maximum absolute PDE residual 1.665e-16 at three checked points

## Reproduce on Windows

From the repository root, create an environment and install the CPU packages:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe experiments\recreate_hirota_small.py
```

The run writes `results/hirota_small_scale_runs.csv` and `results/hirota_small_scale_summary.json`.

## Repository layout

```text
experiments/  runnable experiment
results/      per-seed CSV and aggregate JSON
reports/      protocol and interpretation
work/         local scratch files; excluded from Git
.venv/        local Python environment; excluded from Git
```

## Scope and limits

This pilot covers only the first-order rogue wave with three seeds and 465 optimizer iterations in total per fit. It does not include the paper’s second-order wave, noise robustness study, original network widths/depths, or 100,000 optimizer iterations. Its outcome should not be presented as a full reproduction or as evidence of a general PINN result.

## Source

Shi-fei Sun, Shi-fang Tian, and Biao Li (2024), “The data-driven rogue waves of the Hirota equation by using Mix-training PINNs approach,” *Physica D: Nonlinear Phenomena* 465, 134202. DOI: [10.1016/j.physd.2024.134202](https://doi.org/10.1016/j.physd.2024.134202).
