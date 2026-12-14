# Small-scale Hirota PINN comparison: what the run showed

## Research point

In this small run, putting some exact-solution training labels into the rogue wave's high-gradient region improved accuracy near the peak, but made the overall-domain solution worse. Randomly pooling initial and boundary samples by itself changed accuracy very little. The result supports a narrow point: **where training labels are placed can trade local accuracy against global accuracy, and a single final loss or global score can hide that tradeoff.**

This is a three-seed pilot inspired by Sun, Tian, and Li (2024), not a full reproduction of their reported results. The study tests only the paper's first-order rogue wave. It does not test the second-order wave, the noise cases, their network sizes, or their 100,000 total optimizer iterations.

## What was run

We solved the paper's first-order rogue-wave solution of the focusing Hirota equation on `x in [-2,2]`, `t in [-3,3]`, using `alpha = 1`. Each paired comparison used the same 3-hidden-layer, 24-unit tanh network; 192 interior PDE collocation points; 180 labeled observations; 15 L-BFGS iterations followed by 450 Adam steps; and seeds 11, 23, and 37.

- **PINN:** 90 labels on the stated initial line and 90 on the Dirichlet boundaries.
- **MTPINN:** 180 labels sampled from the pooled initial/boundary candidate set and optimized with one pooled data loss.
- **PMTPINN:** 120 pooled initial/boundary labels plus 60 exact-solution labels selected from a screened high-gradient region.

Accuracy was measured on the same independent 121 x 121 evaluation grid for all runs. “Peak” means grid points where the exact solution has `|q| >= 2`. Lower errors are better. Values below are mean ± sample standard deviation across three seeds.

Before training, the exact wave was substituted into the implemented PDE residual at three float64 points; the maximum absolute residual was `1.665e-16`.

| Model | Final training loss | Dense-grid relative L2 | Peak-region relative L2 | Dense-grid absolute MAE | Peak-region absolute MAE |
|---|---:|---:|---:|---:|---:|
| PINN | 0.0619 ± 0.0094 | 0.5857 ± 0.0016 | 1.2073 ± 0.0054 | 0.2798 ± 0.0117 | 2.9605 ± 0.0136 |
| MTPINN | 0.0814 ± 0.0141 | 0.5803 ± 0.0123 | 1.1927 ± 0.0229 | 0.2855 ± 0.0123 | 2.9243 ± 0.0567 |
| PMTPINN | 0.3211 ± 0.0177 | 0.7665 ± 0.0062 | 0.6935 ± 0.0213 | 0.6210 ± 0.0171 | 1.6719 ± 0.0357 |

All three methods reduced their training loss from initialization. The PMTPINN's peak-region relative L2 was about **42.6% lower** than the PINN's, while its whole-domain relative L2 was about **30.9% higher**. That localized gain appeared in all three seeds. MTPINN's mean whole-domain relative L2 was only about **0.9% lower** than PINN's, and the paired seed results did not show a consistent improvement across all three seeds.

## Interpretation

The focused high-gradient labels did help this small network reproduce the rogue-wave core. With the same total number of labeled points, that focus left fewer ordinary initial/boundary observations and the global error rose. PMTPINN also finished with the largest PDE and data losses, so its better peak score did not come from a lower aggregate training objective. This is exactly why both loss and spatially resolved accuracy are reported.

The global errors are still large: relative L2 is roughly 0.58 for PINN/MTPINN and 0.77 for PMTPINN. Treat the result as a qualitative demonstration of a local/global tradeoff under a tight training budget, not evidence that PMTPINN is generally superior or that the paper's full claims were reproduced. Three seeds are too few for a strong statistical claim, and PMTPINN uses exact solution labels in its peak region by design.

## Reproduce

The runnable script is [recreate_hirota_small.py](../experiments/recreate_hirota_small.py). It writes per-seed CSV and aggregate JSON files. The source-derived setup and run instructions are in [REPRODUCTION_PLAN.md](REPRODUCTION_PLAN.md). The raw files for this run are [hirota_small_scale_runs.csv](../results/hirota_small_scale_runs.csv) and [hirota_small_scale_summary.json](../results/hirota_small_scale_summary.json).

Source paper: Shi-fei Sun, Shi-fang Tian, and Biao Li, “The data-driven rogue waves of the Hirota equation by using Mix-training PINNs approach,” *Physica D: Nonlinear Phenomena* 465 (2024), 134202, DOI: 10.1016/j.physd.2024.134202.

