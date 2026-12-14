# Compact reproduction of the Hirota rogue-wave PINN study

## Aim

This small-scale experiment follows the central comparison in Sun, Tian, and Li, “The data-driven rogue waves of the Hirota equation by using Mix-training PINNs approach,” *Physica D* 465 (2024), 134202. It asks a narrow question: with the same network, labeled-point budget, collocation budget, and training steps, does concentrating some labeled observations around the rogue wave's sharp-gradient region improve prediction accuracy?

This is a pilot inspired by the paper, not a full reproduction. It includes the first-order rogue wave only; it does not include the second-order wave, noise study, original architecture sizes, or 100,000 optimizer iterations.

## Equation and reference solution

For complex-valued `q(x,t) = u(x,t) + i v(x,t)`, use the focusing Hirota equation with `alpha = 1`:

```text
i q_x + 1/2 q_tt + |q|^2 q - i (q_ttt + 6 |q|^2 q_t) = 0
```

The exact first-order rogue wave is

```text
q(x,t) = [1 - 4(1 + 2 i x) / D] exp(i x)
D = 1 + 4(t + 6x)^2 + 4x^2
```

over `x in [-2,2]`, `t in [-3,3]`. The source paper sets the initial line at `t=0` and Dirichlet boundaries at `x=-2` and `x=2`.

## Compared methods

- **PINN:** separate initial-line and boundary losses, with 90 points from each set.
- **MTPINN:** 180 labeled initial/boundary observations sampled from one pooled set and trained with one pooled data loss.
- **PMTPINN:** the same total of 180 labeled observations, with 60 exact-solution labels selected from a screened high-gradient candidate region and 120 pooled initial/boundary observations.

The candidate pools contain 720 points for each of the initial and boundary sets. For PMTPINN, 6,000 random candidates are drawn from `x in [-1,1]`, `t in [-3,3]`; exact-solution gradient magnitude is computed at those candidates, and 60 labels are sampled from the top 20% by gradient magnitude.

All methods use the same 192 interior PDE collocation points per seed, a 3-hidden-layer tanh MLP with 24 units per layer, 15 L-BFGS iterations followed by 450 Adam steps, and the same initialization seed within each paired comparison. PMTPINN is given exact values at its extra peak-region samples; that is the paper's prior-information advantage and must be disclosed when interpreting results.

## Outcomes

Training loss is recorded before optimization, after L-BFGS, and after Adam. Accuracy is evaluated on an independent 121 x 121 dense grid using complex relative L2 error and absolute MAE. Peak-region metrics use the exact, predeclared mask `|q| >= 2`. Runs use seeds 11, 23, and 37. Results are saved as CSV and JSON under `results/`.

## Run

With Python 3.11+ installed, use these Windows commands from the project root:

```powershell
python -m pip install numpy
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python experiments/recreate_hirota_small.py
```

The measured pilot results are in [SMALL_SCALE_RESULTS.md](SMALL_SCALE_RESULTS.md), with per-seed values in the CSV and aggregate JSON. Three seeds make this an exploratory pilot, not strong statistical evidence; frame results as “consistent with” or “not observed in this small run,” never as proof of a general PINN property.
