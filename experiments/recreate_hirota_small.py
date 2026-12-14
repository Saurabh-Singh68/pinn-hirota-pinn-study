"""Small-scale, paper-inspired comparison of PINN, MTPINN, and PMTPINN.

This is a compact experiment for the first-order rogue wave in Sun, Tian & Li
(Physica D 465, 2024, 134202). It is a scaled study, not a full reproduction.
Run from the project root with: python experiments/recreate_hirota_small.py
"""

from __future__ import annotations

import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Small-scale settings. The paper uses 50,000 L-BFGS + 50,000 Adam steps and
# 30-60 neurons across 4-6 hidden layers; this pilot uses much less compute.
SEEDS = [11, 23, 37]
WIDTH = 24
DEPTH = 3
N_LABELS = 180
N_COLLOCATION = 192
LBFGS_STEPS = 15
ADAM_STEPS = 450
ADAM_LR = 8e-4
ALPHA = 1.0
GRID_N = 121
DEVICE = torch.device("cpu")
torch.set_num_threads(1)


def exact_solution(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Complex first-order rogue wave, returned as (..., 2) real/imag parts."""
    den = 1.0 + 4.0 * (t + 6.0 * ALPHA * x) ** 2 + 4.0 * x**2
    a = 1.0 - 4.0 / den
    b = -8.0 * x / den
    c, s = torch.cos(x), torch.sin(x)
    return torch.cat((a * c - b * s, a * s + b * c), dim=1)


class PINN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(2, WIDTH), nn.Tanh()]
        for _ in range(DEPTH - 1):
            layers.extend((nn.Linear(WIDTH, WIDTH), nn.Tanh()))
        layers.append(nn.Linear(WIDTH, 2))
        self.net = nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        # Scale x in [-2,2] and t in [-3,3] to comparable input magnitudes.
        scaled = torch.stack((xt[:, 0] / 2.0, xt[:, 1] / 3.0), dim=1)
        return self.net(scaled)


class ExactField(nn.Module):
    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return exact_solution(xt[:, 0:1], xt[:, 1:2])


def d(output: torch.Tensor, xt: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.autograd.grad(
        output,
        xt,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
    )[0][:, dim : dim + 1]


def hirota_residual(model: nn.Module, xt0: torch.Tensor) -> torch.Tensor:
    xt = xt0.detach().clone().requires_grad_(True)
    uv = model(xt)
    u, v = uv[:, 0:1], uv[:, 1:2]
    ux, vx = d(u, xt, 0), d(v, xt, 0)
    ut, vt = d(u, xt, 1), d(v, xt, 1)
    utt, vtt = d(ut, xt, 1), d(vt, xt, 1)
    uttt, vttt = d(utt, xt, 1), d(vtt, xt, 1)
    amp2 = u.square() + v.square()

    # i*q_x + 1/2*q_tt + |q|^2*q - i*(q_ttt + 6*|q|^2*q_t) = 0
    r_real = -vx + 0.5 * utt + amp2 * u + vttt + 6.0 * amp2 * vt
    r_imag = ux + 0.5 * vtt + amp2 * v - uttt - 6.0 * amp2 * ut
    return torch.cat((r_real, r_imag), dim=1)


def make_candidates(seed: int, n_each: int = 720) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    # The source paper's stated initial line is t=0 with x in [-2,2].
    x_i = -2.0 + 4.0 * torch.rand((n_each, 1), generator=gen)
    ic = torch.cat((x_i, torch.zeros_like(x_i)), dim=1)
    # Dirichlet values on both x-edges, with t sampled across [-3,3].
    x_b = torch.where(torch.rand((n_each, 1), generator=gen) < 0.5, -2.0, 2.0)
    t_b = -3.0 + 6.0 * torch.rand((n_each, 1), generator=gen)
    bc = torch.cat((x_b, t_b), dim=1)
    colloc = torch.cat(
        (
            -2.0 + 4.0 * torch.rand((N_COLLOCATION, 1), generator=gen),
            -3.0 + 6.0 * torch.rand((N_COLLOCATION, 1), generator=gen),
        ),
        dim=1,
    )
    return ic, bc, colloc


def select_training_sets(
    seed: int,
    ic_pool: torch.Tensor,
    bc_pool: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Equal label-count comparison; PMTPINN spends 1/3 labels in the peak region."""
    gen = torch.Generator().manual_seed(seed + 9000)
    n_per_class = N_LABELS // 2
    ic_ix = torch.randperm(len(ic_pool), generator=gen)[:n_per_class]
    bc_ix = torch.randperm(len(bc_pool), generator=gen)[:n_per_class]
    plain_ic, plain_bc = ic_pool[ic_ix], bc_pool[bc_ix]

    # MTPINN: choose from a pooled initial/boundary candidate set, then mix the
    # selected observations in one data loss, as in the paper's MSE_IB term.
    mixed_pool = torch.cat((ic_pool, bc_pool), dim=0)
    mixed_ix = torch.randperm(len(mixed_pool), generator=gen)[:N_LABELS]
    mixed = mixed_pool[mixed_ix]

    # PMTPINN: use 1/3 of the same total observation budget for exact labels in
    # a high-gradient region, selected by an exact-gradient screening step.
    n_peak = N_LABELS // 3
    n_regular = N_LABELS - n_peak
    regular_ix = torch.randperm(len(mixed_pool), generator=gen)[:n_regular]
    regular = mixed_pool[regular_ix]
    candidates = torch.cat(
        (
            -1.0 + 2.0 * torch.rand((6000, 1), generator=gen),
            -3.0 + 6.0 * torch.rand((6000, 1), generator=gen),
        ),
        dim=1,
    ).requires_grad_(True)
    q = exact_solution(candidates[:, 0:1], candidates[:, 1:2])
    grad_u = torch.autograd.grad(q[:, 0].sum(), candidates, retain_graph=True)[0]
    grad_v = torch.autograd.grad(q[:, 1].sum(), candidates)[0]
    grad_norm = torch.sqrt((grad_u.square() + grad_v.square()).sum(dim=1))
    top_ix = torch.topk(grad_norm, k=1200).indices
    chosen_top = top_ix[torch.randperm(len(top_ix), generator=gen)[:n_peak]]
    peak = candidates.detach()[chosen_top]
    pmixed = torch.cat((regular, peak), dim=0)

    return {
        "PINN": (plain_ic, plain_bc),
        "MTPINN": (mixed, torch.empty((0, 2))),
        "PMTPINN": (pmixed, torch.empty((0, 2))),
    }


def training_loss(
    model: nn.Module,
    colloc: torch.Tensor,
    labels: tuple[torch.Tensor, torch.Tensor],
    method: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = hirota_residual(model, colloc)
    loss_pde = residual.square().mean()
    first, second = labels
    if method == "PINN":
        y1 = exact_solution(first[:, 0:1], first[:, 1:2])
        y2 = exact_solution(second[:, 0:1], second[:, 1:2])
        loss_data = 0.5 * ((model(first) - y1).square().mean() + (model(second) - y2).square().mean())
    else:
        y = exact_solution(first[:, 0:1], first[:, 1:2])
        loss_data = (model(first) - y).square().mean()
    return loss_pde + loss_data, loss_pde.detach(), loss_data.detach()


def eval_metrics(model: nn.Module) -> dict[str, float]:
    axis_x = torch.linspace(-2.0, 2.0, GRID_N)
    axis_t = torch.linspace(-3.0, 3.0, GRID_N)
    xx, tt = torch.meshgrid(axis_x, axis_t, indexing="ij")
    points = torch.stack((xx.reshape(-1), tt.reshape(-1)), dim=1)
    truth_parts, pred_parts = [], []
    with torch.no_grad():
        for block in points.split(4096):
            truth_parts.append(exact_solution(block[:, 0:1], block[:, 1:2]))
            pred_parts.append(model(block))
    truth, pred = torch.cat(truth_parts), torch.cat(pred_parts)
    err2 = (pred - truth).square().sum(dim=1)
    true2 = truth.square().sum(dim=1)
    abs_err = torch.sqrt(err2)
    peak_mask = torch.sqrt(true2) >= 2.0
    return {
        "relative_l2": float(torch.sqrt(err2.sum() / true2.sum())),
        "absolute_mae": float(abs_err.mean()),
        "peak_region_relative_l2": float(torch.sqrt(err2[peak_mask].sum() / true2[peak_mask].sum())),
        "peak_region_mae": float(abs_err[peak_mask].mean()),
        "peak_region_points": int(peak_mask.sum()),
        "max_absolute_error": float(abs_err.max()),
    }


def validate_reference_solution() -> float:
    """Check the stated exact wave against the implemented PDE residual in float64."""
    points = torch.tensor(
        [[-1.2, 0.4], [-0.25, -0.7], [0.8, 1.1]],
        dtype=torch.float64,
        device=DEVICE,
    )
    max_residual = float(hirota_residual(ExactField(), points).detach().abs().max())
    if max_residual > 1e-8:
        raise RuntimeError(f"Reference wave fails the Hirota residual check: {max_residual:.3e}")
    return max_residual


def run_one(seed: int, method: str) -> dict[str, float | int | str]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ic_pool, bc_pool, colloc = make_candidates(seed)
    trainsets = select_training_sets(seed, ic_pool, bc_pool)
    labels = trainsets[method]
    model = PINN().to(DEVICE)
    initial, initial_pde, initial_data = training_loss(model, colloc, labels, method)
    initial_total_loss = float(initial.detach())
    initial_pde_loss = float(initial_pde)
    initial_data_loss = float(initial_data)

    # Preserve the source paper's optimizer order at a much smaller iteration cap.
    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=0.8, max_iter=LBFGS_STEPS,
        line_search_fn="strong_wolfe", tolerance_grad=1e-8, tolerance_change=1e-10,
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = training_loss(model, colloc, labels, method)
        loss.backward()
        return loss

    start = time.perf_counter()
    optimizer.step(closure)
    after_lbfgs, after_lbfgs_pde, after_lbfgs_data = training_loss(model, colloc, labels, method)
    adam = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
    for step in range(ADAM_STEPS):
        adam.zero_grad(set_to_none=True)
        loss, loss_pde, loss_data = training_loss(model, colloc, labels, method)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for seed={seed}, method={method}, step={step}")
        loss.backward()
        adam.step()
    final, final_pde, final_data = training_loss(model, colloc, labels, method)
    metrics = eval_metrics(model)
    return {
        "seed": seed,
        "method": method,
        "initial_total_loss": initial_total_loss,
        "initial_pde_loss": initial_pde_loss,
        "initial_data_loss": initial_data_loss,
        "after_lbfgs_total_loss": float(after_lbfgs.detach()),
        "after_lbfgs_pde_loss": float(after_lbfgs_pde),
        "after_lbfgs_data_loss": float(after_lbfgs_data),
        "final_total_loss": float(final.detach()),
        "final_pde_loss": float(final_pde),
        "final_data_loss": float(final_data),
        "runtime_seconds": time.perf_counter() - start,
        **metrics,
    }


def main() -> None:
    exact_check = validate_reference_solution()
    print(f"Exact-wave maximum residual check: {exact_check:.3e}", flush=True)
    rows: list[dict[str, float | int | str]] = []
    for seed in SEEDS:
        for method in ("PINN", "MTPINN", "PMTPINN"):
            row = run_one(seed, method)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    csv_path = RESULTS / "hirota_small_scale_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {
        "study": "small-scale first-order Hirota rogue-wave PINN comparison",
        "exact_wave_residual_check_max_abs": exact_check,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(DEVICE),
        },
        "seeds": SEEDS,
        "settings": {
            "width": WIDTH,
            "hidden_layers": DEPTH,
            "labels_per_method": N_LABELS,
            "collocation_points": N_COLLOCATION,
            "lbfgs_steps": LBFGS_STEPS,
            "adam_steps": ADAM_STEPS,
            "alpha": ALPHA,
            "evaluation_grid": f"{GRID_N}x{GRID_N}",
            "peak_region_definition": "exact |q| >= 2",
        },
        "methods": {},
        "runs": rows,
    }
    for method in ("PINN", "MTPINN", "PMTPINN"):
        subset = [r for r in rows if r["method"] == method]
        summary["methods"][method] = {  # type: ignore[index]
            key: {
                "mean": float(np.mean([float(r[key]) for r in subset])),
                "sd": float(np.std([float(r[key]) for r in subset], ddof=1)),
            }
            for key in (
                "initial_total_loss", "after_lbfgs_total_loss", "final_total_loss",
                "final_pde_loss", "final_data_loss",
                "relative_l2", "absolute_mae", "peak_region_relative_l2",
                "peak_region_mae", "max_absolute_error", "runtime_seconds",
            )
        }
    json_path = RESULTS / "hirota_small_scale_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
