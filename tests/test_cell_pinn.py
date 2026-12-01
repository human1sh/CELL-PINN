"""Unit tests for CELL-PINN physics guarantees, autograd monotonicity, and leak-free splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data.features import (
    CYCLE_IDX,
    FEATURE_NAMES,
    add_prognostic_features,
    build_future_cycle_ood_split,
    build_heldout_cell_split,
)
from src.eval.benchmark import compute_aging_monotonicity_violation, compute_eol_cycle_mae
from src.models.physics_fade import ArrheniusPowerLawModel
from src.models.pinn import (
    CellPINN,
    build_optimizer_param_groups,
    compute_aging_monotonicity_penalty,
    predict_torch,
)


def _dummy_battery_features(n: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    x[:, CYCLE_IDX] = rng.uniform(5.0, 200.0, size=n)
    x[:, 1] = rng.choice([4.0, 24.0, 43.0], size=n)
    x[:, 2] = rng.uniform(1.0, 4.0, size=n)
    x[:, 3] = rng.uniform(1.6, 2.0, size=n)
    x[:, 4] = rng.uniform(5.0, 15.0, size=n)
    x[:, 5] = rng.uniform(3.3, 3.6, size=n)
    x[:, 6] = rng.uniform(-0.3, -0.05, size=n)
    return x


def test_arrhenius_power_law_strictly_monotonic_and_bounded() -> None:
    x = _dummy_battery_features(256, seed=7)
    mean = torch.from_numpy(x.mean(axis=0))
    std = torch.from_numpy(np.maximum(x.std(axis=0), 1e-3))
    model = ArrheniusPowerLawModel(mean, std)

    preds = predict_torch(model, x)
    assert np.all((preds >= 0.0) & (preds <= 1.15))

    viol = compute_aging_monotonicity_violation(lambda a: predict_torch(model, a), x)
    assert viol == 0.0, f"Physics backbone violated aging monotonicity: {viol}%"


def test_cell_pinn_collocation_penalty_and_dual_lrs() -> None:
    x = _dummy_battery_features(64, seed=11)
    mean = torch.from_numpy(x.mean(axis=0))
    std = torch.from_numpy(np.maximum(x.std(axis=0), 1e-3))
    model = CellPINN(mean, std, hidden_dims=[32, 16], dropout=0.0)

    y_hat, mono_pen = compute_aging_monotonicity_penalty(model, torch.from_numpy(x), include_future_collocation=True)
    assert torch.all((y_hat >= 0.0) & (y_hat <= 1.15))
    assert torch.isfinite(mono_pen)

    groups = build_optimizer_param_groups(model, lr_nn=1e-3, lr_phys=1e-2)
    assert len(groups) == 2
    assert groups[0]["lr"] == 1e-2 and groups[1]["lr"] == 1e-3


def test_leak_free_ood_and_heldout_cell_splits() -> None:
    cfg = load_config()
    rows = []
    for i in range(8):
        t_amb = 24.0 if i < 4 else 4.0
        for cyc in range(1, 61):
            rows.append(
                {
                    "cell_id": f"B00{i:02d}",
                    "cycle": cyc,
                    "cycle_frac": cyc / 60.0,
                    "soh": max(0.65, 1.0 - 0.004 * cyc),
                    "t_amb_c": t_amb,
                    "i_dis_a": 2.0,
                    "c0_ah": 1.85,
                    "t_rise_c": 10.0,
                    "v_mean_v": 3.5,
                }
            )
    df = add_prognostic_features(pd.DataFrame(rows))

    ood = build_future_cycle_ood_split(df, cfg)
    assert ood.train["cycle_frac"].max() <= 0.50 + 1e-6
    assert ood.test["cycle_frac"].min() > 0.60 - 1e-6

    hc = build_heldout_cell_split(df, cfg, seed=42)
    assert set(hc.train["cell_id"]).isdisjoint(hc.test["cell_id"])
    assert set(hc.val["cell_id"]).isdisjoint(hc.test["cell_id"])


def test_eol_cycle_mae() -> None:
    df = pd.DataFrame(
        {
            "cell_id": ["B1"] * 5,
            "cycle": [80, 90, 100, 110, 120],
            "soh": [0.85, 0.82, 0.79, 0.76, 0.73],
        }
    )
    # True EOL at cycle 100, predicted EOL at cycle 110 -> error = 10 cycles
    y_pred = np.array([0.86, 0.83, 0.81, 0.79, 0.75])
    assert compute_eol_cycle_mae(df, y_pred, eol_thresh=0.80) == 10.0
