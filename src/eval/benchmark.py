"""5-seed leak-free benchmark across Future-Cycle OOD Extrapolation and Held-Out Cell splits."""

from __future__ import annotations

import json
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import resolve_path
from src.data.features import (
    CYCLE_IDX,
    FEATURE_NAMES,
    BatterySplit,
    LeakFreePreprocessor,
    add_prognostic_features,
    build_future_cycle_ood_split,
    build_heldout_cell_split,
)
from src.models.baselines import UnconstrainedMLP, fit_hist_gbr
from src.models.physics_fade import ArrheniusPowerLawModel
from src.models.pinn import CellPINN, predict_torch, train_torch_model

METRIC_KEYS = ["r2", "mae_pct", "rmse_pct", "eol_mae_cycles", "mono_violation_pct"]


def compute_aging_monotonicity_violation(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_eval: np.ndarray,
    delta_cycles: float = 5.0,
    tol: float = 1e-4,
) -> float:
    """Measure % of samples violating d(SOH)/dN <= 0 under a +delta_cycles step."""
    x_plus = x_eval.copy()
    x_plus[:, CYCLE_IDX] = x_plus[:, CYCLE_IDX] + delta_cycles
    y0 = np.asarray(predict_fn(x_eval), dtype=np.float64)
    y1 = np.asarray(predict_fn(x_plus), dtype=np.float64)
    return round(float(100.0 * np.mean((y1 - y0) > tol)), 4)


def compute_eol_cycle_mae(
    df_eval: pd.DataFrame,
    y_pred: np.ndarray,
    eol_thresh: float = 0.80,
) -> float:
    """Mean absolute error (in cycles) predicting the first cycle where a cell crosses SOH <= 0.80."""
    work = df_eval[["cell_id", "cycle", "soh"]].copy()
    work["pred"] = y_pred
    errs: list[float] = []
    for _, grp in work.groupby("cell_id"):
        g = grp.sort_values("cycle")
        true_hit = g.loc[g["soh"] <= eol_thresh, "cycle"]
        if true_hit.empty:
            continue
        t_eol = float(true_hit.iloc[0])
        pred_hit = g.loc[g["pred"] <= eol_thresh, "cycle"]
        p_eol = float(pred_hit.iloc[0]) if not pred_hit.empty else float(g["cycle"].max())
        errs.append(abs(p_eol - t_eol))
    return round(float(np.mean(errs)), 2) if errs else float("nan")


def evaluate_battery_preds(
    df_eval: pd.DataFrame,
    y_pred: np.ndarray,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_eval: np.ndarray,
    eol_thresh: float = 0.80,
) -> dict[str, float]:
    yt = df_eval["soh"].to_numpy(dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return {
        "r2": round(float(r2_score(yt, yp)), 4),
        "mae_pct": round(float(100.0 * mean_absolute_error(yt, yp)), 3),
        "rmse_pct": round(float(100.0 * np.sqrt(np.mean((yt - yp) ** 2))), 3),
        "eol_mae_cycles": compute_eol_cycle_mae(df_eval, yp, eol_thresh=eol_thresh),
        "mono_violation_pct": compute_aging_monotonicity_violation(predict_fn, x_eval),
    }


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in METRIC_KEYS:
        vals = [float(r[k]) for r in runs if np.isfinite(float(r[k]))]
        out[k] = {
            "mean": round(float(np.mean(vals)), 4) if vals else float("nan"),
            "std": round(float(np.std(vals, ddof=0)), 4) if vals else float("nan"),
        }
    return out


def run_split(
    split: BatterySplit,
    full_df: pd.DataFrame,
    cfg: dict[str, Any],
    seeds: list[int],
    save_artifacts: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    eol_thresh = float(cfg["data"]["eol_soh_threshold"])
    hidden_dims = list(cfg["model"]["hidden_dims"])
    dropout = float(cfg["model"]["dropout"])
    res_bound = float(cfg["model"]["residual_bound"])
    epochs = int(cfg["model"]["epochs"])
    batch_size = int(cfg["model"]["batch_size"])
    lr_nn = float(cfg["model"]["lr_nn"])
    lr_phys = float(cfg["model"]["lr_phys"])
    patience = int(cfg["model"]["patience"])
    lam_mono = float(cfg["model"]["lam_mono"])

    prep = LeakFreePreprocessor.fit(split.train)
    x_tr = prep.transform_raw(split.train)
    y_tr = split.train["soh"].to_numpy(dtype=np.float32)
    x_va = prep.transform_raw(split.val)
    y_va = split.val["soh"].to_numpy(dtype=np.float32)
    x_te = prep.transform_raw(split.test)

    feat_mean_t = torch.from_numpy(prep.mean_)
    feat_std_t = torch.from_numpy(prep.std_)

    model_names = ["PhysicsFade", "HistGBR", "UnconstrainedMLP", "CellPINN_lam0", "CellPINN_mono"]
    runs: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}

    best_pinn: CellPINN | None = None
    best_r2 = -1e9
    seed0_fns: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    learned_params: list[dict[str, float]] = []

    for s_idx, seed in enumerate(seeds):
        # 1. Physics Fade Only
        phys = ArrheniusPowerLawModel(feat_mean_t, feat_std_t)
        train_torch_model(
            phys, x_tr, y_tr, x_va, y_va,
            epochs=epochs, batch_size=batch_size, lr_nn=lr_nn, lr_phys=lr_phys,
            patience=patience, lam_mono=0.0, seed=seed,
        )
        phys_fn = lambda x, m=phys: predict_torch(m, x)
        m_phys = evaluate_battery_preds(split.test, phys_fn(x_te), phys_fn, x_te, eol_thresh)
        m_phys["seed"] = seed
        runs["PhysicsFade"].append(m_phys)

        # 2. HistGradientBoosting
        gbr = fit_hist_gbr(x_tr, y_tr, seed=seed)
        gbr_fn = lambda x, m=gbr: m.predict(x).astype(np.float32)
        m_gbr = evaluate_battery_preds(split.test, gbr_fn(x_te), gbr_fn, x_te, eol_thresh)
        m_gbr["seed"] = seed
        runs["HistGBR"].append(m_gbr)

        # 3. Unconstrained MLP
        mlp = UnconstrainedMLP(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout)
        train_torch_model(
            mlp, x_tr, y_tr, x_va, y_va,
            epochs=epochs, batch_size=batch_size, lr_nn=lr_nn, lr_phys=lr_nn,
            patience=patience, lam_mono=0.0, seed=seed,
        )
        mlp_fn = lambda x, m=mlp: predict_torch(m, x)
        m_mlp = evaluate_battery_preds(split.test, mlp_fn(x_te), mlp_fn, x_te, eol_thresh)
        m_mlp["seed"] = seed
        runs["UnconstrainedMLP"].append(m_mlp)

        # 4. Hybrid CellPINN (lam_mono = 0)
        pinn0 = CellPINN(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout, residual_bound=res_bound)
        train_torch_model(
            pinn0, x_tr, y_tr, x_va, y_va,
            epochs=epochs, batch_size=batch_size, lr_nn=lr_nn, lr_phys=lr_phys,
            patience=patience, lam_mono=0.0, seed=seed,
        )
        pinn0_fn = lambda x, m=pinn0: predict_torch(m, x)
        m_pinn0 = evaluate_battery_preds(split.test, pinn0_fn(x_te), pinn0_fn, x_te, eol_thresh)
        m_pinn0["seed"] = seed
        runs["CellPINN_lam0"].append(m_pinn0)

        # 5. Full CellPINN (lam_mono > 0 + future collocation)
        pinn = CellPINN(feat_mean_t, feat_std_t, hidden_dims=hidden_dims, dropout=dropout, residual_bound=res_bound)
        train_torch_model(
            pinn, x_tr, y_tr, x_va, y_va,
            epochs=epochs, batch_size=batch_size, lr_nn=lr_nn, lr_phys=lr_phys,
            patience=patience, lam_mono=lam_mono, seed=seed,
        )
        pinn_fn = lambda x, m=pinn: predict_torch(m, x)
        m_pinn = evaluate_battery_preds(split.test, pinn_fn(x_te), pinn_fn, x_te, eol_thresh)
        m_pinn["seed"] = seed
        m_pinn["physics_params"] = pinn.backbone.physical_params_dict()
        learned_params.append(m_pinn["physics_params"])
        runs["CellPINN_mono"].append(m_pinn)

        if m_pinn["r2"] > best_r2:
            best_r2 = m_pinn["r2"]
            best_pinn = pinn

        if s_idx == 0 and save_artifacts:
            seed0_fns = {
                "PhysicsFade": phys_fn,
                "HistGBR": gbr_fn,
                "UnconstrainedMLP": mlp_fn,
                "CellPINN_mono": pinn_fn,
            }

        print(
            f"  [{split.name} | seed={seed}] "
            f"Phys R2={m_phys['r2']:.3f} (MAE={m_phys['mae_pct']:.2f}%) | "
            f"GBR R2={m_gbr['r2']:.3f} (MAE={m_gbr['mae_pct']:.2f}%, mono={m_gbr['mono_violation_pct']:.1f}%) | "
            f"MLP R2={m_mlp['r2']:.3f} (MAE={m_mlp['mae_pct']:.2f}%, mono={m_mlp['mono_violation_pct']:.1f}%) | "
            f"PINN0 R2={m_pinn0['r2']:.3f} (mono={m_pinn0['mono_violation_pct']:.1f}%) | "
            f"PINN+ R2={m_pinn['r2']:.3f} (MAE={m_pinn['mae_pct']:.2f}%, mono={m_pinn['mono_violation_pct']:.2f}%)"
        )

    trajectories: dict[str, Any] | None = None
    if save_artifacts and best_pinn is not None:
        models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_pinn.state_dict(),
                "feat_mean": prep.mean_,
                "feat_std": prep.std_,
                "hidden_dims": hidden_dims,
                "dropout": dropout,
                "residual_bound": res_bound,
                "feature_names": FEATURE_NAMES,
            },
            models_dir / "cell_pinn_ood_best.pt",
        )
        with open(models_dir / "ood_preprocessor.json", "w", encoding="utf-8") as f:
            json.dump(prep.to_dict(), f, indent=2)

        # Save full-life trajectories for canonical NASA cells (B0005, B0006, B0007, B0018)
        trajectories = {
            "train_frac": float(cfg["splits"]["ood_train_frac"]),
            "val_frac": float(cfg["splits"]["ood_val_frac"]),
            "eol_threshold": eol_thresh,
            "cells": {},
        }
        for cid in ["B0005", "B0006", "B0007", "B0018"]:
            sub = full_df.loc[full_df["cell_id"] == cid].sort_values("cycle").reset_index(drop=True)
            if sub.empty:
                continue
            x_c = prep.transform_raw(sub)
            trajectories["cells"][cid] = {
                "t_amb_c": float(sub["t_amb_c"].iloc[0]),
                "i_dis_a": round(float(sub["i_dis_a"].iloc[0]), 2),
                "cycles": sub["cycle"].astype(int).tolist(),
                "actual_soh": [round(float(v), 4) for v in sub["soh"].to_numpy()],
                "train_end_cycle": int(sub.loc[sub["cycle_frac"] <= cfg["splits"]["ood_train_frac"], "cycle"].max()),
                "val_end_cycle": int(sub.loc[sub["cycle_frac"] <= cfg["splits"]["ood_val_frac"], "cycle"].max()),
                "preds": {
                    mname: [round(float(v), 4) for v in fn(x_c)]
                    for mname, fn in seed0_fns.items()
                },
            }

    return (
        {
            "split_metadata": split.metadata,
            "summary_mean_std": {m: _aggregate(runs[m]) for m in model_names},
            "per_seed_runs": runs,
            "learned_physics_params": learned_params,
        },
        trajectories,
    )


def run_full_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(processed_dir / "nasa_battery_cycles.parquet")
    df = add_prognostic_features(raw_df)
    seeds = [int(s) for s in cfg["project"]["seeds"]]

    print(f"[benchmark] Loaded {len(df):,} real discharge cycles across {df['cell_id'].nunique()} NASA cells")

    ood_split = build_future_cycle_ood_split(df, cfg)
    print(f"[benchmark] Future-Cycle OOD split: {ood_split.metadata['rows']}")
    ood_res, trajectories = run_split(ood_split, df, cfg, seeds=seeds, save_artifacts=True)

    cell_split = build_heldout_cell_split(df, cfg, seed=int(cfg["project"]["seed"]))
    print(f"[benchmark] Held-Out Cell split: {cell_split.metadata['rows']} (test cells: {cell_split.metadata['test_cells']})")
    cell_res, _ = run_split(cell_split, df, cfg, seeds=seeds, save_artifacts=False)

    report = {
        "seeds": seeds,
        "lam_mono": float(cfg["model"]["lam_mono"]),
        "future_cycle_ood": ood_res,
        "heldout_cells": cell_res,
    }
    with open(reports_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if trajectories is not None:
        with open(reports_dir / "ood_trajectories.json", "w", encoding="utf-8") as f:
            json.dump(trajectories, f, indent=2)

    return report
