"""Leak-free prognostic feature engineering and OOD / Cross-Cell splits for CELL-PINN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Strictly causal prognostic features (no target leakage from discharge duration / future voltage):
#   0: cycle (discharge cycle index N — primary physical aging coordinate)
#   1: t_amb_c (ambient temperature °C — Arrhenius thermal aging coordinate)
#   2: i_dis_a (nominal discharge current A — C-rate stress)
#   3: c0_ah (initial reference capacity Ah, cycles 1-3)
#   4: t_rise_init (initial cell self-heating °C, cycles 1-5)
#   5: v_mean_init (initial mean discharge voltage V, cycles 1-5)
#   6: soh_slope_init (early capacity fade rate per 100 cycles over first 15 cycles)
FEATURE_NAMES: list[str] = [
    "cycle",
    "t_amb_c",
    "i_dis_a",
    "c0_ah",
    "t_rise_init",
    "v_mean_init",
    "soh_slope_init",
]
CYCLE_IDX = 0
TEMP_IDX = 1
CURR_IDX = 2
EARLY_WINDOW = 15


def add_prognostic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly early-life (cycles 1-15) cell signatures to every row of each cell."""
    parts: list[pd.DataFrame] = []
    for cid, grp in df.groupby("cell_id", sort=True):
        g = grp.sort_values("cycle").copy()
        early5 = g.iloc[: min(5, len(g))]
        early15 = g.iloc[: min(EARLY_WINDOW, len(g))]

        t_rise_init = float(early5["t_rise_c"].median())
        v_mean_init = float(early5["v_mean_v"].median())
        i_nom = float(early5["i_dis_a"].median())
        t_amb_nom = float(early5["t_amb_c"].median())

        # Linear fade slope over early cycles (negative when degrading, per 100 cycles)
        if len(early15) >= 3:
            c_arr = early15["cycle"].to_numpy(dtype=np.float64)
            s_arr = early15["soh"].to_numpy(dtype=np.float64)
            slope = float(np.polyfit(c_arr, s_arr, 1)[0] * 100.0)
        else:
            slope = -0.15

        g["t_amb_c"] = t_amb_nom
        g["i_dis_a"] = i_nom
        g["t_rise_init"] = t_rise_init
        g["v_mean_init"] = v_mean_init
        g["soh_slope_init"] = float(np.clip(slope, -1.5, 0.5))
        parts.append(g)

    return pd.concat(parts, ignore_index=True)


@dataclass
class LeakFreePreprocessor:
    """Standardizer fitted strictly on the training split."""

    mean_: np.ndarray
    std_: np.ndarray

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> "LeakFreePreprocessor":
        x = train_df[FEATURE_NAMES].to_numpy(dtype=np.float32)
        mean_ = np.nanmean(x, axis=0).astype(np.float32)
        std_ = np.nanstd(x, axis=0).astype(np.float32)
        std_ = np.where(std_ < 1e-6, 1.0, std_).astype(np.float32)
        return cls(mean_=mean_, std_=std_)

    def transform_raw(self, df: pd.DataFrame) -> np.ndarray:
        x = df[FEATURE_NAMES].to_numpy(dtype=np.float32, copy=True)
        for j in range(x.shape[1]):
            na = np.isnan(x[:, j])
            if na.any():
                x[na, j] = self.mean_[j]
        return x

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": FEATURE_NAMES,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }


@dataclass
class BatterySplit:
    name: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    metadata: dict[str, Any]


def build_future_cycle_ood_split(df: pd.DataFrame, cfg: dict[str, Any]) -> BatterySplit:
    """Future-cycle OOD split: train on first 50% of each cell's life, val 50-60%, test >60% (EOL)."""
    tr_f = float(cfg["splits"]["ood_train_frac"])
    va_f = float(cfg["splits"]["ood_val_frac"])

    train = df.loc[df["cycle_frac"] <= tr_f].reset_index(drop=True)
    val = df.loc[(df["cycle_frac"] > tr_f) & (df["cycle_frac"] <= va_f)].reset_index(drop=True)
    test = df.loc[df["cycle_frac"] > va_f].reset_index(drop=True)

    meta = {
        "split_type": "future_cycle_ood",
        "train_frac": f"<= {tr_f:.2f}",
        "val_frac": f"({tr_f:.2f}, {va_f:.2f}]",
        "test_frac": f"> {va_f:.2f}",
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "cells": int(df["cell_id"].nunique()),
    }
    return BatterySplit(name="future_cycle_ood", train=train, val=val, test=test, metadata=meta)


def build_heldout_cell_split(df: pd.DataFrame, cfg: dict[str, Any], seed: int = 42) -> BatterySplit:
    """Cross-cell generalization split stratified by ambient temperature (zero cell overlap)."""
    rng = np.random.default_rng(seed)
    val_f = float(cfg["splits"]["cell_val_frac"])
    test_f = float(cfg["splits"]["cell_test_frac"])

    # Keep cycles > EARLY_WINDOW so early-life features are strictly causal
    post_early = df.loc[df["cycle"] > EARLY_WINDOW].copy()

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    cell_temps = post_early.groupby("cell_id")["t_amb_c"].median().round(0)
    for _, grp in cell_temps.groupby(cell_temps):
        cids = sorted(grp.index.tolist())
        rng.shuffle(cids)
        n = len(cids)
        n_test = max(1, int(round(n * test_f))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_f))) if n >= 4 else 0
        test_ids.extend(cids[:n_test])
        val_ids.extend(cids[n_test : n_test + n_val])
        train_ids.extend(cids[n_test + n_val :])

    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    train = post_early.loc[post_early["cell_id"].isin(train_ids)].reset_index(drop=True)
    val = post_early.loc[post_early["cell_id"].isin(val_ids)].reset_index(drop=True)
    test = post_early.loc[post_early["cell_id"].isin(test_ids)].reset_index(drop=True)

    meta = {
        "split_type": "heldout_cells",
        "train_cells": sorted(train_ids),
        "val_cells": sorted(val_ids),
        "test_cells": sorted(test_ids),
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
    }
    return BatterySplit(name="heldout_cells", train=train, val=val, test=test, metadata=meta)
