"""Real NASA Ames PCoE Li-ion Battery Aging Dataset ingestion & cycle feature extraction."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import scipy.io

from src.config import resolve_path


def _extract_scalar(arr: Any) -> float:
    a = np.asarray(arr).squeeze()
    if a.size == 0:
        return float("nan")
    val = float(a.flat[0])
    return val if np.isfinite(val) else float("nan")


def parse_nasa_mat_file(mat_path: Path, cell_id: str, min_capacity_ah: float = 0.3) -> pd.DataFrame:
    """Parse one NASA PCoE .mat file into causal discharge-cycle records with EIS & thermal features."""
    mat = scipy.io.loadmat(str(mat_path))
    if cell_id not in mat:
        # Fallback to first non-dunder key
        keys = [k for k in mat if not k.startswith("__")]
        cell_key = keys[0]
    else:
        cell_key = cell_id

    cycles = mat[cell_key][0, 0]["cycle"][0]
    rows: list[dict[str, Any]] = []

    last_re = float("nan")
    last_rct = float("nan")
    dis_idx = 0
    cum_ah = 0.0

    for c in cycles:
        ctype = str(c["type"][0]).strip().lower()
        data = c["data"][0, 0]

        if ctype == "impedance":
            if "Re" in data.dtype.names:
                val_re = _extract_scalar(data["Re"])
                if np.isfinite(val_re) and 0.0 < val_re < 5.0:
                    last_re = val_re
            if "Rct" in data.dtype.names:
                val_rct = _extract_scalar(data["Rct"])
                if np.isfinite(val_rct) and 0.0 < val_rct < 5.0:
                    last_rct = val_rct
            continue

        if ctype != "discharge":
            continue

        cap = _extract_scalar(data["Capacity"]) if "Capacity" in data.dtype.names else float("nan")
        if not np.isfinite(cap) or cap < min_capacity_ah or cap > 3.0:
            continue

        dis_idx += 1
        t_amb = _extract_scalar(c["ambient_temperature"])
        v_meas = np.asarray(data["Voltage_measured"]).squeeze().astype(np.float64)
        i_meas = np.asarray(data["Current_measured"]).squeeze().astype(np.float64)
        t_meas = np.asarray(data["Temperature_measured"]).squeeze().astype(np.float64)
        time_s = np.asarray(data["Time"]).squeeze().astype(np.float64)

        if v_meas.size < 5 or time_s.size < 5:
            continue

        # Active discharge segment (|I| > 0.1 A)
        active = np.abs(i_meas) > 0.1
        i_dis = float(np.mean(np.abs(i_meas[active]))) if np.any(active) else float(np.mean(np.abs(i_meas)))
        t_mean = float(np.nanmean(t_meas))
        t_max = float(np.nanmax(t_meas))
        t_rise = float(t_max - t_meas[0])
        v_mean = float(np.nanmean(v_meas))
        v_min = float(np.nanmin(v_meas))
        dur_s = float(time_s[-1] - time_s[0])

        # Time until voltage drops below 3.5V (classic voltage-knee health indicator)
        below_35 = np.where(v_meas < 3.5)[0]
        t_v35 = float(time_s[below_35[0]] - time_s[0]) if len(below_35) > 0 else dur_s

        rows.append(
            {
                "cell_id": cell_id,
                "cycle": dis_idx,
                "capacity_ah": cap,
                "cum_ah_prev": cum_ah,
                "t_amb_c": t_amb,
                "t_mean_c": t_mean,
                "t_max_c": t_max,
                "t_rise_c": t_rise,
                "i_dis_a": i_dis,
                "v_mean_v": v_mean,
                "v_min_v": v_min,
                "dur_s": dur_s,
                "t_v35_s": t_v35,
                "re_ohm": last_re,
                "rct_ohm": last_rct,
            }
        )
        cum_ah += cap

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Initial reference capacity C0 = max healthy capacity in first 10 discharge cycles
    # (robust to NASA PCoE aborted/cold-soak cycle-1 glitches like B0033/B0038-40)
    c0 = float(df["capacity_ah"].iloc[: min(10, len(df))].max())
    if c0 < 1.2:
        return pd.DataFrame()
    # Filter aborted partial-discharge glitches (< 40% of C0)
    df = df.loc[df["capacity_ah"] >= 0.40 * c0].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()
    df["cycle"] = np.arange(1, len(df) + 1, dtype=np.int32)
    df["c0_ah"] = c0
    df["soh"] = (df["capacity_ah"] / c0).astype(np.float32)
    df["cycle_frac"] = (df["cycle"] / float(df["cycle"].max())).astype(np.float32)
    df["max_cycle"] = int(df["cycle"].max())
    return df


def ingest_nasa_batteries(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Download all 29 NASA PCoE .mat files, parse into hourly-clean cycle parquet, and audit."""
    raw_dir = resolve_path(cfg, cfg["paths"]["raw_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cells = list(cfg["data"]["cells"])
    base_url = cfg["data"]["base_url"]
    min_cap = float(cfg["data"]["min_capacity_ah"])
    min_cycles = int(cfg["data"]["min_discharge_cycles"])
    eol_thresh = float(cfg["data"]["eol_soh_threshold"])

    session = requests.Session()
    session.headers.update({"User-Agent": "CELL-PINN/1.0"})

    frames: list[pd.DataFrame] = []
    cell_summaries: list[dict[str, Any]] = []
    total_mb = 0.0

    for cid in cells:
        mat_path = raw_dir / f"{cid}.mat"
        if not mat_path.exists() or force:
            url = base_url.format(cell_id=cid)
            for attempt in range(3):
                try:
                    resp = session.get(url, timeout=45)
                    resp.raise_for_status()
                    mat_path.write_bytes(resp.content)
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 2:
                        raise
                    time.sleep(1.5 * (attempt + 1))

        total_mb += mat_path.stat().st_size / 1e6
        df_c = parse_nasa_mat_file(mat_path, cid, min_capacity_ah=min_cap)
        if df_c.empty:
            continue

        eligible = bool(len(df_c) >= min_cycles)
        eol_rows = df_c.loc[df_c["soh"] <= eol_thresh, "cycle"]
        eol_cycle = int(eol_rows.iloc[0]) if not eol_rows.empty else None

        cell_summaries.append(
            {
                "cell_id": cid,
                "n_discharge_cycles": int(len(df_c)),
                "t_amb_c": round(float(df_c["t_amb_c"].median()), 1),
                "i_dis_a": round(float(df_c["i_dis_a"].median()), 2),
                "c0_ah": round(float(df_c["c0_ah"].iloc[0]), 3),
                "soh_min": round(float(df_c["soh"].min()), 3),
                "eol_80_cycle": eol_cycle,
                "eligible": eligible,
            }
        )
        if eligible:
            frames.append(df_c)

    session.close()
    full_df = pd.concat(frames, ignore_index=True)
    out_parquet = processed_dir / "nasa_battery_cycles.parquet"
    full_df.to_parquet(out_parquet, index=False)

    inv_df = pd.DataFrame(cell_summaries)
    inv_df.to_csv(reports_dir / "cell_inventory.csv", index=False)

    audit = {
        "source_name": cfg["data"]["source_name"],
        "total_mat_files_downloaded": len(cells),
        "total_raw_mb": round(total_mb, 2),
        "eligible_cells": int(full_df["cell_id"].nunique()),
        "total_discharge_cycles": int(len(full_df)),
        "ambient_temp_distribution_c": {
            str(k): int(v)
            for k, v in full_df.groupby("cell_id")["t_amb_c"].median().round(0).value_counts().sort_index().items()
        },
        "cells_reaching_eol_80": int(inv_df.loc[inv_df["eligible"], "eol_80_cycle"].notna().sum()),
        "missing_pct": {
            c: round(100.0 * float(full_df[c].isna().mean()), 2)
            for c in ["re_ohm", "rct_ohm", "t_mean_c", "i_dis_a", "v_mean_v"]
        },
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(reports_dir / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return audit
