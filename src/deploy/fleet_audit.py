"""BMS Fleet Health & Maintenance Alert Audit CLI powered by exported ONNX Runtime CellPINN."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd

from src.config import resolve_path
from src.data.features import (
    CYCLE_IDX,
    FEATURE_NAMES,
    add_prognostic_features,
    build_heldout_cell_split,
)

# Physical constants matching src/models/physics_fade.py
_R_GAS_KJ = 8.314462618e-3
_T_REF_K = 297.15  # 24 C


def _load_seed_uncertainty_stats(reports_dir: Path) -> tuple[float, list[dict[str, float]]]:
    """Load 5-seed OOD dispersion and learned physics parameters from benchmark_results.json."""
    bench_path = reports_dir / "benchmark_results.json"
    if not bench_path.exists():
        # Conservative fallback if benchmark report has not been generated yet
        return 0.018, []

    with open(bench_path, "r", encoding="utf-8") as f:
        bench = json.load(f)

    ood = bench.get("future_cycle_ood", {})
    summary = ood.get("summary_mean_std", {}).get("CellPINN_mono", {})
    rmse_std = float(summary.get("rmse_pct", {}).get("std", 0.65)) / 100.0
    mae_mean = float(summary.get("mae_pct", {}).get("mean", 3.56)) / 100.0
    # Calibrated 1-sigma SOH residual combining cross-seed variance and OOD calibration floor
    sigma_empirical = float(math.sqrt(rmse_std**2 + (0.5 * mae_mean) ** 2))
    learned_params: list[dict[str, float]] = list(ood.get("learned_physics_params", []))
    return sigma_empirical, learned_params


def _physics_ensemble_std(
    cycles: np.ndarray,
    t_amb_c: float,
    i_dis_a: float,
    learned_params: list[dict[str, float]],
) -> np.ndarray:
    """Compute per-cycle epistemic SOH std across the 5-seed learned Arrhenius backbones."""
    if len(learned_params) < 2:
        return np.zeros_like(cycles, dtype=np.float64)

    t_k = max(250.0, t_amb_c + 273.15)
    c_scaled = np.maximum(cycles.astype(np.float64), 1.0) / 100.0
    curves: list[np.ndarray] = []
    for p in learned_params:
        soh0 = float(p.get("soh0", 0.98))
        k_sei = float(p.get("k_sei", 0.105))
        k_lam = float(p.get("k_lam", 0.066))
        z = float(p.get("power_law_z", 1.06))
        ea = float(p.get("ea_kj_per_mol", 9.974))
        alpha_i = float(p.get("alpha_current", 0.263))

        arrhenius = math.exp(np.clip((ea / _R_GAS_KJ) * (1.0 / _T_REF_K - 1.0 / t_k), -4.0, 4.0))
        c_rate = 1.0 + alpha_i * max(i_dis_a, 0.0)
        fade = arrhenius * c_rate * (k_sei * np.sqrt(c_scaled) + k_lam * np.power(c_scaled, z))
        curves.append(np.clip(soh0 - fade, 0.0, 1.15))

    return np.std(np.stack(curves, axis=0), axis=0, ddof=0)


def _first_eol_crossing(cycles: np.ndarray, soh_curve: np.ndarray, threshold: float) -> int | None:
    """Return the first cycle where soh_curve <= threshold, or None if not crossed in horizon."""
    hits = np.where(soh_curve <= threshold)[0]
    if len(hits) == 0:
        return None
    return int(cycles[int(hits[0])])


def _classify_alert(
    pred_soh_now: float,
    pred_rul: int | None,
    rul_ci_low: int | None,
    eol_threshold: float,
    alert_window: int,
) -> str:
    if pred_soh_now <= eol_threshold:
        return "ALREADY_EOL"
    if pred_rul is not None and pred_rul <= alert_window:
        return "CRITICAL"
    if (pred_rul is not None and pred_rul <= 2 * alert_window) or (
        rul_ci_low is not None and rul_ci_low <= alert_window
    ):
        return "WARNING"
    return "HEALTHY"


def predict_cell_eol_onnx(
    session: ort.InferenceSession,
    base_features: np.ndarray,
    current_cycle: int,
    eol_threshold: float = 0.80,
    max_horizon: int = 300,
    alert_window: int = 30,
    sigma_empirical: float = 0.018,
    learned_params: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run vectorized ONNX Runtime forward sweep for one cell from current_cycle..max_horizon."""
    horizon_end = max(current_cycle + 1, int(max_horizon))
    cycles = np.arange(current_cycle, horizon_end + 1, dtype=np.int32)

    x_sweep = np.repeat(base_features.reshape(1, -1).astype(np.float32), len(cycles), axis=0)
    x_sweep[:, CYCLE_IDX] = cycles.astype(np.float32)

    in_name = session.get_inputs()[0].name
    soh_pred = session.run(None, {in_name: x_sweep})[0].astype(np.float64).reshape(-1)

    sigma_phys = _physics_ensemble_std(
        cycles=cycles,
        t_amb_c=float(base_features[1]),
        i_dis_a=float(base_features[2]),
        learned_params=learned_params or [],
    )
    sigma_total = np.sqrt(sigma_phys**2 + sigma_empirical**2)
    half_band = 1.96 * sigma_total
    soh_low = np.clip(soh_pred - half_band, 0.0, 1.15)
    soh_high = np.clip(soh_pred + half_band, 0.0, 1.15)

    pred_soh_now = float(soh_pred[0])
    pred_eol = _first_eol_crossing(cycles, soh_pred, eol_threshold)
    eol_low = _first_eol_crossing(cycles, soh_low, eol_threshold)
    eol_high = _first_eol_crossing(cycles, soh_high, eol_threshold)

    pred_rul = (pred_eol - current_cycle) if pred_eol is not None else None
    rul_low = (eol_low - current_cycle) if eol_low is not None else None
    rul_high = (eol_high - current_cycle) if eol_high is not None else None

    alert = _classify_alert(pred_soh_now, pred_rul, rul_low, eol_threshold, alert_window)
    return {
        "current_cycle": int(current_cycle),
        "pred_soh_now": round(pred_soh_now, 4),
        "soh_ci95_halfwidth": round(float(half_band[0]), 4),
        "pred_eol_cycle": pred_eol,
        "eol_ci_low_cycle": eol_low,
        "eol_ci_high_cycle": eol_high,
        "pred_rul_cycles": pred_rul,
        "rul_ci_low_cycles": rul_low,
        "rul_ci_high_cycles": rul_high,
        "alert_status": alert,
    }


def _render_markdown_report(
    audit_df: pd.DataFrame,
    meta: dict[str, Any],
) -> str:
    counts = audit_df["alert_status"].value_counts().to_dict()
    flagged = audit_df.loc[audit_df["alert_status"].isin(["ALREADY_EOL", "CRITICAL", "WARNING"])]

    lines: list[str] = [
        "# CELL-PINN BMS Fleet Health & Maintenance Alert Report",
        "",
        f"- **Generated (UTC):** `{meta['generated_at_utc']}`",
        f"- **ONNX Model Artifact:** `{meta['model_artifact']}` (`{meta['ort_version']}`)",
        f"- **Audit Scope:** `{meta['scope']}` ({meta['cells_audited']} cells, inspection at `{meta['at_frac']:.0%}` cell life)",
        f"- **EOL Threshold:** `{meta['eol_threshold'] * 100:.1f}% SOH` | **Alert Window:** `<= {meta['alert_window']} cycles` | **Horizon:** `{meta['max_horizon']} cycles`",
        f"- **Total ONNX Inference Time:** `{meta['total_inference_ms']:.2f} ms` ({meta['total_inference_ms'] / max(meta['cells_audited'], 1):.2f} ms/cell)",
        f"- **Uncertainty Band:** 95% interval (`±1.96σ`) combining 5-seed Arrhenius physics-parameter ensemble spread and 5-seed OOD empirical dispersion (`σ_emp = {meta['sigma_empirical'] * 100:.2f}% SOH`).",
        "",
        "## Fleet Alert Summary",
        "",
        "| Alert Level | Cell Count | Action Policy |",
        "| :--- | ---: | :--- |",
        f"| `ALREADY_EOL` | {counts.get('ALREADY_EOL', 0)} | Immediate pack derating / module replacement |",
        f"| `CRITICAL` (RUL <= {meta['alert_window']} cyc) | {counts.get('CRITICAL', 0)} | Schedule preventive maintenance within current service window |",
        f"| `WARNING` (RUL <= {2 * meta['alert_window']} cyc or CI crosses window) | {counts.get('WARNING', 0)} | Increase BMS telemetry cadence & prepare spare module |",
        f"| `HEALTHY` | {counts.get('HEALTHY', 0)} | Nominal operation |",
        "",
        "## Cell-by-Cell Prognostic Table",
        "",
        "| Cell | Role | T (°C) | I (A) | Insp. Cyc | Pred SOH | True SOH | Pred EOL | Pred RUL [95% CI] | True EOL | Alert |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |",
    ]

    for _, r in audit_df.iterrows():
        pred_eol_s = str(int(r["pred_eol_cycle"])) if pd.notna(r["pred_eol_cycle"]) else f">{meta['max_horizon']}"
        true_eol_s = str(int(r["actual_eol_cycle"])) if pd.notna(r["actual_eol_cycle"]) else "N/A"
        if pd.notna(r["pred_rul_cycles"]):
            rul_lo = str(int(r["rul_ci_low_cycles"])) if pd.notna(r["rul_ci_low_cycles"]) else "0"
            rul_hi = str(int(r["rul_ci_high_cycles"])) if pd.notna(r["rul_ci_high_cycles"]) else f">{meta['max_horizon']}"
            rul_s = f"{int(r['pred_rul_cycles'])} [{rul_lo}, {rul_hi}]"
        else:
            rul_lo = str(int(r["rul_ci_low_cycles"])) if pd.notna(r["rul_ci_low_cycles"]) else f">{meta['max_horizon']}"
            rul_s = f">{meta['max_horizon'] - int(r['current_cycle'])} [{rul_lo}, >{meta['max_horizon']}]"

        lines.append(
            f"| `{r['cell_id']}` | `{r['split_role']}` | {r['t_amb_c']:.0f} | {r['i_dis_a']:.2f} | "
            f"{int(r['current_cycle'])} | {r['pred_soh_now'] * 100:.1f}% | {r['actual_soh_now'] * 100:.1f}% | "
            f"{pred_eol_s} | {rul_s} | {true_eol_s} | **{r['alert_status']}** |"
        )

    lines.extend(["", "## Flagged Maintenance Priority Queue", ""])
    if flagged.empty:
        lines.append("No cells flagged within the configured alert window.")
    else:
        for _, r in flagged.iterrows():
            rul_txt = (
                f"RUL = {int(r['pred_rul_cycles'])} cycles"
                if pd.notna(r["pred_rul_cycles"])
                else f"RUL > {meta['max_horizon'] - int(r['current_cycle'])} cycles"
            )
            lines.append(
                f"- **`{r['cell_id']}` (`{r['alert_status']}`)** — {r['t_amb_c']:.0f}°C / {r['i_dis_a']:.2f}A, "
                f"Cycle {int(r['current_cycle'])}, Pred SOH `{r['pred_soh_now'] * 100:.1f}%` "
                f"(±`{r['soh_ci95_halfwidth'] * 100:.1f}%`), {rul_txt}."
            )
    lines.append("")
    return "\n".join(lines)


def run_fleet_health_audit(
    cfg: dict[str, Any],
    model_variant: str = "fp32",
    scope: str = "fleet",
    alert_window: int = 30,
    eol_threshold: float | None = None,
    at_frac: float = 0.50,
    max_horizon: int = 300,
    model_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run ONNX Runtime BMS fleet health audit and emit CSV + Markdown reports."""
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = output_dir or resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = model_path or (models_dir / f"cell_pinn_{model_variant}.onnx")
    if not onnx_path.exists():
        raise FileNotFoundError(
            f"Exported ONNX model not found at {onnx_path}. Run `python3 main.py export` first."
        )

    eol_thresh = float(eol_threshold if eol_threshold is not None else cfg["data"]["eol_soh_threshold"])
    df = add_prognostic_features(pd.read_parquet(processed_dir / "nasa_battery_cycles.parquet"))

    hc_split = build_heldout_cell_split(df, cfg, seed=int(cfg["project"]["seed"]))
    test_cells = set(hc_split.metadata["test_cells"])
    val_cells = set(hc_split.metadata["val_cells"])

    if scope == "heldout":
        target_cells = sorted(test_cells)
    else:
        target_cells = sorted(df["cell_id"].unique().tolist())

    sigma_empirical, learned_params = _load_seed_uncertainty_stats(
        resolve_path(cfg, cfg["paths"]["reports_dir"])
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for cid in target_cells:
        sub = df.loc[df["cell_id"] == cid].sort_values("cycle").reset_index(drop=True)
        if sub.empty:
            continue

        # Select inspection point at requested fraction of observed cell life
        idx = int(np.argmin(np.abs(sub["cycle_frac"].to_numpy(dtype=np.float64) - float(at_frac))))
        insp = sub.iloc[idx]
        current_cycle = int(insp["cycle"])
        actual_soh_now = float(insp["soh"])

        # Ground-truth EOL cycle (if observed in NASA trajectory)
        true_hits = sub.loc[sub["soh"] <= eol_thresh, "cycle"]
        actual_eol = int(true_hits.iloc[0]) if not true_hits.empty else None

        base_feat = np.array([float(insp[col]) for col in FEATURE_NAMES], dtype=np.float32)
        pred = predict_cell_eol_onnx(
            session=session,
            base_features=base_feat,
            current_cycle=current_cycle,
            eol_threshold=eol_thresh,
            max_horizon=max_horizon,
            alert_window=alert_window,
            sigma_empirical=sigma_empirical,
            learned_params=learned_params,
        )

        role = "heldout_test" if cid in test_cells else ("heldout_val" if cid in val_cells else "train")
        eol_err = (
            abs(int(pred["pred_eol_cycle"]) - actual_eol)
            if (pred["pred_eol_cycle"] is not None and actual_eol is not None)
            else None
        )

        rows.append(
            {
                "cell_id": cid,
                "split_role": role,
                "t_amb_c": round(float(insp["t_amb_c"]), 1),
                "i_dis_a": round(float(insp["i_dis_a"]), 2),
                "c0_ah": round(float(insp["c0_ah"]), 3),
                "current_cycle": current_cycle,
                "actual_soh_now": round(actual_soh_now, 4),
                "pred_soh_now": pred["pred_soh_now"],
                "soh_ci95_halfwidth": pred["soh_ci95_halfwidth"],
                "pred_eol_cycle": pred["pred_eol_cycle"],
                "eol_ci_low_cycle": pred["eol_ci_low_cycle"],
                "eol_ci_high_cycle": pred["eol_ci_high_cycle"],
                "pred_rul_cycles": pred["pred_rul_cycles"],
                "rul_ci_low_cycles": pred["rul_ci_low_cycles"],
                "rul_ci_high_cycles": pred["rul_ci_high_cycles"],
                "actual_eol_cycle": actual_eol,
                "eol_abs_error_cycles": eol_err,
                "alert_status": pred["alert_status"],
            }
        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    severity_order = {"ALREADY_EOL": 0, "CRITICAL": 1, "WARNING": 2, "HEALTHY": 3}
    audit_df = pd.DataFrame(rows)
    if not audit_df.empty:
        audit_df["_sev"] = audit_df["alert_status"].map(severity_order)
        audit_df["_rul_sort"] = audit_df["pred_rul_cycles"].fillna(1e9)
        audit_df = audit_df.sort_values(["_sev", "_rul_sort", "cell_id"]).drop(columns=["_sev", "_rul_sort"]).reset_index(drop=True)

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_artifact": onnx_path.name,
        "ort_version": ort.__version__,
        "scope": scope,
        "at_frac": float(at_frac),
        "eol_threshold": eol_thresh,
        "alert_window": int(alert_window),
        "max_horizon": int(max_horizon),
        "cells_audited": int(len(audit_df)),
        "total_inference_ms": round(total_ms, 3),
        "sigma_empirical": round(sigma_empirical, 5),
        "alert_counts": audit_df["alert_status"].value_counts().to_dict() if not audit_df.empty else {},
    }

    csv_path = reports_dir / "fleet_health_audit.csv"
    md_path = reports_dir / "fleet_health_audit.md"
    audit_df.to_csv(csv_path, index=False)
    md_path.write_text(_render_markdown_report(audit_df, meta), encoding="utf-8")

    return {
        "metadata": meta,
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "records": rows,
    }
