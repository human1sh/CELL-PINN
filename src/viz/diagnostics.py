"""Publication-grade numbered diagnostic figures for CELL-PINN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import resolve_path
from src.data.features import LeakFreePreprocessor, add_prognostic_features, build_future_cycle_ood_split
from src.deploy.onnx_bench import load_saved_pinn

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

MODEL_LABELS = {
    "PhysicsFade": "Physics Only",
    "HistGBR": "HistGBR",
    "UnconstrainedMLP": "MLP (Unconst.)",
    "CellPINN_lam0": "Hybrid (lam=0)",
    "CellPINN_mono": "CELL-PINN",
}

MODEL_COLORS = {
    "PhysicsFade": "#7570b3",
    "HistGBR": "#d95f02",
    "UnconstrainedMLP": "#e7298a",
    "CellPINN_lam0": "#f39c12",
    "CellPINN_mono": "#1b9e77",
}


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_01_nasa_fleet(cfg: dict[str, Any], figures_dir: Path) -> Path:
    df = pd.read_parquet(resolve_path(cfg, cfg["paths"]["processed_dir"]) / "nasa_battery_cycles.parquet")
    eol = float(cfg["data"]["eol_soh_threshold"])

    temp_colors = {4: "#2980b9", 24: "#16a085", 43: "#c0392b"}
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    labeled: set[int] = set()

    for cid, grp in df.groupby("cell_id"):
        g = grp.sort_values("cycle")
        t_bucket = int(round(float(g["t_amb_c"].median())))
        # Map to nearest nominal bucket (4, 24, 43)
        nearest = min(temp_colors.keys(), key=lambda k: abs(k - t_bucket))
        lbl = f"Ambient {nearest}°C" if nearest not in labeled else None
        labeled.add(nearest)
        ax.plot(g["cycle"], g["soh"] * 100.0, color=temp_colors[nearest], alpha=0.72, linewidth=1.6, label=lbl)

    ax.axhline(eol * 100.0, color="#222222", linestyle="--", linewidth=1.5, label="End-of-Life Threshold (80% SOH)")
    ax.set_title(f"NASA Ames PCoE Real Li-ion Fleet ({df['cell_id'].nunique()} Cells, {len(df):,} Discharge Cycles)")
    ax.set_xlabel("Discharge Cycle Number (N)")
    ax.set_ylabel("State of Health — SOH (%)")
    ax.set_ylim(40, 108)
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    out = figures_dir / "01_nasa_fleet_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_02_ood_eol_extrapolation(reports_dir: Path, figures_dir: Path) -> Path:
    """vis_1-style OOD End-of-Life extrapolation across canonical NASA cells (B0005, B0006, B0007, B0018)."""
    traj = _load_json(reports_dir / "ood_trajectories.json")
    eol = float(traj["eol_threshold"]) * 100.0
    cids = [c for c in ["B0005", "B0006", "B0007", "B0018"] if c in traj["cells"]]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), sharey=True)
    axes_flat = axes.ravel()

    styles = [
        ("HistGBR", "HistGradientBoosting", "#d95f02", "--", 1.9),
        ("UnconstrainedMLP", "MLP (Unconstrained)", "#e7298a", "--", 1.9),
        ("PhysicsFade", "Physics Fade Only", "#7570b3", "-", 1.7),
        ("CellPINN_mono", "CELL-PINN (Monotonic)", "#1b9e77", "-", 2.6),
    ]

    for idx, cid in enumerate(cids):
        ax = axes_flat[idx]
        c = traj["cells"][cid]
        cyc = np.asarray(c["cycles"])
        act = np.asarray(c["actual_soh"]) * 100.0
        tr_end = c["train_end_cycle"]
        va_end = c["val_end_cycle"]

        ax.plot(cyc, act, "-o", color="#111111", linewidth=2.2, markersize=2.5, label="Actual NASA Data")
        for key, label, color, ls, lw in styles:
            ax.plot(cyc, np.asarray(c["preds"][key]) * 100.0, linestyle=ls, color=color, linewidth=lw, label=label)

        ax.axvspan(tr_end, va_end, color="#95a5a6", alpha=0.22, label="Val Window (50–60%)")
        ax.axvline(tr_end, linestyle=":", color="#555555", linewidth=1.1)
        ax.axvline(va_end, linestyle=":", color="#555555", linewidth=1.1)
        ax.axhline(eol, linestyle=":", color="#c0392b", linewidth=1.2, label="80% SOH EOL")

        ax.set_title(f"Cell {cid}  ({c['t_amb_c']:.0f}°C, {c['i_dis_a']:.1f}A) — Train ≤ {tr_end} | Test > {va_end}")
        ax.set_xlabel("Discharge Cycle (N)")
        if idx % 2 == 0:
            ax.set_ylabel("State of Health — SOH (%)")
        ax.set_ylim(58, 105)
        if idx == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8, loc="lower left")

    fig.suptitle("Late-Life & End-of-Life OOD Extrapolation on Real NASA Li-ion Cells (First 50% -> EOL)", fontsize=12.5, y=1.01)
    fig.tight_layout()
    out = figures_dir / "02_ood_eol_extrapolation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_03_benchmark(reports_dir: Path, figures_dir: Path) -> Path:
    bench = _load_json(reports_dir / "benchmark_results.json")
    models = ["PhysicsFade", "HistGBR", "UnconstrainedMLP", "CellPINN_lam0", "CellPINN_mono"]
    labels = [MODEL_LABELS[m] for m in models]
    colors = [MODEL_COLORS[m] for m in models]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    splits = [
        ("future_cycle_ood", "Future-Cycle OOD (>60% Life / EOL)"),
        ("heldout_cells", "Held-Out Unseen Cells"),
    ]
    metrics = [
        ("mae_pct", "SOH MAE (% points, lower is better)"),
        ("eol_mae_cycles", "80% EOL Cycle Error (cycles, lower is better)"),
        ("mono_violation_pct", "Aging Monotonicity Violation (%)"),
    ]

    for r, (s_key, s_title) in enumerate(splits):
        summ = bench[s_key]["summary_mean_std"]
        for c, (m_key, m_title) in enumerate(metrics):
            ax = axes[r, c]
            means = [summ[m][m_key]["mean"] for m in models]
            stds = [summ[m][m_key]["std"] for m in models]
            x = np.arange(len(models))
            bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.92)
            for b, mu in zip(bars, means):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + max(means) * 0.03 + 0.05,
                    f"{mu:.2f}" if m_key != "eol_mae_cycles" else f"{mu:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
            ax.set_title(f"{s_title}\n{m_title}", fontsize=9.5)
            ax.set_ylim(0, max(max(means) * 1.25, 2.0))

    fig.suptitle("5-Seed Benchmark: SOH Extrapolation Accuracy, EOL Error & Physical Monotonicity", fontsize=12, y=1.01)
    fig.tight_layout()
    out = figures_dir / "03_benchmark_ood_and_crosscell.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_04_residual_distribution(cfg: dict[str, Any], figures_dir: Path) -> Path:
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    model = load_saved_pinn(models_dir / "cell_pinn_ood_best.pt")

    df = add_prognostic_features(pd.read_parquet(processed_dir / "nasa_battery_cycles.parquet"))
    split = build_future_cycle_ood_split(df, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    x_test = prep.transform_raw(split.test)

    with torch.no_grad():
        x_t = torch.from_numpy(x_test.astype(np.float32))
        x_norm = model.backbone.normalize(x_t)
        res_pct = (model.residual_bound * torch.tanh(model.residual_mlp(x_norm).squeeze(-1))).numpy() * 100.0

    b_pct = model.residual_bound * 100.0
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.hist(res_pct, bins=40, color="#1b9e77", alpha=0.85, density=True)
    ax.axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.6, label="Pure Arrhenius-PowerLaw Backbone (0%)")
    ax.axvline(-b_pct, color="#222222", linestyle=":", linewidth=1.3, label=f"Hard Bounds (±{b_pct:.0f}% SOH)")
    ax.axvline(b_pct, color="#222222", linestyle=":", linewidth=1.3)
    ax.set_title("Distribution of Bounded Neural Residual Corrections on Unseen Late-Life Cycles")
    ax.set_xlabel("Bounded Residual Correction 0.12 · tanh(MLP_res(x))  (% SOH)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)

    fig.tight_layout()
    out = figures_dir / "04_residual_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_05_onnx_benchmark(reports_dir: Path, figures_dir: Path) -> Path:
    ob = _load_json(reports_dir / "onnx_benchmark.json")
    backends = ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    lat = ob["latency_cpu"]
    p50s = [lat["pytorch_fp32"]["p50_ms"], lat["onnx_fp32"]["p50_ms"], lat["onnx_int8"]["p50_ms"]]
    p95s = [lat["pytorch_fp32"]["p95_ms"], lat["onnx_fp32"]["p95_ms"], lat["onnx_int8"]["p95_ms"]]

    acc = ob["accuracy_ood_test"]
    maes = [acc["pytorch_fp32"]["mae_pct"], acc["onnx_fp32"]["mae_pct"], acc["onnx_int8"]["mae_pct"]]
    r2s = [acc["pytorch_fp32"]["r2"], acc["onnx_fp32"]["r2"], acc["onnx_int8"]["r2"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    x = np.arange(len(backends))

    ax = axes[0]
    ax.bar(x - 0.17, p50s, 0.32, label="p50 Latency (ms)", color="#1b9e77")
    ax.bar(x + 0.17, p95s, 0.32, label="p95 Latency (ms)", color="#2c3e50")
    for i in range(len(backends)):
        ax.text(x[i] - 0.17, p50s[i] * 1.04, f"{p50s[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(backends)
    ax.set_ylabel(f"CPU Latency (ms / batch={ob['batch_size']})")
    ax.set_title("Edge BMS CPU Latency (PyTorch vs. ONNX Runtime)")
    ax.legend(frameon=False)

    ax = axes[1]
    colors = ["#7f8c8d", "#2980b9", "#27ae60" if ob["drift_guardrail"]["int8_passed"] else "#c0392b"]
    bars = ax.bar(x, maes, 0.45, color=colors)
    for b, m, r in zip(bars, maes, r2s):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + max(maes) * 0.03,
            f"MAE={m:.2f}%\nR²={r:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    status = "PASS" if ob["drift_guardrail"]["int8_passed"] else "FAIL (Use FP32)"
    ax.set_xticks(x)
    ax.set_xticklabels(backends)
    ax.set_ylabel("OOD Test SOH MAE (% points)")
    ax.set_ylim(0, max(maes) * 1.28)
    ax.set_title(f"Accuracy-Drift Guardrail: INT8 {status}")

    fig.tight_layout()
    out = figures_dir / "05_onnx_latency_and_drift.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_figures(cfg: dict[str, Any]) -> list[Path]:
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg, cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_01_nasa_fleet(cfg, figures_dir),
        plot_02_ood_eol_extrapolation(reports_dir, figures_dir),
        plot_03_benchmark(reports_dir, figures_dir),
        plot_04_residual_distribution(cfg, figures_dir),
        plot_05_onnx_benchmark(reports_dir, figures_dir),
    ]
