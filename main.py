"""CELL-PINN CLI — Reproducible Physics-Constrained Li-ion Battery Digital Twin Pipeline."""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.config import load_config
from src.data.ingest import ingest_nasa_batteries
from src.deploy.fleet_audit import run_fleet_health_audit
from src.deploy.onnx_bench import export_and_benchmark_onnx
from src.eval.benchmark import run_full_benchmark
from src.viz.diagnostics import generate_all_figures


def cmd_ingest(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    audit = ingest_nasa_batteries(cfg, force=force)
    print("\n=== NASA PCoE Battery Fleet Audit ===")
    print(json.dumps(audit, indent=2))
    return audit


def cmd_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    report = run_full_benchmark(cfg)
    print("\n=== 5-Seed Summary: Future-Cycle OOD Extrapolation (>60% Life / EOL) ===")
    print(json.dumps(report["future_cycle_ood"]["summary_mean_std"], indent=2))
    print("\n=== 5-Seed Summary: Held-Out Unseen Cells ===")
    print(json.dumps(report["heldout_cells"]["summary_mean_std"], indent=2))
    return report


def cmd_export(cfg: dict[str, Any]) -> dict[str, Any]:
    report = export_and_benchmark_onnx(cfg)
    print("\n=== ONNX Runtime CPU Benchmark & Guardrail ===")
    print(json.dumps(report["latency_cpu"], indent=2))
    print(json.dumps(report["drift_guardrail"], indent=2))
    return report


def cmd_figures(cfg: dict[str, Any]) -> None:
    paths = generate_all_figures(cfg)
    print("\n=== Generated Diagnostic Figures ===")
    for p in paths:
        print(f"  - {p}")


def cmd_audit(
    cfg: dict[str, Any],
    model_variant: str = "fp32",
    scope: str = "fleet",
    alert_window: int = 30,
    eol_threshold: float | None = None,
    at_frac: float = 0.50,
    max_horizon: int = 300,
) -> dict[str, Any]:
    report = run_fleet_health_audit(
        cfg,
        model_variant=model_variant,
        scope=scope,
        alert_window=alert_window,
        eol_threshold=eol_threshold,
        at_frac=at_frac,
        max_horizon=max_horizon,
    )
    print("\n=== BMS Fleet Health & Maintenance Alert Audit ===")
    print(json.dumps(report["metadata"], indent=2))
    print(f"  CSV report: {report['csv_path']}")
    print(f"  MD summary: {report['md_path']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="cell-pinn", description="CELL-PINN: Li-ion Battery SOH & EOL Digital Twin")
    parser.add_argument("--config", type=str, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Download and parse all 29 NASA PCoE .mat files")
    p_ing.add_argument("--force", action="store_true")
    sub.add_parser("benchmark", help="Run 5-seed Future-Cycle OOD and Held-Out Cell benchmarks")
    sub.add_parser("export", help="Export CellPINN to ONNX FP32/INT8 and run CPU latency & drift audit")
    sub.add_parser("figures", help="Generate numbered diagnostic figures in outputs/figures/")

    p_audit = sub.add_parser("audit", help="Run ONNX BMS Fleet Health & Maintenance Alert Audit (CSV + Markdown)")
    p_audit.add_argument("--model", choices=["fp32", "int8"], default="fp32", help="Exported ONNX artifact precision")
    p_audit.add_argument("--scope", choices=["fleet", "heldout"], default="fleet", help="Audit all 16 fleet cells or held-out unseen cells")
    p_audit.add_argument("--alert-window", type=int, default=30, help="Flag CRITICAL if projected RUL <= this cycle window")
    p_audit.add_argument("--eol-threshold", type=float, default=None, help="SOH End-of-Life threshold (default from config: 0.80)")
    p_audit.add_argument("--at-frac", type=float, default=0.50, help="Inspection point as fraction of observed cell life (0.0-1.0)")
    p_audit.add_argument("--max-horizon", type=int, default=300, help="Maximum forward projection cycle horizon")

    sub.add_parser("all", help="Run full end-to-end pipeline")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "ingest":
        cmd_ingest(cfg, force=args.force)
    elif args.command == "benchmark":
        cmd_benchmark(cfg)
    elif args.command == "export":
        cmd_export(cfg)
    elif args.command == "figures":
        cmd_figures(cfg)
    elif args.command == "audit":
        cmd_audit(
            cfg,
            model_variant=args.model,
            scope=args.scope,
            alert_window=args.alert_window,
            eol_threshold=args.eol_threshold,
            at_frac=args.at_frac,
            max_horizon=args.max_horizon,
        )
    elif args.command == "all":
        cmd_ingest(cfg)
        cmd_benchmark(cfg)
        cmd_export(cfg)
        cmd_figures(cfg)
        cmd_audit(cfg)


if __name__ == "__main__":
    main()
