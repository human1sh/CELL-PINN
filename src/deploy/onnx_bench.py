"""ONNX Runtime FP32 & INT8 export, CPU latency benchmark, and accuracy-drift guardrail."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import resolve_path
from src.data.features import LeakFreePreprocessor, add_prognostic_features, build_future_cycle_ood_split
from src.models.pinn import CellPINN, predict_torch


def load_saved_pinn(ckpt_path: Path) -> CellPINN:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CellPINN(
        feat_mean=torch.from_numpy(np.asarray(ckpt["feat_mean"], dtype=np.float32)),
        feat_std=torch.from_numpy(np.asarray(ckpt["feat_std"], dtype=np.float32)),
        hidden_dims=list(ckpt["hidden_dims"]),
        dropout=float(ckpt["dropout"]),
        residual_bound=float(ckpt["residual_bound"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _bench_fn(fn: Any, x_batch: np.ndarray, warmup: int, runs: int) -> dict[str, float]:
    for _ in range(warmup):
        fn(x_batch)
    lat: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x_batch)
        lat.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lat, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    return {
        "p50_ms": round(p50, 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "throughput_samples_per_sec": round(float(len(x_batch) / (p50 / 1000.0)), 1),
    }


def export_and_benchmark_onnx(cfg: dict[str, Any]) -> dict[str, Any]:
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    model = load_saved_pinn(models_dir / "cell_pinn_ood_best.pt")
    df = add_prognostic_features(pd.read_parquet(processed_dir / "nasa_battery_cycles.parquet"))
    split = build_future_cycle_ood_split(df, cfg)
    prep = LeakFreePreprocessor.fit(split.train)
    x_test = prep.transform_raw(split.test)
    y_test = split.test["soh"].to_numpy(dtype=np.float32)

    opset = int(cfg["onnx"]["opset"])
    batch_size = int(cfg["onnx"]["batch_size"])
    warmup = int(cfg["onnx"]["warmup_runs"])
    runs = int(cfg["onnx"]["benchmark_runs"])

    fp32_path = models_dir / "cell_pinn_fp32.onnx"
    int8_path = models_dir / "cell_pinn_int8.onnx"

    # Pad or tile dummy to batch_size
    x_bench = np.resize(x_test, (batch_size, x_test.shape[1])).astype(np.float32)
    torch.onnx.export(
        model,
        torch.from_numpy(x_bench),
        str(fp32_path),
        input_names=["features"],
        output_names=["soh_pred"],
        dynamic_axes={"features": {0: "batch"}, "soh_pred": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QInt8)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    fp32_sess = ort.InferenceSession(str(fp32_path), opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(int8_path), opts, providers=["CPUExecutionProvider"])
    fp32_in = fp32_sess.get_inputs()[0].name
    int8_in = int8_sess.get_inputs()[0].name

    x_bench_t = torch.from_numpy(x_bench)
    with torch.no_grad():
        lat_pt = _bench_fn(lambda _: model(x_bench_t), x_bench, warmup, runs)
    lat_fp32 = _bench_fn(lambda xb: fp32_sess.run(None, {fp32_in: xb}), x_bench, warmup, runs)
    lat_int8 = _bench_fn(lambda xb: int8_sess.run(None, {int8_in: xb}), x_bench, warmup, runs)

    pred_pt = predict_torch(model, x_test)
    pred_fp32 = fp32_sess.run(None, {fp32_in: x_test.astype(np.float32)})[0]
    pred_int8 = int8_sess.run(None, {int8_in: x_test.astype(np.float32)})[0]

    def _m(yp: np.ndarray) -> dict[str, float]:
        return {
            "r2": round(float(r2_score(y_test, yp)), 5),
            "mae_soh": round(float(mean_absolute_error(y_test, yp)), 5),
            "mae_pct": round(float(100.0 * mean_absolute_error(y_test, yp)), 3),
        }

    m_pt, m_fp32, m_int8 = _m(pred_pt), _m(pred_fp32), _m(pred_int8)
    r2_drop = round(m_fp32["r2"] - m_int8["r2"], 5)
    mae_inc = round(m_int8["mae_soh"] - m_fp32["mae_soh"], 5)
    passed = bool(
        (r2_drop <= float(cfg["onnx"]["max_int8_r2_drop"]))
        and (mae_inc <= float(cfg["onnx"]["max_int8_mae_increase"]))
    )

    report = {
        "batch_size": batch_size,
        "opset": opset,
        "artifacts": {
            "fp32_size_kb": round(fp32_path.stat().st_size / 1024.0, 2),
            "int8_size_kb": round(int8_path.stat().st_size / 1024.0, 2),
        },
        "latency_cpu": {
            "pytorch_fp32": lat_pt,
            "onnx_fp32": lat_fp32,
            "onnx_int8": lat_int8,
            "speedup_fp32_vs_pytorch": round(lat_pt["p50_ms"] / max(lat_fp32["p50_ms"], 1e-6), 2),
            "speedup_int8_vs_pytorch": round(lat_pt["p50_ms"] / max(lat_int8["p50_ms"], 1e-6), 2),
        },
        "accuracy_ood_test": {
            "pytorch_fp32": m_pt,
            "onnx_fp32": m_fp32,
            "onnx_int8": m_int8,
            "fp32_max_abs_diff": round(float(np.max(np.abs(pred_pt - pred_fp32))), 6),
        },
        "drift_guardrail": {
            "observed_int8_r2_drop": r2_drop,
            "observed_int8_mae_increase_soh": mae_inc,
            "int8_passed": passed,
            "recommended_artifact": "onnx_int8" if passed else "onnx_fp32",
        },
    }
    with open(reports_dir / "onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
