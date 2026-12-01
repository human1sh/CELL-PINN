"""Minimal production FastAPI service wrapping the exported CELL-PINN ONNX Runtime model.

Endpoints:
  - GET  /health       : Service & ONNX Runtime readiness check
  - POST /predict-soh  : Batch State-of-Health (SOH) inference
  - POST /predict-eol  : Forward cycle sweep for 80% SOH End-of-Life (EOL) & RUL alert
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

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

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "outputs" / "models" / "cell_pinn_fp32.onnx"


class BatterySample(BaseModel):
    """Strictly causal 7-feature operating + early-life cell signature."""

    cycle: float = Field(..., ge=1.0, description="Discharge cycle index N")
    t_amb_c: float = Field(24.0, ge=-20.0, le=80.0, description="Ambient temperature (°C)")
    i_dis_a: float = Field(2.0, gt=0.0, le=20.0, description="Nominal discharge current (A)")
    c0_ah: float = Field(1.85, gt=0.2, le=10.0, description="Initial reference capacity (Ah)")
    t_rise_init: float = Field(10.0, ge=0.0, le=50.0, description="Early-life self-heating (°C)")
    v_mean_init: float = Field(3.5, ge=2.5, le=4.3, description="Early-life mean discharge voltage (V)")
    soh_slope_init: float = Field(-0.12, ge=-2.0, le=1.0, description="Early fade slope per 100 cycles")


class PredictSOHRequest(BaseModel):
    samples: list[BatterySample] = Field(..., min_length=1, max_length=4096)


class SOHPrediction(BaseModel):
    cycle: float
    soh: float


class PredictSOHResponse(BaseModel):
    predictions: list[SOHPrediction]
    latency_ms: float
    model: str


class PredictEOLRequest(BaseModel):
    current_cycle: int = Field(..., ge=1, le=2000, description="Current discharge cycle index")
    t_amb_c: float = Field(24.0, ge=-20.0, le=80.0)
    i_dis_a: float = Field(2.0, gt=0.0, le=20.0)
    c0_ah: float = Field(1.85, gt=0.2, le=10.0)
    t_rise_init: float = Field(10.0, ge=0.0, le=50.0)
    v_mean_init: float = Field(3.5, ge=2.5, le=4.3)
    soh_slope_init: float = Field(-0.12, ge=-2.0, le=1.0)
    eol_threshold: float = Field(0.80, gt=0.3, lt=1.0, description="SOH End-of-Life threshold")
    max_horizon: int = Field(300, ge=10, le=5000, description="Forward sweep cycle horizon")
    alert_window: int = Field(30, ge=1, le=500, description="CRITICAL maintenance alert window (cycles)")


class PredictEOLResponse(BaseModel):
    current_cycle: int
    current_soh: float
    eol_threshold: float
    predicted_eol_cycle: int | None
    rul_cycles: int | None
    alert_status: str
    latency_ms: float
    model: str


class _ONNXModelState:
    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self.session: ort.InferenceSession | None = None
        self.input_name: str = "features"

    def ensure_loaded(self) -> ort.InferenceSession:
        if self.session is None:
            if not self.model_path.exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"ONNX model not found at {self.model_path}. Run `python3 main.py export` first.",
                )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_OP_THREADS", "4"))
            self.session = ort.InferenceSession(
                str(self.model_path),
                opts,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
        return self.session


def _samples_to_array(samples: list[BatterySample]) -> np.ndarray:
    return np.array(
        [
            [
                s.cycle,
                s.t_amb_c,
                s.i_dis_a,
                s.c0_ah,
                s.t_rise_init,
                s.v_mean_init,
                s.soh_slope_init,
            ]
            for s in samples
        ],
        dtype=np.float32,
    )


def create_app(model_path: str | Path | None = None) -> FastAPI:
    resolved_path = Path(model_path or os.getenv("CELL_PINN_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    state = _ONNXModelState(resolved_path)

    app = FastAPI(
        title="CELL-PINN BMS Inference API",
        description="Physics-Constrained Li-ion Battery SOH & EOL Digital Twin (ONNX Runtime)",
        version="1.0.0",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = False
        try:
            state.ensure_loaded()
            loaded = True
        except HTTPException:
            loaded = False
        return {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "model_path": str(state.model_path),
            "ort_version": ort.__version__,
            "feature_names": FEATURE_NAMES,
        }

    @app.post("/predict-soh", response_model=PredictSOHResponse)
    def predict_soh(req: PredictSOHRequest) -> PredictSOHResponse:
        sess = state.ensure_loaded()
        x = _samples_to_array(req.samples)
        t0 = time.perf_counter()
        preds = sess.run(None, {state.input_name: x})[0].reshape(-1)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictSOHResponse(
            predictions=[
                SOHPrediction(cycle=float(s.cycle), soh=round(float(p), 5))
                for s, p in zip(req.samples, preds)
            ],
            latency_ms=round(latency_ms, 4),
            model=state.model_path.name,
        )

    @app.post("/predict-eol", response_model=PredictEOLResponse)
    def predict_eol(req: PredictEOLRequest) -> PredictEOLResponse:
        sess = state.ensure_loaded()
        horizon_end = max(req.current_cycle + 1, req.max_horizon)
        cycles = np.arange(req.current_cycle, horizon_end + 1, dtype=np.int32)

        base = np.array(
            [
                float(req.current_cycle),
                req.t_amb_c,
                req.i_dis_a,
                req.c0_ah,
                req.t_rise_init,
                req.v_mean_init,
                req.soh_slope_init,
            ],
            dtype=np.float32,
        )
        x_sweep = np.repeat(base.reshape(1, -1), len(cycles), axis=0)
        x_sweep[:, CYCLE_IDX] = cycles.astype(np.float32)

        t0 = time.perf_counter()
        soh_curve = sess.run(None, {state.input_name: x_sweep})[0].reshape(-1)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        current_soh = float(soh_curve[0])
        hits = np.where(soh_curve <= req.eol_threshold)[0]
        pred_eol = int(cycles[int(hits[0])]) if len(hits) > 0 else None
        rul = (pred_eol - req.current_cycle) if pred_eol is not None else None

        if current_soh <= req.eol_threshold:
            alert = "ALREADY_EOL"
        elif rul is not None and rul <= req.alert_window:
            alert = "CRITICAL"
        elif rul is not None and rul <= 2 * req.alert_window:
            alert = "WARNING"
        else:
            alert = "HEALTHY"

        return PredictEOLResponse(
            current_cycle=req.current_cycle,
            current_soh=round(current_soh, 5),
            eol_threshold=req.eol_threshold,
            predicted_eol_cycle=pred_eol,
            rul_cycles=rul,
            alert_status=alert,
            latency_ms=round(latency_ms, 4),
            model=state.model_path.name,
        )

    return app


app = create_app()
