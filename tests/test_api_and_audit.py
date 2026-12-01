"""Smoke tests for FastAPI ONNX Runtime inference service and BMS Fleet Health Audit CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from api.server import create_app
from src.data.features import FEATURE_NAMES
from src.deploy.fleet_audit import predict_cell_eol_onnx
from src.models.pinn import CellPINN


def _export_temp_onnx(tmp_path: Path) -> Path:
    """Export a lightweight CellPINN ONNX artifact so CI tests pass without committed binaries."""
    mean = torch.tensor([40.0, 24.0, 2.0, 1.85, 10.0, 3.5, -0.10], dtype=torch.float32)
    std = torch.tensor([25.0, 10.0, 1.0, 0.2, 5.0, 0.1, 0.2], dtype=torch.float32)
    model = CellPINN(mean, std, hidden_dims=[32, 16], dropout=0.0)
    model.eval()

    onnx_path = tmp_path / "cell_pinn_test.onnx"
    dummy = mean.unsqueeze(0).repeat(4, 1)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["soh_pred"],
        dynamic_axes={"features": {0: "batch"}, "soh_pred": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    return onnx_path


@pytest.fixture()
def onnx_model_path(tmp_path: Path) -> Path:
    repo_onnx = Path(__file__).resolve().parents[1] / "outputs" / "models" / "cell_pinn_fp32.onnx"
    if repo_onnx.exists():
        return repo_onnx
    return _export_temp_onnx(tmp_path)


def test_fastapi_health_predict_soh_and_eol(onnx_model_path: Path) -> None:
    app = create_app(model_path=onnx_model_path)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["feature_names"] == FEATURE_NAMES

    r_soh = client.post(
        "/predict-soh",
        json={
            "samples": [
                {
                    "cycle": 20,
                    "t_amb_c": 24.0,
                    "i_dis_a": 2.0,
                    "c0_ah": 1.856,
                    "t_rise_init": 9.8,
                    "v_mean_init": 3.52,
                    "soh_slope_init": -0.11,
                },
                {
                    "cycle": 120,
                    "t_amb_c": 24.0,
                    "i_dis_a": 2.0,
                    "c0_ah": 1.856,
                    "t_rise_init": 9.8,
                    "v_mean_init": 3.52,
                    "soh_slope_init": -0.11,
                },
            ]
        },
    )
    assert r_soh.status_code == 200
    soh_data = r_soh.json()
    assert len(soh_data["predictions"]) == 2
    s_early = soh_data["predictions"][0]["soh"]
    s_late = soh_data["predictions"][1]["soh"]
    assert 0.0 <= s_late <= s_early <= 1.15

    r_eol = client.post(
        "/predict-eol",
        json={
            "current_cycle": 50,
            "t_amb_c": 24.0,
            "i_dis_a": 2.0,
            "c0_ah": 1.856,
            "t_rise_init": 9.8,
            "v_mean_init": 3.52,
            "soh_slope_init": -0.11,
            "eol_threshold": 0.80,
            "max_horizon": 300,
            "alert_window": 30,
        },
    )
    assert r_eol.status_code == 200
    eol_data = r_eol.json()
    assert eol_data["alert_status"] in {"ALREADY_EOL", "CRITICAL", "WARNING", "HEALTHY"}
    assert 0.0 <= eol_data["current_soh"] <= 1.15
    if eol_data["predicted_eol_cycle"] is not None:
        assert eol_data["predicted_eol_cycle"] >= 50
        assert eol_data["rul_cycles"] == eol_data["predicted_eol_cycle"] - 50


def test_fleet_audit_single_cell_onnx_uncertainty(onnx_model_path: Path) -> None:
    session = ort.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
    base_feat = np.array([50.0, 24.0, 2.0, 1.856, 9.8, 3.52, -0.11], dtype=np.float32)
    res = predict_cell_eol_onnx(
        session=session,
        base_features=base_feat,
        current_cycle=50,
        eol_threshold=0.80,
        max_horizon=300,
        alert_window=30,
        sigma_empirical=0.019,
    )
    assert res["alert_status"] in {"ALREADY_EOL", "CRITICAL", "WARNING", "HEALTHY"}
    assert res["soh_ci95_halfwidth"] > 0.0
    if res["rul_ci_low_cycles"] is not None and res["pred_rul_cycles"] is not None:
        assert res["rul_ci_low_cycles"] <= res["pred_rul_cycles"]
