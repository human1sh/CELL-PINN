# CELL-PINN

**Physics-Constrained Li-ion Battery State-of-Health & End-of-Life Digital Twin (NASA Ames PCoE)**

[![CI](https://github.com/human1sh/CELL-PINN/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/CELL-PINN/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-C%2B%2B17%20%2F%20FP32%20%2F%20INT8-005CED.svg)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Docker-009688.svg)](https://fastapi.tiangolo.com/)

`CELL-PINN` is a compact Scientific Machine Learning (SciML) project applying physical-prior inverse modeling (motivated by my multi-wavelength SED modeling work at **IIT Indore**) to a real industrial and spacecraft Electrical Power System (EPS) reliability problem: **extrapolating Lithium-ion battery State-of-Health (SOH) and 80% End-of-Life (EOL) from early cycling data**.

---

## Research Summary

| | |
|---|---|
| **Question** | Can physics priors extrapolate Li-ion state of health and end of life from early-cycle data without unphysical healing? |
| **Approach** | Two-mechanism aging backbone (SEI diffusion √N and active-material loss N^z) plus a bounded residual MLP, with an aging-monotonicity penalty. |
| **Baselines & validation** | HistGBR and an unconstrained MLP; future-cycle OOD split (train ≤ 50% life, test > 60% life) and held-out cells; 5 seeds; causal features from cycles 1–15 only. |
| **Headline result** | EOL error 8.9 cycles vs 35.0 (HistGBR), ~4× lower; R² 0.701 ± 0.082 with 0.47% monotonicity violations (λ=15); C++17 ONNX runs 4.81× faster than PyTorch (0.101 ms per batch of 256). |
| **Limitations** | Only 16 cells (12 reach EOL) from one laboratory dataset (NASA Ames PCoE), not Indian field data. Trade-off: λ=0 gives higher R² (0.792) than λ=15 (0.701). The held-out-cell gain is modest (SOH MAE 6.80% vs 7.82%). |
| **Open questions** | Validation on other datasets and chemistries, field telemetry, and calibrated uncertainty on EOL predictions. |
| **Reproduce** | `pip install -r requirements.txt`, then run the full pipeline as in Quickstart below. |

---

## Key Results (Real NASA Ames PCoE 18650 Fleet, 5-Seed Benchmark)

- **Real Laboratory Dataset**: Downloaded and parsed all **29 NASA PCoE `.mat` files** (`171.7 MB`), yielding **16 QA/QC-clean 18650 cells** (`1,789` discharge cycles across `4°C`, `24°C`, and `43°C`, with `12` cells crossing `80% SOH` EOL). Features are strictly causal (early-life cycles `1–15` only; zero future voltage/duration leakage).
- **Future-Cycle OOD Extrapolation (Train ≤ 50% life -> Test > 60% life / EOL):**
  - `HistGBR` flattens past the training cycle horizon, missing `80% SOH` End-of-Life by **35.0 cycles** (`R² = 0.430`, `MAE = 5.21%`).
  - `Unconstrained MLP` is unstable across seeds (`R² = -0.803 ± 2.800`, collapsing to `-6.38` on seed 303; `25.4%` monotonicity violations).
  - **`CELL-PINN`** (two-mechanism SEI diffusion `sqrt(N)` + cyclic active-material loss `N^z` backbone + bounded residual MLP) jumps to **`R² = 0.792 ± 0.012` (`MAE = 2.84%`)** at `lam=0` and **`R² = 0.701 ± 0.082` (`MAE = 3.56%`, `0.47%` monotonicity violations)** at `lam=15`, cutting End-of-Life error **~4×** vs. `HistGBR` (`8.9` vs. `35.0 cycles`).
- **Held-Out Unseen Cells (Zero Cell Overlap):**
  - `CELL-PINN` beats both `HistGBR` and `Unconstrained MLP` on SOH MAE (**`6.80%`** vs. **`7.82%`** and **`11.96%`**) with **`0.00%`** aging monotonicity violations (vs. `25.6%` for `HistGBR`).
- **Edge BMS CPU Deployment (PyTorch Python vs. ONNX Runtime Python vs. ONNX Runtime C++17):**
  - Eliminating Python runtime overhead via the C++17 ONNX Runtime wrapper (`cpp/cell_pinn_bench.cpp`) cuts p50 latency to **`0.101 ms`** per batch of 256 (**4.81×** faster than PyTorch Python, **2.52M samples/s**). Dynamic INT8 passes the accuracy-drift guardrail (`ΔR² = 0.0006`, `ΔMAE = +0.008% SOH`).

### CPU Inference Benchmark (Batch = 256, 4 Intra-Op Threads, FP32)

| Runtime Backend | p50 Latency | p95 Latency | Throughput | Speedup vs. PyTorch |
| :--- | ---: | ---: | ---: | ---: |
| **PyTorch (Python)** | `0.4879 ms` | `0.7215 ms` | `524,689 samples/s` | `1.00×` |
| **ONNX Runtime (Python)** | `0.1715 ms` | `0.2041 ms` | `1,492,581 samples/s` | `2.84×` |
| **ONNX Runtime (C++17)** | **`0.1014 ms`** | **`0.1476 ms`** | **`2,524,543 samples/s`** | **`4.81×`** |

> Dynamic INT8 (`cell_pinn_int8.onnx`, `29.5 KB`) runs at `0.2276 ms` (Python, `2.14×`) and `0.1152 ms` (C++17, `4.24×`, `2.22M samples/s`) while passing the accuracy-drift guardrail (`ΔR² = 0.0006`, `ΔMAE = +0.008% SOH`).

![Late-Life & End-of-Life OOD Extrapolation on Real NASA Li-ion Cells](outputs/figures/02_ood_eol_extrapolation.png)

---

## Architecture

$$\widehat{\text{SOH}}(x) = \underbrace{\text{SOH}_0 - k_{\text{SEI}}(T, x_{\text{early}})\sqrt{\tfrac{N}{100}} - k_{\text{LAM}}(T, I, x_{\text{early}})\left(\tfrac{N}{100}\right)^z}_{\text{Arrhenius + Two-Mechanism Capacity-Fade Backbone } (\partial/\partial N < 0)} + 0.12 \cdot \tanh(\text{MLP}_{\text{res}}(x_{\text{norm}}))$$

Trained with dual optimizer learning rates (`lr_phys = 1e-2`, `lr_nn = 2e-3`) and an autograd aging-monotonicity penalty $\lambda_{\text{mono}} \cdot \mathbb{E}[\text{ReLU}(\partial \widehat{\text{SOH}} / \partial N)^2]$ evaluated on both observed and unlabeled future collocation cycles.

---

## Quickstart & Operational Deliverables

```bash
pip install -r requirements.txt
pytest -v

# 1. Full reproducible pipeline (ingest -> 5-seed benchmark -> ONNX export -> figures -> fleet audit)
python3 main.py all

# 2. BMS Fleet Health & Maintenance Alert Audit CLI (CSV + Markdown with RUL & 95% CI across seeds)
python3 main.py audit --scope fleet --alert-window 30 --eol-threshold 0.80

# 3. Production FastAPI ONNX Runtime microservice (/health, /predict-soh, /predict-eol)
uvicorn api.server:app --host 0.0.0.0 --port 8000
# Or build the lightweight PyTorch-free Docker image:
docker build -t cell-pinn-api .
docker run -p 8000:8000 cell-pinn-api

# 4. C++17 ONNX Runtime native benchmark (FP32 / INT8)
cmake -S cpp -B cpp/build -DONNXRUNTIME_ROOT="$CONDA_PREFIX"
cmake --build cpp/build -j
./cpp/build/cell_pinn_bench outputs/models/cell_pinn_fp32.onnx 256 15 100 4
```

## Reports & Generated Artifacts

- **Engineering / BMS & Digital Twin Brief:** [REPORT_SIMPLE.md](REPORT_SIMPLE.md)
- **Technical SciML Note:** [REPORT_TECHNICAL.md](REPORT_TECHNICAL.md)
- **BMS Fleet Health & Maintenance Alert Report:** [outputs/reports/fleet_health_audit.md](outputs/reports/fleet_health_audit.md) ([CSV](outputs/reports/fleet_health_audit.csv))
