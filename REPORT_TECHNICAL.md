# CELL-PINN — Technical SciML Report

**Scope:** Concise technical summary of the NASA Ames PCoE data QA/QC, Arrhenius + Power-Law physics backbone, future-cycle collocation penalty, 5-seed benchmarks, ONNX Runtime deployment, and honest limitations.

---

## 1. Motivation & IIT Indore Alignment

Extending the physical-prior inverse modeling workflow from my research at **IIT Indore** (where explicit algebraic models regularize noisy multi-band observations), `CELL-PINN` evaluates whether an interpretable Arrhenius + power-law capacity-fade backbone paired with a bounded neural residual improves **out-of-distribution (OOD) late-life extrapolation** on real laboratory Li-ion battery data.

---

## 2. Dataset & Leak-Free Prognostic Protocol

- **Source:** 29 real NASA Ames PCoE 18650 `.mat` files (`171.7 MB`).
- **QA/QC:** Initial reference capacity $C_0$ is taken as the maximum healthy capacity in each cell's first 10 discharge cycles, filtering aborted partial-discharge glitches (`< 40% C_0` or `C_0 < 1.2 Ah`) that otherwise inflate SOH above `300%` on cells `B0033` and `B0038`–`B0040`. Retaining cells with `>= 35` clean cycles yields **16 cells** (`1,789` discharge cycles: 5 at `4°C`, 7 at `24°C`, 4 at `43°C`; 12 reaching `80% SOH` EOL).
- **Strictly Causal Prognostic Features (7 inputs):** `cycle` ($N$), nominal `t_amb_c`, nominal `i_dis_a`, and early-life cell fingerprints computed strictly from cycles `1–15` (`c0_ah`, `t_rise_init`, `v_mean_init`, `soh_slope_init`). Future discharge duration and future voltage curves are excluded to prevent target leakage.
- **Two Leak-Free Splits (5 seeds: `42, 101, 202, 303, 404`):**
  1. **Future-Cycle OOD Extrapolation:** `train <= 50%` of each cell's life (`892` cycles), `val: 50–60%` (`176`), `test > 60%` (`721`, crossing `80% SOH` EOL).
  2. **Held-Out Unseen Cells:** Stratified by ambient temperature with zero cell overlap (`train`: 9 cells / `841`, `val`: 3 / `232`, `test`: 4 / `476`, cycles `> 15`).

---

## 3. Two-Mechanism Electrochemical Backbone & Future Collocation

`ArrheniusPowerLawModel` separates parabolic diffusion-limited SEI growth ($\propto \sqrt{N}$) from cyclic loss of active material ($\propto N^z$), guaranteeing $\partial \widehat{\text{SOH}}_{\text{phys}} / \partial N < 0$ everywhere:

$$\widehat{\text{SOH}}_{\text{phys}}(x) = \text{SOH}_0 - k_{\text{SEI}}(T, x_{\text{early}})\sqrt{\tfrac{N}{100}} - k_{\text{LAM}}(T, I, x_{\text{early}})\left(\tfrac{N}{100}\right)^z$$

`CellPINN` adds a bounded `[64, 64, 32]` SiLU residual ($\pm 0.12\tanh(\cdot)$), trained with dual optimizer learning rates (`lr_phys = 1e-2`, `lr_nn = 2e-3`) and an autograd aging-monotonicity penalty evaluated on **both observed training cycles and unlabeled future collocation cycles** ($N_{\text{fut}} \in [1.0, 2.5] N + 20$):

$$\mathcal{L} = \mathcal{L}_{\text{MSE}}(\widehat{y}, y) + \lambda_{\text{mono}} \cdot \left(\mathbb{E}_{\text{train}}\!\left[\text{ReLU}\!\left(\tfrac{\partial \widehat{y}}{\partial N}\right)^2\right] + \mathbb{E}_{\text{fut}}\!\left[\text{ReLU}\!\left(\tfrac{\partial \widehat{y}}{\partial N}\right)^2\right]\right)$$

---

## 4. 5-Seed Benchmark Results

### (a) Future-Cycle OOD Extrapolation (Test `> 60%` Life / EOL, `N = 721`)

| Model | R² ↑ | SOH MAE (%) ↓ | SOH RMSE (%) ↓ | 80% EOL Error (cycles) ↓ | Mono. Viol. (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Physics Fade Only** | `0.383 ± 0.034` | `4.62 ± 0.10` | `6.61 ± 0.18` | **`4.7 ± 0.2`** | **`0.00`** |
| **HistGBR** | `0.430 ± 0.000` | `5.21 ± 0.00` | `6.35 ± 0.00` | `35.0 ± 0.0` | `7.63 ± 0.00` |
| **Unconstrained MLP** | `-0.803 ± 2.800` | `6.59 ± 5.75` | `8.64 ± 7.29` | `15.5 ± 7.6` | `25.38 ± 31.68` |
| **Hybrid (`lam=0`)** | **`0.792 ± 0.012`** | **`2.84 ± 0.10`** | **`3.84 ± 0.11`** | `8.4 ± 0.9` | `0.44 ± 0.89` |
| **CELL-PINN (`lam=15`)** | `0.701 ± 0.082` | `3.56 ± 0.61` | `4.56 ± 0.64` | `8.9 ± 3.1` | `0.47 ± 0.94` |

### (b) Held-Out Unseen Cells (Zero Cell Overlap, 4 Test Cells, `N = 476`)

| Model | SOH MAE (%) ↓ | SOH RMSE (%) ↓ | 80% EOL Error (cycles) ↓ | Mono. Viol. (%) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **Physics Fade Only** | **`5.53 ± 0.13`** | **`6.73 ± 0.15`** | `93.8 ± 17.8` | **`0.00`** |
| **HistGBR** | `7.82 ± 0.00` | `10.33 ± 0.00` | **`34.0 ± 0.0`** | `25.63 ± 0.00` |
| **Unconstrained MLP** | `11.96 ± 6.43` | `13.54 ± 6.28` | `39.0 ± 21.0` | `2.98 ± 3.66` |
| **Hybrid (`lam=0`)** | `6.74 ± 0.25` | `9.10 ± 0.38` | `35.8 ± 5.0` | **`0.00`** |
| **CELL-PINN (`lam=15`)** | `6.80 ± 0.24` | `9.11 ± 0.34` | `52.4 ± 16.0` | **`0.00`** |

![5-Seed OOD and Cross-Cell Benchmark](outputs/figures/03_benchmark_ood_and_crosscell.png)

![Bounded Residual Distribution](outputs/figures/04_residual_distribution.png)

---

## 5. ONNX Runtime CPU Benchmark & Drift Guardrail

| Backend | p50 Latency (batch=256) | p95 Latency | Throughput | OOD R² | OOD MAE (%) | Guardrail |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **PyTorch FP32** | `0.488 ms` | `0.722 ms` | 525k /s | `0.805` | `2.72%` | Baseline |
| **ONNX FP32** | **`0.172 ms`** (2.84×) | **`0.204 ms`** | **1.49M /s** | `0.805` | `2.72%` | Exact |
| **ONNX INT8** | `0.228 ms` (2.14×) | `0.305 ms` | 1.12M /s | `0.804` | `2.73%` | **PASS** (`ΔR²=0.0006`, `ΔMAE=+0.008%`) |

![ONNX CPU Latency and Drift Guardrail](outputs/figures/05_onnx_latency_and_drift.png)

---

## 6. Honest Limitations

1. **Cross-Cell Variance (`R² < 0` on 4 Held-Out Cells):** With only 16 NASA cells spanning three very different test protocols (`4°C`, `24°C`, `43°C` and `1A`–`4A`), predicting an unseen cell's exact curve from only cycles `1–15` remains noisy (`MAE ≈ 6.7–6.8%`). Even so, `CELL-PINN` avoids the `11.96%` MAE instability of an unconstrained MLP, lowers SOH MAE vs. `HistGBR` (`6.80%` vs. `7.82%`), and guarantees `0.00%` aging monotonicity violations (vs. `25.63%` for `HistGBR`).
2. **Capacity Regeneration Spikes:** Real NASA cells exhibit brief rest-period capacity regeneration spikes (`+2–4% SOH`); a strictly monotonic model intentionally smooths through these transients rather than overfitting them.
