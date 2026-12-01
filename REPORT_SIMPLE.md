# CELL-PINN — Li-ion Battery Health & End-of-Life Digital Twin Brief

**Audience:** Battery Management System (BMS), Satellite EPS, and Industrial Digital Twin engineers  
**Data:** Real NASA Ames PCoE 18650 Li-ion battery cycling dataset (16 QA/QC-verified cells across 4°C, 24°C, and 43°C; 1,789 discharge cycles)

---

## 1. The Practical Problem

In EV fleets, grid storage, and Low-Earth-Orbit (LEO) satellites, you need to know **when a battery will cross its 80% State-of-Health (SOH) End-of-Life (EOL) threshold** long before it actually fails.

Standard tree models (`HistGradientBoosting`) fit historical cycles well, but **cannot extrapolate past the highest cycle number seen during training** — they predict a flat line and miss End-of-Life completely. Unconstrained neural networks extrapolate unpredictably and can even predict that an aging battery is healing itself.

---

## 2. How `CELL-PINN` Solves It

`CELL-PINN` embeds a standard electrochemical capacity-fade law (Arrhenius temperature acceleration + power-law cycle aging) directly inside a compact PyTorch network, restricting the neural network to a bounded `±12%` correction and penalizing unphysical capacity recovery via automatic differentiation.

![Late-Life & End-of-Life OOD Extrapolation](outputs/figures/02_ood_eol_extrapolation.png)

### Key Operational Takeaways
1. **~4× More Accurate End-of-Life Prediction & Sharp OOD Accuracy:** Trained only on the first 50% of each battery's life, `CELL-PINN` achieves **`R² = 0.70–0.79` (`2.8–3.6%` SOH MAE)** and predicts the 80% SOH crossing within **`8.4–8.9 cycles`**, compared to **`35.0 cycles`** (`R² = 0.43`) for `HistGBR` and unstable blow-ups (`R² = -0.80`) for an unconstrained neural net.
2. **Safer on Brand-New Cells:** On completely unseen batteries (given only their first 15 cycles), `CELL-PINN` achieves lower SOH error (**`6.8%`** MAE vs. **`7.8%`** for `HistGBR` and **`12.0%`** for `Unconstrained MLP`) with **`0.0%`** unphysical aging reversals.
3. **Ready for Edge BMS Hardware:** Exported to ONNX Runtime, `CELL-PINN` runs in **`0.172 ms`** per batch of 256 on CPU (**2.84×** faster than PyTorch) and passes dynamic INT8 quantization with negligible accuracy drift (`ΔMAE = 0.008% SOH`).

![NASA Fleet Audit](outputs/figures/01_nasa_fleet_audit.png)
