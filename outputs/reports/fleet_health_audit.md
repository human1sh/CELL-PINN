# CELL-PINN BMS Fleet Health & Maintenance Alert Report

- **Generated (UTC):** `2026-12-01T11:42:17+00:00`
- **ONNX Model Artifact:** `cell_pinn_fp32.onnx` (`1.30.0`)
- **Audit Scope:** `fleet` (16 cells, inspection at `50%` cell life)
- **EOL Threshold:** `80.0% SOH` | **Alert Window:** `<= 30 cycles` | **Horizon:** `300 cycles`
- **Total ONNX Inference Time:** `22.91 ms` (1.43 ms/cell)
- **Uncertainty Band:** 95% interval (`±1.96σ`) combining 5-seed Arrhenius physics-parameter ensemble spread and 5-seed OOD empirical dispersion (`σ_emp = 1.89% SOH`).

## Fleet Alert Summary

| Alert Level | Cell Count | Action Policy |
| :--- | ---: | :--- |
| `ALREADY_EOL` | 4 | Immediate pack derating / module replacement |
| `CRITICAL` (RUL <= 30 cyc) | 3 | Schedule preventive maintenance within current service window |
| `WARNING` (RUL <= 60 cyc or CI crosses window) | 5 | Increase BMS telemetry cadence & prepare spare module |
| `HEALTHY` | 4 | Nominal operation |

## Cell-by-Cell Prognostic Table

| Cell | Role | T (°C) | I (A) | Insp. Cyc | Pred SOH | True SOH | Pred EOL | Pred RUL [95% CI] | True EOL | Alert |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `B0006` | `train` | 24 | 2.01 | 84 | 75.3% | 72.1% | 84 | 0 [0, 0] | 61 | **ALREADY_EOL** |
| `B0046` | `train` | 4 | 1.01 | 34 | 78.5% | 75.5% | 34 | 0 [0, 17] | 18 | **ALREADY_EOL** |
| `B0047` | `train` | 4 | 1.00 | 34 | 77.9% | 75.5% | 34 | 0 [0, 12] | 18 | **ALREADY_EOL** |
| `B0048` | `heldout_val` | 4 | 1.00 | 34 | 78.6% | 79.3% | 34 | 0 [0, 18] | 21 | **ALREADY_EOL** |
| `B0005` | `heldout_val` | 24 | 2.01 | 84 | 84.0% | 83.4% | 108 | 24 [2, 49] | 101 | **CRITICAL** |
| `B0007` | `train` | 24 | 1.99 | 84 | 84.6% | 85.2% | 112 | 28 [5, 53] | 124 | **CRITICAL** |
| `B0018` | `train` | 24 | 2.01 | 66 | 85.2% | 82.6% | 94 | 28 [7, 49] | 75 | **CRITICAL** |
| `B0034` | `heldout_test` | 24 | 4.03 | 98 | 82.8% | 82.1% | 135 | 37 [0, 80] | 1 | **WARNING** |
| `B0030` | `train` | 43 | 4.02 | 20 | 91.7% | 93.3% | 72 | 52 [34, 70] | N/A | **WARNING** |
| `B0032` | `heldout_val` | 43 | 3.99 | 20 | 92.8% | 92.5% | 75 | 55 [38, 74] | N/A | **WARNING** |
| `B0055` | `train` | 4 | 1.99 | 51 | 81.5% | 83.7% | 106 | 55 [0, 156] | 1 | **WARNING** |
| `B0029` | `train` | 43 | 4.02 | 20 | 93.4% | 93.8% | 79 | 59 [41, 78] | N/A | **WARNING** |
| `B0031` | `heldout_test` | 43 | 3.97 | 20 | 94.5% | 95.2% | 91 | 71 [51, 93] | N/A | **HEALTHY** |
| `B0033` | `train` | 24 | 4.02 | 94 | 87.5% | 83.1% | 180 | 86 [43, 128] | 1 | **HEALTHY** |
| `B0036` | `heldout_test` | 24 | 2.00 | 98 | 93.1% | 94.2% | 249 | 151 [105, 198] | 1 | **HEALTHY** |
| `B0056` | `heldout_test` | 4 | 1.99 | 51 | 88.6% | 91.5% | 284 | 233 [170, >300] | 1 | **HEALTHY** |

## Flagged Maintenance Priority Queue

- **`B0006` (`ALREADY_EOL`)** — 24°C / 2.01A, Cycle 84, Pred SOH `75.3%` (±`3.8%`), RUL = 0 cycles.
- **`B0046` (`ALREADY_EOL`)** — 4°C / 1.01A, Cycle 34, Pred SOH `78.5%` (±`3.8%`), RUL = 0 cycles.
- **`B0047` (`ALREADY_EOL`)** — 4°C / 1.00A, Cycle 34, Pred SOH `77.9%` (±`3.8%`), RUL = 0 cycles.
- **`B0048` (`ALREADY_EOL`)** — 4°C / 1.00A, Cycle 34, Pred SOH `78.6%` (±`3.8%`), RUL = 0 cycles.
- **`B0005` (`CRITICAL`)** — 24°C / 2.01A, Cycle 84, Pred SOH `84.0%` (±`3.8%`), RUL = 24 cycles.
- **`B0007` (`CRITICAL`)** — 24°C / 1.99A, Cycle 84, Pred SOH `84.6%` (±`3.8%`), RUL = 28 cycles.
- **`B0018` (`CRITICAL`)** — 24°C / 2.01A, Cycle 66, Pred SOH `85.2%` (±`3.8%`), RUL = 28 cycles.
- **`B0034` (`WARNING`)** — 24°C / 4.03A, Cycle 98, Pred SOH `82.8%` (±`3.8%`), RUL = 37 cycles.
- **`B0030` (`WARNING`)** — 43°C / 4.02A, Cycle 20, Pred SOH `91.7%` (±`3.8%`), RUL = 52 cycles.
- **`B0032` (`WARNING`)** — 43°C / 3.99A, Cycle 20, Pred SOH `92.8%` (±`3.8%`), RUL = 55 cycles.
- **`B0055` (`WARNING`)** — 4°C / 1.99A, Cycle 51, Pred SOH `81.5%` (±`3.8%`), RUL = 55 cycles.
- **`B0029` (`WARNING`)** — 43°C / 4.02A, Cycle 20, Pred SOH `93.4%` (±`3.8%`), RUL = 59 cycles.
