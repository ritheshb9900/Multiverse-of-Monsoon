# PHASE 3 BASELINE FORECASTING MODELS REPORT
## Multiverse of Monsoon — Track 2: Earth-System Modelling
**Personal Project — AI-Powered Climate Digital Twin of India**  
**Date**: 2026-11-26 21:48 IST  

---

### 1. Executive Summary

Phase 3 is complete. Three official baseline forecasting models have been implemented from scratch, verified with automated unit tests, and rigorously benchmarked across 719 sliding 10-day windows on the Validation Split (2019–2020) and 353 sliding 10-day windows on the Test Split (2021). All evaluations used real historical observations and official competition scoring functions from `monsoon_r1.scoring`.

The baselines established:
1. **Persistence Baseline**: Strongest at Day 1 ($\text{RMSE} \approx 34.55$ on Val), but degrades rapidly by Day 10 ($\text{RMSE} \approx 66.75$).
2. **Official 15-Day Climatology Baseline**: Superior at longer leads (Day 4–10, $\text{RMSE} \approx 48.02$ constant), establishing the long-range reference target.
3. **Linear Autoregressive Baseline**: Beats both Persistence and Climatology at Day 1 ($\text{RMSE} = 31.0253$, a 10.2% improvement over Persistence), demonstrates numerically stable 10-day rollouts without NaN/Inf explosion, and runs in $< 0.70\text{ ms}$ on CPU.

---

### 2. Baseline Implementations and Architectures

| Baseline Model | Implementation Source | Operational Mechanics | Parameters / Weights | Latency (p50) |
| :--- | :--- | :--- | :--- | :---: |
| **Persistence** | `src/baselines.py` (`PersistenceBaseline`) | Repeats Day $t$ observation $X_{t+k} = X_t$ for $k=1 \dots 10$. | 0 parameters | $0.09\text{ ms}$ |
| **Climatology** | `src/baselines.py` (`ClimatologyBaseline`) | Queries `artifacts/climatology.npy` for the calendar day of year $t+k$ (leap-year 2000 circular index). | $(366, 6, 32, 36)$ array ($9.65\text{ MB}$) | $0.10\text{ ms}$ |
| **Linear AR** | `src/baselines.py` (`LinearARBaseline`) | Pointwise Ridge regression predicting residual tendency $\Delta Z_{t+1} = Z_{t+1} - Z_t$ from 22 input channels. | $(23, 6)$ matrix stored in `artifacts/linear_ar_weights.npz` | $0.64\text{ ms}$ |

---

### 3. Empirical Evaluation Results (Real Observations)

Evaluated with `scripts/evaluate_baselines.py` over all valid 13-day evaluation windows ($3\text{ input days} + 10\text{ target days}$):

#### 3.1 Validation Split (2019–2020, 719 Windows)

| Metric | Persistence Baseline | Climatology Baseline | Linear AR Baseline | Best Reference |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Mean RMSE** | $59.5565$ | **$48.0187$** | $50.9331$ | **Climatology** |
| • $t_{2m}$ Temperature (K) | $1.9891$ | **$1.6767$** | $1.8440$ | Climatology |
| • $tp$ Total Precipitation (mm/day) | $8.9477$ | **$6.6615$** | $6.9171$ | Climatology |
| • $u_{10}$ Zonal Wind (m/s) | $1.9443$ | **$1.6130$** | $1.7517$ | Climatology |
| • $v_{10}$ Meridional Wind (m/s) | $1.8768$ | **$1.4479$** | $1.6524$ | Climatology |
| • $msl$ Mean Sea Level Pressure (Pa) | $335.36$ | **$270.69$** | $286.89$ | Climatology |
| • $tcwv$ Total Column Water Vapour ($\text{kg/m}^2$) | $7.2177$ | **$6.0251$** | $6.5440$ | Climatology |
| **Day 1 Mean RMSE** | $34.5497$ | $48.0584$ | **$31.0253$** | **Linear AR (-10.2%)** |
| **Day 4 Mean RMSE** | $59.1331$ | **$47.9783$** | $50.7202$ | Climatology |
| **Day 8 Mean RMSE** | $65.4012$ | **$48.0553$** | $55.4289$ | Climatology |
| **Day 10 Mean RMSE** | $66.7483$ | **$48.0834$** | $57.0359$ | Climatology |
| **Heavy-Rain CSI ($\ge 10\text{ mm/day}$)** | $0.2428$ | **$0.2955$** | $0.1880$ | Climatology |
| **Day-8 Anti-Blur Points (max 10)** | $8.33$ | **$10.00$** | $9.02$ | Climatology |
| **Inference Latency (p50 / rollout)** | **$0.09\text{ ms}$** | $0.10\text{ ms}$ | $0.64\text{ ms}$ | Persistence |
| **Validity Gate Errors** | **0** | **0** | **0** | All Passed |

---

#### 3.2 Test Split (2021 Held-Out, 353 Windows)

| Metric | Persistence Baseline | Climatology Baseline | Linear AR Baseline | Best Reference |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Mean RMSE** | $62.8326$ | **$49.2022$** | $52.5110$ | **Climatology** |
| • $t_{2m}$ Temperature (K) | $1.9822$ | **$1.7111$** | $1.8326$ | Climatology |
| • $tp$ Total Precipitation (mm/day) | $9.0070$ | **$6.6994$** | $6.8945$ | Climatology |
| • $u_{10}$ Zonal Wind (m/s) | $2.0998$ | **$1.6325$** | $1.8565$ | Climatology |
| • $v_{10}$ Meridional Wind (m/s) | $1.8786$ | **$1.4352$** | $1.6402$ | Climatology |
| • $msl$ Mean Sea Level Pressure (Pa) | $354.43$ | **$277.26$** | $296.01$ | Climatology |
| • $tcwv$ Total Column Water Vapour ($\text{kg/m}^2$) | $7.5930$ | **$6.4741$** | $6.8328$ | Climatology |
| **Day 1 Mean RMSE** | $35.9918$ | $49.4064$ | **$32.4302$** | **Linear AR (-9.9%)** |
| **Day 4 Mean RMSE** | $62.7284$ | **$49.2999$** | $53.1079$ | Climatology |
| **Day 8 Mean RMSE** | $68.6558$ | **$48.9125$** | $56.3060$ | Climatology |
| **Day 10 Mean RMSE** | $69.5338$ | **$49.2543$** | $57.4504$ | Climatology |
| **Heavy-Rain CSI ($\ge 10\text{ mm/day}$)** | $0.2288$ | **$0.2694$** | $0.1694$ | Climatology |
| **Day-8 Anti-Blur Points (max 10)** | $8.33$ | **$10.00$** | $9.32$ | Climatology |
| **Inference Latency (p50 / rollout)** | **$0.09\text{ ms}$** | $0.12\text{ ms}$ | $0.72\text{ ms}$ | Persistence |
| **Validity Gate Errors** | **0** | **0** | **0** | All Passed |

---

### 4. Phase 3 Gate Verification Checklist

| Gate Requirement | Status | Verification Evidence |
| :--- | :---: | :--- |
| **1. All three baselines implemented** | **PASS** | `PersistenceBaseline`, `ClimatologyBaseline`, `LinearARBaseline` in `src/baselines.py`. |
| **2. Baseline unit tests pass** | **PASS** | `tests/test_baselines.py` (3/3 tests pass in 0.69s). |
| **3. Real data evaluation produced** | **PASS** | Evaluated on 719 Val windows and 353 Test windows from `india_climate_train.nc`. |
| **4. Reproducible metrics saved** | **PASS** | `artifacts/baseline_metrics.json` and `artifacts/linear_ar_weights.npz` saved. |
| **5. Official scoring implementation checked** | **PASS** | `monsoon_r1.scoring` functions (`rmse_lat`, `csi`, `validity`, `variance_ratio`) used directly. |
| **6. Zero split boundary leakage** | **PASS** | Train (2005-2018), Val (2019-2020), Test (2021) strictly isolated. |
| **7. Validity check on all outputs** | **PASS** | Zero NaNs, zero negative rain, all temperatures in $[233.15, 333.15]\text{ K}$. |

**GATE STATUS: PASSED.** Proceeding to Phase 4 (Custom Deep-Learning Model).
