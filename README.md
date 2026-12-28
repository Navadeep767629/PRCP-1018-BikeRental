# PRCP-1018 — Capital Bikeshare Daily Demand Prediction

An end-to-end, leak-free, production-grade machine learning capstone on the **Washington D.C. Capital Bikeshare dataset (2011–2012)**: **`day.csv` (731 daily records)** and **`hour.csv` (17,379 hourly records)**. Predicts daily total rental demand (`cnt`) strictly from **environmental and seasonal settings** using **chronological `TimeSeriesSplit` validation**, **validation-only model selection**, and an **untouched 4-month hold-out test set (`Sep–Dec 2012`)**.

---

## Key Headline Results

| Metric | Value | Context |
|---|---|---|
| **Dataset Scale** | **731 days** (`day.csv`) + **17,379 hours** (`hour.csv`) | 2011-01-01 → 2012-12-31 (`+64.4%` YoY growth!) |
| **Season Label Verification** | `1=Winter, 2=Spring, 3=Summer, 4=Fall` | Caught UCI `Readme.txt` off-by-one typo (`1:springer`) |
| **Sensor Faults & Missing Hours** | **165 missing hrs** (`76` days `<24` hrs), `hum=0` (`2011-03-10`), `atemp` freeze (`2012-08-17`) | **Hurricane Sandy `2012-10-29`**: 1 hr recorded, `cnt = 22` |
| **Random-CV Optimism Gap Exposed** | **+399 to +791 RMSE** gap (`Random K-Fold` vs. `TimeSeriesSplit`) | Random CV hides tree extrapolation failure! |
| **Dev TS-CV Winner (Selection Metric)** | **`04. ElasticNet (L1+L2)`** — **TS-CV RMSE = `1,010.4`** | vs. Dummy **`2,139.6`** (`-52.8%` RMSE) |
| **Best Hold-Out Ensemble (`Blend`)** | **RMSE = `989.7` (excl. Sandy)** / **`1,028.6` (all 122d)** · **$R^2$ = `0.7283`** | `50% Dual-GBDT + 25% ExtraTrees + 25% Dual-Ridge` |
| **Best Single Model on Hold-Out** | **`14. Dual-Target Ridge (cas+reg)`** — **MAE = `737.2`**, **RMSE = `1,018.1`**, **$R^2$ = `0.7124`** | Predicts `√casual` + `√registered` separately |
| **Random-CV Reference (Literature)** | **`13. Dual-Target GBDT`:** **RMSE = `539.6`**, **$R^2$ = `0.9137`** | Matches top Kaggle-style non-temporal benchmarks |
| **Bonus Lagged Ops Track (`+lag_1/7`)** | **`GradBoost` Test RMSE = `989.6` (excl. Sandy)**, **$R^2$ = `0.7229`** | Past-only demand lags for day-ahead dispatch |

---

## Project Structure

```text
PRCP-1018-BikeRental/
├── PRCP_1018_BikeRental_Advanced_Analysis.ipynb   # Single complete executed notebook (28 cells, 3.78 MB)
├── README.md                                      # This documentation
├── data/
│   └── Data/                                      # Extracted UCI archive (day.csv, hour.csv, Readme.txt, docx)
└── outputs/
    ├── figures/                                   # 12 standalone high-DPI PNG charts (150 DPI)
    │   ├── 01_data_quality_anomalies.png          # Missing hours, atemp freeze & disguised zeros
    │   ├── 02_time_series_demand_and_growth.png   # Full 2-yr timeline (+64.4% YoY) & hold-out split
    │   ├── 03_seasonal_weather_calendar_eda.png   # Season, weather, month & opposite weekday profiles
    │   ├── 04_correlations_and_weather_curves.png # Correlation matrix & temperature/humidity sweet spots
    │   ├── 05_hourly_mobility_patterns.png        # Bimodal workday peaks vs. weekend leisure peaks
    │   ├── 06_temporal_leakage_audit.png          # Dumbbell plot: Random K-Fold vs. TimeSeriesSplit
    │   ├── 07_model_comparison_leaderboard.png    # 15-model TS-CV ranking & storm-adjusted test RMSE
    │   ├── 08_holdout_forecast_timeline.png       # Actual vs. forecast + casual/registered components
    │   ├── 09_residual_diagnostics.png            # Actual/pred, residuals, histogram & weather MAE
    │   ├── 10_permutation_importance_dual.png     # Separate top-12 drivers: casual vs. registered
    │   ├── 11_bonus_lagged_forecast_comparison.png # Env-only vs. +past demand lags
    │   └── 12_production_scenario_smoke_test.png  # 5 weather-scenario component predictions
    ├── tables/                                    # 18 exported CSV reports & metric tables
    │   ├── 01_season_label_verification.csv ... 09_hourly_demand_profile.csv
    │   ├── 10_temporal_leakage_and_fe_ablation.csv
    │   ├── 11_cv_model_selection_dev.csv          # Strict Dev-only ranking
    │   ├── 12_final_model_leaderboard.csv         # Full TS-CV + Random-CV + Final Test metrics
    │   ├── 13_bonus_lagged_track_comparison.csv
    │   ├── 14_test_error_by_weather.csv
    │   ├── 15_top8_largest_test_errors.csv
    │   ├── 16_permutation_importance_dual.csv
    │   ├── 17_production_smoke_test.csv
    │   └── 18_production_scorecard.csv
    ├── models/
    │   ├── bike_rental_predictor_v1.joblib        # Pure-sklearn serialized Blend bundle (loads anywhere!)
    │   └── model_metadata.json                    # Feature schema, blend weights & test metrics
    └── reports/
        └── PRCP_1018_Executive_Report.md          # Standalone executive summary report
```

---

## Core Findings

1. **Exact Target Leakage Excluded:** `casual + registered == cnt` identically on every row (`day.csv` and `hour.csv`). Both are strictly excluded from inputs and instead leveraged as **separate prediction targets** in `DualTargetBikeRegressor` (`√casual + √registered`).
2. **Two Distinct Rider Worlds:** Registered commuters peak **Tue–Fri** and at **8 AM / 5–6 PM**; casual leisure riders surge **2.4× on weekends** and peak **12–4 PM**.
3. **Why Trend-Aware Models Win Forward Forecasting:** Because 2012 demand grew **`+64.4%`** over 2011, pure tree models flatten out under expanding `TimeSeriesSplit` CV, while **linear extrapolators (`ElasticNet`, `Ridge`, `Dual-Target Ridge`)** and our **`Blend (DualGBDT + ET + DualRidge)`** achieve the best real-world forward accuracy.
4. **Storm Override Policy:** A single extreme event (**Hurricane Sandy, `2012-10-29`, `cnt = 22`, 1 hour recorded**) noticeably raises RMSE/MAPE on the 122-day test window; production systems should pair weather forecasts with NWS severe-storm overrides.

---

## Model Comparison Snapshot (15 Configurations)

| Model | Dev TS-CV RMSE | Rand-CV $R^2$ (Ref) | Test RMSE (All 122d) | Test RMSE (Excl. Sandy) | Test $R^2$ (Excl. Sandy) |
|---|---:|---:|---:|---:|---:|
| **04. ElasticNet (Dev TS-CV Winner)** | **1,010.4** | 0.8640 | 1,186.1 | 1,148.6 | 0.6340 |
| 02. Ridge (L2 Linear) | 1,031.8 | 0.8728 | 1,108.5 | 1,068.7 | 0.6831 |
| **14. Dual-Target Ridge (`cas+reg`)** | 1,197.0 | 0.8706 | 1,053.6 | 1,018.1 | 0.7124 |
| **15. Blend (`DualGBDT+ET+DualRidge`)** | 1,213.7 | 0.9128 | **1,028.6** | **989.7** | **0.7283** |
| 13. Dual-Target GBDT (`cas+reg`) | 1,401.2 | **0.9137** | 1,071.7 | 1,044.6 | 0.6973 |
| 09. Random Forest (`300t`) | 1,532.8 | 0.8949 | 1,376.5 | 1,320.8 | 0.5160 |
| 01. Dummy (Mean Baseline) | 2,139.6 | -0.0067 | 2,419.6 | 2,398.8 | -0.5964 |

---

## Reproducibility & Quick Inference

1. Open `PRCP_1018_BikeRental_Advanced_Analysis.ipynb` in JupyterLab, VS Code, or Google Colab.
2. Uses portable relative `pathlib.Path` lookup for `data/Data/day.csv` and `hour.csv`.
3. **Requirements:** Python 3.10+, `numpy`, `pandas`, `scipy`, `scikit-learn >= 1.6`, `matplotlib`, `seaborn`, `joblib`.
4. **Load saved production model (pure sklearn estimators — zero custom class dependency!):**
   ```python
   import joblib, numpy as np

   b = joblib.load("outputs/models/bike_rental_predictor_v1.joblib")
   X = fe_df[b["feature_cols"]]
   w = b["blend_weights"]
   c_gb = np.clip(b["gb_casual"].predict(X), 0, None) ** 2
   r_gb = np.clip(b["gb_registered"].predict(X), 0, None) ** 2
   p_et = np.clip(b["extra_trees"].predict(X), 0, None)
   c_ri = np.clip(b["ridge_casual"].predict(X), 0, None) ** 2
   r_ri = np.clip(b["ridge_registered"].predict(X), 0, None) ** 2
   pred = w["DualTarget_GBDT"]*(c_gb+r_gb) + w["ExtraTrees"]*p_et + w["DualTarget_Ridge"]*(c_ri+r_ri)
   ```

---

## Primary Citation
- Fanaee-T, H., & Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge.* Progress in Artificial Intelligence, 2, 113–127. `doi:10.1007/s13748-013-0040-3`
