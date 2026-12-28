# PRCP-1018 — Capital Bikeshare Daily Demand Prediction: Executive Report

## 1. Dataset Overview & Forensic Audit
- **Files:** `day.csv` (**731 days × 16 cols**, `2011-01-01` → `2012-12-31`) & `hour.csv` (**17,379 hrs × 17 cols**).
- **Additivity Verified:** `casual + registered == cnt` (100% exact in both files) and `hour.groupby(dteday).cnt.sum() == day.cnt` (all 731 days).
- **Season Label Verification:** Confirmed `1 = Winter, 2 = Spring, 3 = Summer, 4 = Fall` (correcting the `Readme.txt` typo).
- **Sensor Faults & Missing Hours:** `0` NaNs, **but** `1` day with `hum = 0%` (`2011-03-10`), `atemp` frozen at `0.2424` (`2012-08-17`), `2,180` zero-windspeed hours, and **`165` missing hours** across `76` days (led by **Hurricane Sandy `2012-10-29`, 1 hr, `cnt = 22`**).
- **YoY Growth:** `2011` mean **`3,405.8`** → `2012` mean **`5,599.9`** bikes/day (**`+64.4%`** total; registered **`+67.9%`**, casual **`+50.4%`**).

## 2. Temporal Validation Audit (Dev Set: 609 Days)
```
                     Model  Random K-Fold RMSE (Optimistic)  TimeSeriesSplit RMSE (Realistic)  Temporal Optimism Gap (RMSE)
           Ridge (Raw Env)                       712.016649                       1111.473297                    399.456648
    RandomForest (Raw Env)                       608.799123                       1292.935057                    684.135934
       GradBoost (Raw Env)                       601.856490                       1204.021390                    602.164901
    Ridge (Engineered Env)                       641.573807                       1043.933712                    402.359905
GradBoost (Engineered Env)                       570.075062                       1361.421311                    791.346249
```

## 3. Final Model Comparison Leaderboard (Selected Strictly on Dev TS-CV; Test Untouched!)
```
                            Model  TS-CV RMSE (Primary)  Rand-CV RMSE (Ref)  Rand-CV R² (Ref)  Test RMSE (All 122d)  Test MAE (All 122d)  Test R² (All 122d)  Test RMSLE  Test RMSE (Excl Sandy)  Test MAE (Excl Sandy)  Test R² (Excl Sandy)
           04. ElasticNet (L1+L2)           1010.421602          671.663929          0.863965           1186.130599           941.614801            0.633628    0.576459             1148.550757             920.740287              0.634016
            02. Ridge (L2 Linear)           1031.769680          649.727962          0.872811           1108.479989           837.754780            0.680027    0.563698             1068.687185             816.395510              0.683143
            03. Lasso (L1 Linear)           1103.818608          669.028200          0.864998           1164.388862           888.046296            0.646936    0.576608             1125.349307             866.552097              0.648653
  14. Dual-Target Ridge (cas+reg)           1196.990756          653.993290          0.870594           1053.559547           757.117307            0.710949    0.555239             1018.069527             737.231889              0.712448
15. Blend (DualGBDT+ET+DualRidge)           1213.722455          541.513840          0.912833           1028.600754           883.617448            0.724482    0.532905              989.667564             864.056230              0.728268
    11. Gradient Boosting (Tuned)           1350.778331          565.188372          0.905173           1175.815212          1038.632201            0.639973    0.519799             1155.769590            1025.291193              0.629401
   13. Dual-Target GBDT (cas+reg)           1401.244604          539.597959          0.913656           1071.711026           928.721465            0.700903    0.512871             1044.617904             912.895446              0.697255
           10. Extra Trees (300t)           1452.925554          588.801085          0.897203           1233.669461          1092.248689            0.603672    0.573661             1179.864501            1066.965561              0.613788
          07. KNN (k=7, Distance)           1456.051793          736.582274          0.838145           1726.060886          1447.734927            0.224165    0.582304             1721.889942            1441.745787              0.177430
         12. HistGradientBoosting           1495.855819          580.680030          0.899694           1313.605050          1113.267500            0.550648    0.568499             1272.747416            1090.985011              0.550586
         09. Random Forest (300t)           1532.823522          595.749373          0.894918           1376.514983          1193.416530            0.506578    0.593379             1320.841960            1166.259327              0.515980
             06. SVR (RBF, C=500)           1730.319194          656.341726          0.872502           1233.850657          1074.964134            0.603556    0.563177             1205.242127            1057.758561              0.596995
          08. Decision Tree (d=6)           1827.012242          748.308868          0.833514           1461.296834          1246.503726            0.443924    0.597475             1418.911497            1222.823591              0.441436
      05. HuberRegressor (Robust)           1987.226625         1638.157277          0.201916           2307.925318          2051.586678           -0.387077    0.698040             2286.418579            2034.184776             -0.450352
        01. Dummy (Mean Baseline)           2139.559133         1839.168099         -0.006651           2419.636454          2122.281717           -0.524604    0.719408             2398.763716            2104.734723             -0.596382
```

## 4. Production Recommendation
- **Selected Champion (Dev TS-CV):** **`04. ElasticNet (L1+L2)`**
  - **Dev TS-CV RMSE:** **`1010.4`** (vs. Dummy **`2139.6`**)
  - **Untouched Test (All 122 days incl. Hurricane Sandy):** RMSE = **`1186.1`**, MAE = **`941.6`**, R² = **`0.6336`**
  - **Untouched Test (Excl. Hurricane Sandy, 121 normal days):** RMSE = **`1148.6`**, MAE = **`920.7`**, R² = **`0.6340`**
- **Inference Latency:** `80.74 ms` per daily scenario | Serialized bundle: `outputs/models/bike_rental_predictor_v1.joblib`.

## 5. Bonus Operational Track (Past-Only Lags: `lag_1`, `lag_7`, `roll_7`)
```
                      Forecast Track  Test RMSE (All 122d)  Test MAE (All 122d)  Test R² (All 122d)  Test RMSE (Excl Sandy)
    Env+Seasonal ONLY (Primary Task)           1186.130599           941.614801            0.633628             1148.550757
+ Past Demand Lags (Bonus Ops Track)           1031.477410           888.649164            0.722938              989.570721
```

## 6. Top Drivers (Dual-Target Permutation Importance)
```
        Feature  Casual_Importance  Registered_Importance  Combined_Importance
      yr_x_temp           2.119868               6.732958             4.426413
     workingday           4.653582               1.499776             3.076679
        doy_cos           3.266673               0.691209             1.978941
           temp           1.660370               1.423815             1.542093
            hum           1.085045               1.462204             1.273625
        temp_sq           0.992828               0.771440             0.882134
      windspeed           0.985072               0.669551             0.827312
     discomfort           0.916608               0.512751             0.714679
        doy_sin           0.586606               0.769318             0.677962
yr_x_workingday           0.026729               1.178354             0.602541
```

## 7. Production Smoke Test (5 Weather Scenarios)
```
                      Scenario  Pred_Casual  Pred_Registered  Pred_Total_cnt
Winter Freezing Workday (Rain)           16             1061            1337
          Spring Sunny Weekend         2740             4661            7482
      Summer Hot Muggy Workday          610             4713            5875
  Fall Ideal Clear Commute Day          948             6931            7866
       Fall Heavy Rain Holiday          267              748            1508
```
