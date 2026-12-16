
# ReStock AI — Baseline Results (T9)

## Method

The T9 baseline predicts daily sales using the existing
`lag_7` feature from `features_v1.parquet`.

Prediction = sales of the same store and item 7 days earlier.

The baseline does not train a model or recompute `lag_7`.

## Chronological Split

| Period | Dates | Rows |
|---|---|---:|
| Fit | 2015-08-01 to 2017-03-05 | 1,521,769 |
| Validation | 2017-03-06 to 2017-04-30 | 145,005 |
| Test | 2017-05-01 to 2017-07-31 | 232,489 |

The fit count excludes 1,269 rows flagged
`fill_after_last_train`.

The existing `TRAIN_END` remains 2017-04-30.
No random splitting is used.

## Scoring Rules

- Missing `lag_7` rows are excluded from scoring.
- Rows flagged `fill_after_last_train` are excluded from
  fitting and validation scoring.
- Validation and test are evaluated separately.
- MAE = mean(abs(target - prediction)).
- WAPE (%) = 100 * sum(abs(target - prediction)) / sum(target).
- WAPE is undefined when the sum of targets is zero.
- Metrics are calculated on eligible rows only.

## Excluded Rows

| Check | Validation | Test |
|---|---:|---:|
| Total rows | 145,005 | 232,489 |
| Missing lag_7 | 47 | 162 |
| Flagged rows | 2,559 | 0 |
| Unique excluded rows | 2,594 | 162 |
| Scored rows | 142,411 | 232,327 |

In validation, 12 rows satisfy both exclusion conditions
and are counted only once.

## Family Unit Handling

The following families are classified as kg:
- POULTRY
- MEATS
- PRODUCE

The following families are classified as mixed:
- PREPARED FOODS
- FROZEN FOODS

All other included families are classified as count.

Overall MAE and WAPE are calculated only on count-family
rows to avoid combining incompatible sales units.

Per-family MAE and WAPE are reported separately for all
eligible families.

## Official Stage B Baseline Results

| Metric | Validation | Test |
|---|---:|---:|
| All eligible rows | 142,411 | 232,327 |
| Count-family rows | 101,562 | 165,512 |
| Kg/mixed rows excluded from overall | 40,849 | 66,815 |
| Count-family MAE | 14.512524 | 14.452076 |
| Count-family WAPE (%) | 59.237007 | 59.087923 |

These are the official Stage B results on the current
`features_v1.parquet`, replacing provisional Stage A numbers.

Full per-family metrics are stored in
`baseline_metrics_v1.csv` in the shared outputs folder.


### Validation — Per-Family Metrics

| family | unit_type | rows | MAE | WAPE_percent |
|---|---|---:|---:|---:|
| BEVERAGES | count | 36693 | 17.4447 | 61.8312 |
| BREAD/BAKERY | count | 5109 | 8.2331 | 36.8754 |
| CLEANING | count | 5612 | 10.9077 | 68.2643 |
| DAIRY | count | 4025 | 8.1391 | 52.8132 |
| DELI | count | 3302 | 9.7726 | 49.1396 |
| EGGS | count | 1792 | 24.5848 | 47.8844 |
| FROZEN FOODS | mixed | 921 | 13.6280 | 50.4483 |
| GROCERY I | count | 39211 | 14.4701 | 59.8505 |
| HOME CARE | count | 2013 | 9.3532 | 67.0967 |
| LIQUOR,WINE,BEER | count | 1342 | 10.5298 | 88.3077 |
| MEATS | kg | 1733 | 20.0734 | 35.7436 |
| PERSONAL CARE | count | 2463 | 8.5733 | 56.4146 |
| POULTRY | kg | 5883 | 11.6885 | 58.0042 |
| PREPARED FOODS | mixed | 671 | 8.0537 | 44.0891 |
| PRODUCE | kg | 31641 | 11.9332 | 37.3120 |
| **COUNT_OVERALL** | **count** | **101562** | **14.5125** | **59.2370** |

### Test — Per-Family Metrics

| family | unit_type | rows | MAE | WAPE_percent |
|---|---|---:|---:|---:|
| BEVERAGES | count | 57902 | 16.8598 | 60.5068 |
| BREAD/BAKERY | count | 8514 | 8.5305 | 36.8992 |
| CLEANING | count | 9248 | 16.4462 | 82.3925 |
| DAIRY | count | 6543 | 7.5096 | 47.0768 |
| DELI | count | 5440 | 10.1096 | 49.1571 |
| EGGS | count | 2943 | 23.6884 | 44.9995 |
| FROZEN FOODS | mixed | 1793 | 11.4740 | 50.9477 |
| GROCERY I | count | 65388 | 14.1770 | 59.7214 |
| HOME CARE | count | 3311 | 7.7825 | 70.5219 |
| LIQUOR,WINE,BEER | count | 2176 | 10.8828 | 85.2970 |
| MEATS | kg | 2850 | 19.2873 | 32.2288 |
| PERSONAL CARE | count | 4047 | 10.0702 | 62.0541 |
| POULTRY | kg | 9948 | 12.2753 | 57.3374 |
| PRODUCE | kg | 52224 | 11.2951 | 34.8522 |
| **COUNT_OVERALL** | **count** | **165512** | **14.4521** | **59.0879** |



PREPARED FOODS has no scored rows in the test period (2017-05-01 to 2017-07-31) because there are no PREPARED FOODS records in the test dataset, rather than rows being excluded due to missing `lag_7` or `fill_after_last_train`.

The baseline WAPE of approximately 59% is the benchmark that later models must beat. Sales are skewed and intermittent, making the same-day-last-week forecast a weak predictor.


## Outputs

The following files are generated in the shared Drive
outputs directory configured in `src/config.py`:

- `baseline_predictions_v1.parquet`
  - 374,738 rows
  - Columns: date, store_nbr, item_nbr, prediction, target
  - No missing values in these columns

- `baseline_metrics_v1.csv`
  - 31 rows
  - Columns: period, family, unit_type, rows, MAE,
    WAPE_percent
  - Includes COUNT_OVERALL for validation and test
  - No missing values

Output files are not committed to GitHub.

The baseline refuses to overwrite existing metrics without
`--overwrite`. Existing predictions are verified against
the current calculation before metrics are saved.

## Limitations

The existing T8 feature-generation process may allow
some flagged, future-dependent filled rows to influence
later lag features. T9 excludes flagged rows from fitting
and validation scoring but does not rebuild T8 features.

The existing upstream item-selection process also uses
data through 2017-04-30, beyond the updated fit cutoff.
This potential selection bias is not corrected by T9.

These limitations should be considered when interpreting
the baseline and comparing later models.


# T10 LightGBM point forecast

One global LightGBM model predicts next-day sales per store-item. It uses the T9 chronological split and shared scoring in `src/evaluate.py`. Scoring excludes missing `lag_7` and rows flagged `fill_after_last_train`. There were 142,411 scored validation rows and 232,327 scored test rows. The count-family headline combines only count units. The baseline per-family values below are shown at the precision recorded in the T9 tables.

LightGBM reduced count-family WAPE from 59.237007% to 40.991724% on validation (18.245283 percentage points) and from 59.087923% to 41.661813% on test (17.426110 points). MAE also improved on both splits. PREPARED FOODS had no test rows.

## Validation comparison

| Family | Unit | Rows | Baseline MAE | LightGBM MAE | Baseline WAPE (%) | LightGBM WAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| BEVERAGES | count | 36,693 | 17.4447 | 12.451954 | 61.8312 | 44.134950 |
| BREAD/BAKERY | count | 5,109 | 8.2331 | 5.971926 | 36.8754 | 26.747702 |
| CLEANING | count | 5,612 | 10.9077 | 7.512373 | 68.2643 | 47.015166 |
| DAIRY | count | 4,025 | 8.1391 | 5.750241 | 52.8132 | 37.312139 |
| DELI | count | 3,302 | 9.7726 | 7.038593 | 49.1396 | 35.392326 |
| EGGS | count | 1,792 | 24.5848 | 21.912950 | 47.8844 | 42.680296 |
| FROZEN FOODS | mixed | 921 | 13.6280 | 11.119071 | 50.4483 | 41.160723 |
| GROCERY I | count | 39,211 | 14.4701 | 9.389145 | 59.8505 | 38.834921 |
| HOME CARE | count | 2,013 | 9.3532 | 6.263100 | 67.0967 | 44.929333 |
| LIQUOR,WINE,BEER | count | 1,342 | 10.5298 | 7.549852 | 88.3077 | 63.316470 |
| MEATS | kg | 1,733 | 20.0734 | 13.970152 | 35.7436 | 24.875852 |
| PERSONAL CARE | count | 2,463 | 8.5733 | 5.613162 | 56.4146 | 36.936197 |
| POULTRY | kg | 5,883 | 11.6885 | 8.937243 | 58.0042 | 44.351155 |
| PREPARED FOODS | mixed | 671 | 8.0537 | 6.008789 | 44.0891 | 32.894654 |
| PRODUCE | kg | 31,641 | 11.9332 | 8.751906 | 37.3120 | 27.364887 |
| COUNT_OVERALL | count | 101,562 | 14.512524 | 10.042597 | 59.237007 | 40.991724 |

## Test comparison

| Family | Unit | Rows | Baseline MAE | LightGBM MAE | Baseline WAPE (%) | LightGBM WAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| BEVERAGES | count | 57,902 | 16.8598 | 12.142082 | 60.5068 | 43.575731 |
| BREAD/BAKERY | count | 8,514 | 8.5305 | 6.391695 | 36.8992 | 27.647521 |
| CLEANING | count | 9,248 | 16.4462 | 12.059610 | 82.3925 | 60.416623 |
| DAIRY | count | 6,543 | 7.5096 | 5.675060 | 47.0768 | 35.576512 |
| DELI | count | 5,440 | 10.1096 | 7.363152 | 49.1571 | 35.802880 |
| EGGS | count | 2,943 | 23.6884 | 21.821530 | 44.9995 | 41.453075 |
| FROZEN FOODS | mixed | 1,793 | 11.4740 | 10.580208 | 50.9477 | 46.979062 |
| GROCERY I | count | 65,388 | 14.1770 | 9.425873 | 59.7214 | 39.707140 |
| HOME CARE | count | 3,311 | 7.7825 | 5.224678 | 70.5219 | 47.343689 |
| LIQUOR,WINE,BEER | count | 2,176 | 10.8828 | 7.507576 | 85.2970 | 58.842654 |
| MEATS | kg | 2,850 | 19.2873 | 14.771947 | 32.2288 | 24.683701 |
| PERSONAL CARE | count | 4,047 | 10.0702 | 6.466559 | 62.0541 | 39.847986 |
| POULTRY | kg | 9,948 | 12.2753 | 9.563379 | 57.3374 | 44.670060 |
| PRODUCE | kg | 52,224 | 11.2951 | 8.770908 | 34.8522 | 27.063646 |
| COUNT_OVERALL | count | 165,512 | 14.452076 | 10.189894 | 59.087923 | 41.661813 |

The pre-model test check matched eligible rows per family with the T9 metrics. Baseline test WAPE spot checks matched the T9 results to four decimals for BEVERAGES (60.5068%), GROCERY I (59.7214%) and CLEANING (82.3925%). The baseline rerun through the shared scorer reproduced the stored metrics and all 374,738 predictions.

## Step 0a leakage audit of src/features.py

Feature list by Zahraa, verdicts by Fatima. The table covers every feature built with groupby, merge or rolling over dates.

| Feature | Operation | Uses future dates? | Verdict |
|---|---|---|---|
| hol_national_dayoff, hol_national_shopping | groupby date + merge on date | No, the holiday calendar is known in advance | Safe |
| hol_local | merge on store city and date | No, known in advance | Safe |
| lag_1, lag_7, lag_14 | merge on date shifted forward by k days | No, past days only | Safe |
| roll_mean_7, roll_mean_28 | groupby store-item + rolling, closed="left" | No, today and later excluded | Safe |
| fill_after_last_train | groupby max date + merge | Yes, built from sales after TRAIN_END | Not a feature, used only to drop rows from fit |

No feature was found unsafe, so work continued without escalation.


## Features, tuning and final refit

The feature audit kept lag and rolling inputs based on earlier dates. T8's flagged zero-filled rows can still contribute to later lags and rolling means. The input excludes `item_nbr` for cold-start and overfitting reasons. The audit also excluded `unit_sales` and `target` because they contain the answer, `is_filled` and `is_return` because they reveal it, and `fill_after_last_train` because it uses sales after TRAIN_END and is only used as a filter. Calendar columns represent `date`.

With the starting settings, set A had validation count-family WAPE of 42.208500% and set B had 41.097179%. Set B adds categorical `store_nbr` to the 17 features in set A. Config 5 achieved the lowest WAPE within the five-minute limit (40.991724% in 4.69 minutes, including prediction). Config 2 reached 40.819590% in 5.84 minutes. The six configurations took 19.4 minutes in total. Configs 1, 2 and 5 hit their tree caps, and config 6 stopped at 335 trees. The final fit-only run reached the 1,500-tree cap while still improving.

Config 5 used `regression_l1`, learning rate 0.10, 31 leaves, 100 minimum child samples, feature and bagging fractions of 0.8, bagging frequency 1 and seed 42. The fit-only run used 50-round early stopping and supplied the validation forecasts and the tree count. The final model refit once with 1,500 trees on fit plus validation, excluding flagged rows, and produced the test forecasts. Predictions were clipped at zero. Validation was used for early stopping and for choosing the configuration, so validation results are slightly optimistic. The single test run is the honest check.

With set B and the starting settings, validation WAPE was 41.097179% with missing `onpromotion` mapped to 0 and 40.157152% with NaN kept, a gain of 0.940027 percentage points from retaining leaked information. All 159,307 missing promotion values corresponded to zero-filled rows with target 0. The final model maps NaN to 0 consistently.

Item selection and EDA used data through 2017-04-30, so validation overlaps those upstream activities.

Every regression_l1 run hit its tree cap without early stopping, so the model was still improving. More or larger trees would likely lower WAPE further, but the issue's limits (6 configs, one fit under 5 minutes, tuning under 30 minutes) stopped tuning. Config 2 (2,000 trees) was already 0.17 points better than config 5. A follow-up with a longer fit is suggested if Raghad allows it.

## Top 10 gain importances (refit model)

| Feature | Gain (rounded) |
|---|---:|
| roll_mean_28 | 7,672,963 |
| roll_mean_7 | 5,989,304 |
| family | 1,582,384 |
| store_nbr | 1,166,348 |
| class | 842,909 |
| lag_14 | 672,703 |
| lag_1 | 612,456 |
| week_of_year | 392,449 |
| lag_7 | 346,982 |
| weekday | 332,338 |

## Errors by store and item, validation vs test

Count families only. Test count-family WAPE was 0.670089 points higher than validation. Store 39 shows the largest change: its WAPE rose from 44.39% to 55.16% (+10.77 points), and it has the largest test absolute error of all stores. Store 40 rose by 2.92 points; the other ten stores changed by less than 4 points, and seven of them were lower on test. Items need at least 100 scored rows in both periods so that small items do not distort the ranking; 159 count-family items qualify. Absolute errors are not comparable across periods because test covers 92 days and validation 56; compare WAPE instead.

### Stores

| Store | Validation rows | Test rows | Validation WAPE (%) | Test WAPE (%) | Change (points) | Test absolute error (units) |
|---:|---:|---:|---:|---:|---:|---:|
| 39 | 8,857 | 14,355 | 44.39 | 55.16 | +10.77 | 236,839.20 |
| 40 | 8,579 | 13,912 | 45.47 | 48.39 | +2.92 | 192,635.29 |
| 44 | 8,224 | 13,462 | 31.85 | 29.95 | -1.89 | 171,431.40 |
| 11 | 8,668 | 14,146 | 37.22 | 38.00 | +0.79 | 164,587.28 |
| 28 | 8,621 | 14,135 | 44.11 | 42.07 | -2.04 | 143,560.18 |
| 17 | 8,422 | 13,713 | 45.61 | 42.06 | -3.55 | 133,660.86 |
| 31 | 8,704 | 14,155 | 40.96 | 41.29 | +0.34 | 121,804.72 |
| 50 | 8,138 | 13,253 | 36.43 | 36.26 | -0.17 | 111,593.70 |
| 36 | 8,676 | 14,241 | 47.39 | 46.15 | -1.24 | 110,046.44 |
| 24 | 8,202 | 13,402 | 38.57 | 40.12 | +1.55 | 103,060.31 |
| 33 | 8,459 | 13,692 | 53.32 | 49.94 | -3.38 | 102,614.38 |
| 27 | 8,012 | 13,046 | 37.81 | 37.49 | -0.31 | 94,716.02 |

### Items with the highest test WAPE (≥100 scored rows in both periods)

| Item | Validation rows | Test rows | Validation WAPE (%) | Test WAPE (%) | Change (points) | Test absolute error (units) |
|---:|---:|---:|---:|---:|---:|---:|
| 264299 | 631 | 1,104 | 59.45 | 89.10 | +29.65 | 38,386.91 |
| 812751 | 670 | 1,075 | 82.23 | 81.05 | -1.18 | 6,833.11 |
| 1157329 | 669 | 1,104 | 63.07 | 77.61 | +14.54 | 59,476.97 |
| 839363 | 672 | 1,100 | 39.89 | 74.40 | +34.51 | 33,453.94 |
| 1114566 | 671 | 1,099 | 73.33 | 72.95 | -0.38 | 11,303.17 |
| 1309297 | 612 | 928 | 57.02 | 72.80 | +15.78 | 10,682.29 |
| 269029 | 672 | 432 | 51.97 | 71.59 | +19.62 | 3,459.98 |
| 1037857 | 668 | 1,089 | 67.37 | 71.27 | +3.89 | 15,879.83 |
| 1047772 | 668 | 1,102 | 83.76 | 68.74 | -15.02 | 7,239.53 |
| 1958181 | 672 | 1,104 | 57.62 | 66.50 | +8.88 | 28,688.66 |

The largest WAPE increases from validation to test are items 839363 (+34.51), 264299 (+29.65), 164647 (+24.87), 1463787 (+24.14) and 841842 (+21.91). Item 1157329 has the largest test absolute error among these items (59,476.97 units). Some items, such as 812751 and 1114566, were already hard on validation, while others, such as 839363, became much harder on test.

---

## T17 XGBoost point forecast — Stage 2: Hyperparameter tuning

Owner: Nour. Stage 1 implementation: Leen. Reviewer: Zahraa.

### Methodology

XGBoost 3.4.1 was evaluated using the existing implementation in `src/xgb.py`, feature set B from `src/lgbm.py`, and shared scoring from `src/evaluate.py`.

- Objective: `reg:absoluteerror`.
- Tree method: `hist`.
- Device: CUDA (NVIDIA Tesla T4).
- Random seed: 42.
- Categorical features: store_nbr, family and class.
- Shared categories: 12 stores, 15 families and 79 classes.
- Missing onpromotion values mapped to 0.
- Predictions clipped at 0.
- Maximum trees: 1,500.
- Early stopping patience: 50 rounds.
- Maximum configurations: 6.
- Fit budget: approximately 5 minutes per configuration.
- Total tuning budget: 30 minutes.
- Selection metric: validation count-family WAPE.

### Data and eligibility

| Period | Date range | Rows |
|---|---|---:|
| Fit | 2015-08-01 to 2017-03-05 | 1,521,769 |
| Validation before scoring filters | 2017-03-06 to 2017-04-30 | 145,005 |
| Eligible validation | 2017-03-06 to 2017-04-30 | 142,411 |
| Validation count-family | 2017-03-06 to 2017-04-30 | 101,562 |

No flagged fill_after_last_train rows were used for fitting. The test period was excluded from Stage 2.

### Hyperparameter configurations

A dash indicates that the XGBoost default was used.

| Setting | max_depth | learning_rate | min_child_weight | subsample | colsample_bytree |
|---|---:|---:|---:|---:|---:|
| S1 | 6 | 0.10 | - | - | - |
| S2 | 8 | 0.10 | - | - | - |
| S3 | 8 | 0.10 | 100 | - | - |
| S4 | 10 | 0.10 | 100 | - | - |
| S5 | 8 | 0.05 | - | - | - |
| S6 | 8 | 0.10 | - | 0.8 | 0.8 |

### Validation tuning results

| Setting | Parameters | Best trees | Actual trees trained | Count-family MAE | Count-family WAPE (%) | Fit seconds | Early stopping before 1,500 | Status |
|---|---|---:|---:|---:|---:|---:|---|---|
| S1 | depth=6, lr=0.1 | 1,179 | 1,229 | 10.010892 | 40.862309 | 15.697 | Yes | Completed |
| S2 | depth=8, lr=0.1 | 880 | 930 | 10.002782 | 40.829209 | 17.398 | Yes | Completed |
| S3 | depth=8, lr=0.1, min_child_weight=100 | 1,142 | 1,192 | 10.026958 | 40.927888 | 20.108 | Yes | Completed |
| S4 | depth=10, lr=0.1, min_child_weight=100 | 625 | 675 | 10.004057 | 40.834414 | 15.387 | Yes | Completed |
| S5 | depth=8, lr=0.05 | 914 | 964 | 10.007157 | 40.847064 | 18.234 | Yes | Completed |
| **S6** | **depth=8, lr=0.1, subsample=0.8, colsample_bytree=0.8** | **582** | **632** | **9.976213** | **40.720759** | **14.736** | **Yes** | **Selected** |

All six configurations completed successfully. Total fit time was 101.560 seconds, and total experiment time including scoring was 106.607 seconds.

All six configurations stopped early before reaching the 1,500-tree cap, as verified from the original training logs. The best tree count equals `best_iteration + 1`, while the actual number of trees trained includes the additional 50 rounds of early stopping patience. Early stopping monitored MAE across all eligible validation rows, whereas configuration selection used validation count-family WAPE. No configurations failed or exceeded the allocated time budget.

S6 was selected exclusively on validation count-family WAPE. It also achieved the lowest count-family MAE and required the fewest trees among the six configurations.

### Selected configuration: per-family validation results

| Family | Unit type | Rows | MAE | WAPE (%) |
|---|---|---:|---:|---:|
| BEVERAGES | count | 36,693 | 12.357477 | 43.800083 |
| BREAD/BAKERY | count | 5,109 | 5.870534 | 26.293578 |
| CLEANING | count | 5,612 | 7.474205 | 46.776291 |
| DAIRY | count | 4,025 | 5.678608 | 36.847328 |
| DELI | count | 3,302 | 6.944987 | 34.921646 |
| EGGS | count | 1,792 | 21.517582 | 41.910229 |
| FROZEN FOODS | mixed | 921 | 10.339898 | 38.276371 |
| GROCERY I | count | 39,211 | 9.355708 | 38.696619 |
| HOME CARE | count | 2,013 | 6.289461 | 45.118440 |
| LIQUOR,WINE,BEER | count | 1,342 | 7.626776 | 63.961590 |
| MEATS | kg | 1,733 | 13.632372 | 24.274387 |
| PERSONAL CARE | count | 2,463 | 5.579672 | 36.715824 |
| POULTRY | kg | 5,883 | 8.809507 | 43.717262 |
| PREPARED FOODS | mixed | 671 | 5.724781 | 31.339873 |
| PRODUCE | kg | 31,641 | 8.634483 | 26.997735 |
| **COUNT_OVERALL** | **count** | **101,562** | **9.976213** | **40.720759** |

### Observations and unsuccessful configurations

Increasing max_depth from 6 to 8 slightly improved validation WAPE. Increasing min_child_weight to 100 worsened WAPE relative to S2. Increasing depth to 10 partially recovered performance, while reducing the learning rate to 0.05 did not improve the result. Row and feature subsampling in S6 improved validation WAPE relative to S2 and required fewer trees.

The differences between configurations were small. These observations are limited to the tested settings and seed and do not establish that the same ranking will hold on test.

A CPU/GPU device mismatch warning occurred during prediction, causing XGBoost to fall back to DMatrix prediction. All predictions and row checks completed successfully.

### Saved artifacts

Files in restockai-work/outputs:

- `xgb_tuning_v1.csv`: complete experiment log.
- `xgb_tuning_validation_v1.csv`: selected configuration's per-family validation metrics.
- `xgb_tuning_selection_v1.json`: selected parameters, fixed tree count and reproducibility metadata.

All three files were saved without overwriting existing artifacts and verified against the original exported files.

### Limitations and next steps

Validation was used for both early stopping and configuration selection. It also overlaps upstream item selection and EDA, so validation performance may be optimistic. Only one seed was evaluated.

Stage 3 will refit the selected configuration on fit + validation rows, excluding flagged rows, using the fixed tree count of 582, and score the test period once. Stage 4 will compare the saved per-family test results against LightGBM and MLP.

No final model verdict is made at this stage. No test scoring was performed during Stage 2.

---

## T17 XGBoost point forecast — Stages 3 and 4: Final refit and test comparison

Stage 3 owner: Leen. Stage 4 owner: Nour. Reviewer: Zahraa.

### Final configuration and refit

The S6 configuration selected during Stage 2 was frozen without further tuning:

- Objective: `reg:absoluteerror`.
- Feature set: SET_B (18 features).
- max_depth: 8.
- learning_rate: 0.1.
- subsample: 0.8.
- colsample_bytree: 0.8.
- Fixed tree count: 582.
- Random seed: 42.
- XGBoost version: 3.4.1.
- Device: NVIDIA Tesla T4 GPU.

The fit-only validation model was trained with exactly 582 trees, without early stopping or a validation eval_set. Its validation count-family WAPE reproduced the Stage 2 result of 40.720759%, with a difference of 0.000000 percentage points at the reported precision.

The final model was refitted on fit + validation rows, excluding rows flagged `fill_after_last_train`, using the same shared categorical encoding and exactly 582 trees. No early stopping or validation eval_set was used during the final refit.

The test period was scored once. No model parameters, features or tree counts were changed after observing the test results.

### Validation and test integrity checks

| Check | Result |
|---|---|
| Eligible validation rows | 142,411 |
| Eligible test rows | 232,327 |
| Validation count-family rows | 101,562 |
| Test count-family rows | 165,512 |
| Missing predictions | None |
| Negative predictions | None |
| Prediction keys match baseline | Passed |
| Saved model tree count | 582 |
| Existing output files overwritten | No |

All integrity checks passed.

### Official XGBoost results

| Metric | Validation | Test |
|---|---:|---:|
| Eligible scored rows | 142,411 | 232,327 |
| Count-family rows | 101,562 | 165,512 |
| Count-family MAE | 9.976213 | 9.919372 |
| Count-family WAPE (%) | 40.720759 | 40.555770 |
| Training time (s): fit-only / final refit | 13.4 | 13.2 |
| Fixed tree count | 582 | 582 |

Validation predictions come from the fit-only model. Test predictions come from the final refit model.

### Per-family test comparison: XGBoost, LightGBM and MLP

The following tables use the official XGBoost results from `xgb_metrics_v1.csv`, LightGBM results from the T10 section of `notes/results.md`, and MLP v1 results from `notes/results-dl.md`. Existing metrics were copied without recomputation, preserving their recorded numerical precision.

All three models were evaluated on the same eligible test rows.

#### Test MAE comparison

| Family | Unit | Rows | LightGBM MAE | MLP MAE | XGBoost MAE |
|---|---|---:|---:|---:|---:|
| BEVERAGES | count | 57,902 | 12.142082 | 13.6088 | 11.836039 |
| BREAD/BAKERY | count | 8,514 | 6.391695 | 7.8784 | 6.173806 |
| CLEANING | count | 9,248 | 12.059610 | 12.1669 | 11.974798 |
| DAIRY | count | 6,543 | 5.675060 | 6.3092 | 5.510286 |
| DELI | count | 5,440 | 7.363152 | 8.0477 | 7.207927 |
| EGGS | count | 2,943 | 21.821530 | 26.1261 | 20.184960 |
| FROZEN FOODS | mixed | 1,793 | 10.580208 | 10.4338 | 9.103646 |
| GROCERY I | count | 65,388 | 9.425873 | 10.2573 | 9.182606 |
| HOME CARE | count | 3,311 | 5.224678 | 5.1580 | 5.121187 |
| LIQUOR,WINE,BEER | count | 2,176 | 7.507576 | 7.6547 | 7.258194 |
| MEATS | kg | 2,850 | 14.771947 | 21.8380 | 13.946962 |
| PERSONAL CARE | count | 4,047 | 6.466559 | 6.7526 | 6.248187 |
| POULTRY | kg | 9,948 | 9.563379 | 10.2542 | 9.287656 |
| PRODUCE | kg | 52,224 | 8.770908 | 12.0537 | 8.422552 |
| **COUNT_OVERALL** | **count** | **165,512** | **10.189894** | **11.2457** | **9.919372** |

#### Test WAPE comparison (%)

| Family | Unit | Rows | LightGBM WAPE (%) | MLP WAPE (%) | XGBoost WAPE (%) |
|---|---|---:|---:|---:|---:|
| BEVERAGES | count | 57,902 | 43.575731 | 48.8396 | 42.477397 |
| BREAD/BAKERY | count | 8,514 | 27.647521 | 34.0784 | 26.705035 |
| CLEANING | count | 9,248 | 60.416623 | 60.9541 | 59.991727 |
| DAIRY | count | 6,543 | 35.576512 | 39.5518 | 34.543557 |
| DELI | count | 5,440 | 35.802880 | 39.1316 | 35.048108 |
| EGGS | count | 2,943 | 41.453075 | 49.6302 | 38.344179 |
| FROZEN FOODS | mixed | 1,793 | 46.979062 | 46.3289 | 40.422713 |
| GROCERY I | count | 65,388 | 39.707140 | 43.2096 | 38.682360 |
| HOME CARE | count | 3,311 | 47.343689 | 46.7391 | 46.405897 |
| LIQUOR,WINE,BEER | count | 2,176 | 58.842654 | 59.9957 | 56.888050 |
| MEATS | kg | 2,850 | 24.683701 | 36.4909 | 23.305162 |
| PERSONAL CARE | count | 4,047 | 39.847986 | 41.6107 | 38.502342 |
| POULTRY | kg | 9,948 | 44.670060 | 47.8970 | 43.382169 |
| PRODUCE | kg | 52,224 | 27.063646 | 37.1932 | 25.988754 |
| **COUNT_OVERALL** | **count** | **165,512** | **41.661813** | **45.9783** | **40.555770** |

PREPARED FOODS has no scored test rows for any of the three models. Kg and mixed families are reported separately and excluded from COUNT_OVERALL to avoid combining incompatible sales units.

### Overall count-family results

| Model | Validation MAE | Validation WAPE (%) | Test MAE | Test WAPE (%) |
|---|---:|---:|---:|---:|
| Naive lag_7 baseline | 14.512524 | 59.237007 | 14.452076 | 59.087923 |
| LightGBM | 10.042597 | 40.991724 | 10.189894 | 41.661813 |
| MLP v1 | 10.3200 | 42.1239 | 11.2457 | 45.9783 |
| XGBoost | 9.976213 | 40.720759 | 9.919372 | 40.555770 |

On the same eligible test rows, XGBoost achieved a count-family WAPE of 40.56%, approximately 1.11 percentage points lower than LightGBM (41.66%) and 5.42 percentage points lower than MLP v1 (45.98%). XGBoost also achieved lower MAE and WAPE in every scored test family compared with both models, although the comparison is limited to the evaluated configurations, a single seed and a shared test holdout.

### Comparison limitations

XGBoost's selected configuration reached its best validation performance at 582 trees and stopped after 632 rounds, including the 50-round early stopping patience. In contrast, LightGBM configuration 5 reached the 1,500-tree cap while validation performance was still improving. LightGBM might therefore have improved further with a larger tree budget, potentially narrowing the observed 1.11-percentage-point test WAPE gap. The final refits for both models use fixed tree counts, so the comparison remains approximate.

The MLP results reported here are the official T13 v1 results. Any subsequent MLP tuning results must be documented separately.

Only one seed was used for XGBoost tuning and final training. Validation was used for configuration selection and early stopping and overlaps upstream item selection and EDA. The existing T8 limitation concerning future-dependent filled rows influencing later lag features remains applicable.

The test period is a shared holdout already used by earlier models and is not a newly independent evaluation dataset.

A CPU/GPU device mismatch warning occurred during prediction, causing a fallback to DMatrix prediction. The warning did not prevent successful prediction or integrity checks.

No final model-selection verdict is made in T17. The final comparison and model-selection decision belong to T14.

### Final saved artifacts

The following files were generated during Stage 3 in `restockai-work/outputs`:

- `xgb_predictions_v1.parquet`: 374,738 validation and test predictions. Columns: date, store_nbr, item_nbr, prediction, target. Prediction dtype: float64.
- `xgb_metrics_v1.csv`: 31 rows containing per-family and COUNT_OVERALL metrics for validation and test.
- `xgb_model_v1.json`: final refitted XGBoost model, S6 configuration, 582 trees, seed 42.

All files were saved without overwriting existing artifacts. The saved model was reloaded to verify its tree count.

Stage 4 documentation uses existing official results only. No additional training, prediction or test scoring was performed.

---

# T11 LightGBM quantile forecasts (q10, q50, q90)

One table with a low (q10), middle (q50) and high (q90) forecast for every scored store-item-day: 374,738 rows (validation 142,411, test 232,327), the same scored rows as T10.

## Method

- q50 = the T10 regression_l1 predictions, taken by key from lgbm_predictions_v1.parquet. It is a median approximation, not an alpha 0.5 model, and it is never recomputed, averaged or altered.
- q10 and q90 = two LightGBM models with objective "quantile", alpha 0.1 and 0.9, the T10 chosen settings (learning_rate 0.1, num_leaves 31, min_child_samples 100, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, n_estimators 1500, seed 42), feature set B and onpromotion NaN = 0, all imported from src/lgbm.py.
- Tree count chosen on validation only (early stopping 50, cap 1,500). Validation forecasts come from the fit-only models (1,521,769 fit rows). Test forecasts come from models refit on fit + validation (1,664,215 rows) with the tree count fixed. Test was scored once per final model and changed nothing.
- Raw = model output with no correction or clipping (lgbm_quantiles_raw_v1.parquet). Final = q10 = min(max(q10_raw, 0), q50), q50 unchanged, q90 = max(q90_raw, q50, 0). A simple order fix, not retraining.
- q10: 1186 trees (early stopping), validation quantile loss 1.791084, fit 3.02 min, refit 3.07 min
- q90: 1491 trees (no early stop within the 1,500 cap), validation quantile loss 3.158616, fit 3.61 min, refit 4.14 min

## Results, count families (headline)

Raw numbers describe the models; final numbers describe the table we ship. Coverage = share of rows with q10 <= actual <= q90 (80% is a reference, not a guarantee). Width = mean of q90 - q10, in units.

| Period | Version | Rows | Coverage (%) | Mean width | Pinball q10 | Pinball q50 | Pinball q90 |
|---|---|---:|---:|---:|---:|---:|---:|
| validation | raw | 101,562 | 78.36 | 27.35 | 1.7593 | 5.0213 | 3.5021 |
| validation | final | 101,562 | 78.47 | 27.31 |  |  |  |
| test | raw | 165,512 | 78.34 | 27.13 | 1.7474 | 5.0949 | 3.5340 |
| test | final | 165,512 | 78.57 | 27.10 |  |  |  |

Crossings on raw values and values below 0:

| Period | Rows | q10_raw > q50 | q50 > q90_raw | Either | q10_raw < 0 | q90_raw < 0 |
|---|---:|---:|---:|---:|---:|---:|
| validation | 101,562 | 120 | 95 | 209 (0.21%) | 7,398 | 64 |
| test | 165,512 | 315 | 240 | 547 (0.33%) | 15,668 | 186 |

Rows changed by the correction:

| Period | Rows | q10 changed | q90 changed |
|---|---:|---:|---:|
| validation | 101,562 | 7,518 (7.40%) | 95 (0.09%) |
| test | 165,512 | 15,983 (9.66%) | 240 (0.15%) |

Per family (test, final): coverage ranges from 76.02% (HOME CARE) to 79.41% (DELI). Full per-family numbers are in lgbm_quantiles_metrics_v1.csv.

## Limitations

- Width: mean q90 - q10 is 27.10 units on test count families; the median actual sale is 13.0 units per store-item-day. The range is about twice a typical sale, so an order set at q90 would be much larger than typical sales; T19 should take this into account.
- The correction changes some intervals (final coverage 78.57% vs raw 78.34% on test), so final coverage is not a measure of the models themselves.
- q10_raw is below 0 in 15,668 of 165,512 test count-family rows (9.5%), most often in low-selling count families (LIQUOR,WINE,BEER, CLEANING). The correction sets these to 0, so most q10 changes come from this (15,668) and few from crossings (315).
- q50 is the T10 L1 model, a median approximation, not a fitted alpha 0.5 model.
- One fixed test period and one seed. Validation chose the tree counts and is not fully fresh (item selection and EDA used data to 2017-04-30).
- The test period was scored twice: the first run was rerun to fix sorting and clipping, with the same models and tree counts, and nothing was changed because of test results.

## Example (5 rows of the real final table)

| date       |   store_nbr |   item_nbr | family    |   perishable |   q10 |   q50 |   q90 |
|:-----------|------------:|-----------:|:----------|-------------:|------:|------:|------:|
| 2017-06-09 |          36 |    1012473 | CLEANING  |            0 |  0    |  4.27 | 31.87 |
| 2017-04-21 |          27 |    2010511 | GROCERY I |            0 |  3.66 |  8.08 | 13.08 |
| 2017-06-20 |          50 |    1158720 | GROCERY I |            0 |  0    |  0.02 |  0.23 |
| 2017-04-30 |          11 |    1473479 | PRODUCE   |            1 |  0.04 |  2.55 |  9.08 |
| 2017-04-25 |          31 |    1958181 | BEVERAGES |            0 |  7.54 | 16.71 | 35.53 |

---

# T19 Decision layer: recommended order quantities (DEMO)

Owners: Nour (Stage 0, `src/decision.py`, Stage C) and Leen (tests, `save_orders`, Stage B full run). Reviewer: Zahraa. Issue #44.

**This is a demonstration decision layer, not an optimized or operationally validated ordering policy.** It turns the final T11 forecast range and stock on hand into a recommended order quantity per store-item-day. No model is trained or loaded. Nothing was selected or tuned on the test period. No simulation, cost, savings, waste or stockout figures are computed in T19.

## Method

- Input: final T11 table `lgbm_quantiles_v1.parquet` (restockai-work/outputs), validated by `validate_forecasts` and never repaired. q10, q50 and q90 are copied unchanged into the output.
- q50 is the T10 LightGBM regression_l1 prediction used as a median approximation, not a separately trained 50% quantile.
- `order_qty = max(0, selected_forecast - stock_on_hand)`, then DEMO rounding by unit type from the existing mapping in `src/evaluate.py`.
- Output: `orders_v1.parquet` (restockai-work/outputs), columns `date, store_nbr, item_nbr, family, perishable, q10, q50, q90, stock_on_hand, stock_source, rule_used, order_qty`, sorted by date, store_nbr, item_nbr.
- Run: one full run by Leen on commit 1717b79, `stock_mode="demo_zero"`, policy `{"perishable": "q50", "nonperishable": "q90"}`. Saved with `save_orders` (refuses to overwrite unless overwrite=True) and reloaded identically.
- Tests: `python -m pytest tests/ -q`: 79 passed (pandas 2.2.3, numpy 2.4.6, pyarrow 23.0.1).

## DEMO assumptions

These are assumptions for this demonstration, not business rules validated against operational data.

- **DEMO policy:** perishable items use q50, non-perishable items use q90. A simple demonstration policy, not an evidence-based or optimized policy.
- **DEMO stock:** no inventory table exists, so the run uses the explicit `stock_mode="demo_zero"`: `stock_on_hand = 0` and `stock_source = "demo_zero"` for every row. With zero stock, every order equals the selected forecast after rounding.
- **DEMO rounding:** count families round UP to whole units (a tolerance of 1e-9 inside the ceiling only, so floating-point noise does not add a unit). KG and mixed families are not rounded. No real order increments, pack sizes or minimum order quantities are defined.
- **DEMO timing:** the order is placed at the end of the previous day and serves `date` the next morning. `stock_on_hand` is the stock at the end of the previous day. Incoming orders are ignored. This does not establish a real supplier lead time.

## Results (orders_v1.parquet)

| Rows | Total | Validation (2017-03-06 to 2017-04-30) | Test (2017-05-01 to 2017-07-31) |
|---|---:|---:|---:|
| Output rows | 374,738 | 142,411 | 232,327 |

Same rows as the T11 input and the T10 scored rows.

### By rule_used

| rule_used | Rows | Mean order_qty |
|---|---:|---:|
| nonperishable_q90 | 232,120 | 38.69 |
| perishable_q50 | 142,618 | 28.64 |

The per-rule means mix count units and kg, so the per-unit-type means below are safer to quote.

### By unit type

| Unit type | Families | Rows | Mean order_qty | Zero-order share |
|---|---|---:|---:|---:|
| count | the other 10 families | 267,074 | 36.41 units | 0.18% |
| kg | POULTRY, MEATS, PRODUCE | 104,279 | 30.83 kg | 1.91% |
| mixed | PREPARED FOODS, FROZEN FOODS | 3,385 | 36.89 (mixed units) | 0.09% |

Zero-order rows overall: 2,461 of 374,738 (0.66%).

Rows by unit type and rule:

| Unit type | nonperishable_q90 | perishable_q50 |
|---|---:|---:|
| count | 229,406 | 37,668 |
| kg | 0 | 104,279 |
| mixed | 2,714 | 671 |

All kg rows are perishable, so they all use q50.

### Five-row example (real rows from orders_v1.parquet)

| date | store_nbr | item_nbr | family | perishable | q10 | q50 | q90 | stock_on_hand | stock_source | rule_used | order_qty |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---:|
| 2017-04-25 | 11 | 410257 | GROCERY I | 0 | 0.000000 | 3.156991 | 9.168462 | 0.0 | demo_zero | nonperishable_q90 | 10.000000 |
| 2017-04-29 | 36 | 749421 | GROCERY I | 0 | 10.239301 | 17.714456 | 29.017191 | 0.0 | demo_zero | nonperishable_q90 | 30.000000 |
| 2017-05-07 | 27 | 866927 | DELI | 1 | 27.140538 | 42.123476 | 64.197068 | 0.0 | demo_zero | perishable_q50 | 43.000000 |
| 2017-07-05 | 44 | 1473403 | PRODUCE | 1 | 96.199847 | 138.668971 | 173.265150 | 0.0 | demo_zero | perishable_q50 | 138.668971 |
| 2017-07-17 | 31 | 1584576 | PRODUCE | 1 | 0.000000 | 0.795242 | 6.430342 | 0.0 | demo_zero | perishable_q50 | 0.795242 |

Count families (GROCERY I, DELI) are rounded up; PRODUCE (kg) is not rounded.

## Limitations

- Demonstration only: the policy, zero stock, rounding and timing are DEMO assumptions, not validated rules. No claim is made that the policy is optimal.
- The only measured interval coverage is T11's q10-q90 coverage on count families: 78.47% validation and 78.57% test. Individual q10 or q90 coverage is not established.
- Family validation rejects only null or empty names (Dec 11 decision): no complete list of the 15 families exists in src/, so a new, unrecognized family would fall back to "count" and be rounded up. Stage 0 checked that all 15 families in the real table are known.
- Sales are not necessarily demand: stockouts can censor observed sales.

---
# T14 Final model comparison (point forecasts)

## Method

T14 compares five saved point-forecast models on the same eligible rows: seasonal naive (lag 7), LightGBM (T10), XGBoost (T17), MLP v1 (T13, config C) and MLP v2 (T18, config D). It is comparison only: no model was trained and no new prediction was made. Notebook: notebooks/11_model_comparison_t14.ipynb.

Integrity checks: all five files hold the same 374,738 unique (date, store_nbr, item_nbr) keys with identical targets; no missing, infinite or negative predictions; validation 142,411 and test 232,327 scored rows (count families 101,562 and 165,512). All five were re-scored with src/evaluate.py. Every saved metrics file was reproduced (largest difference 3.6e-15 MAE and 7.1e-15 WAPE), and an independent numpy WAPE check agreed within 7.1e-15. Overall figures use count families only, because kg and mixed-unit families cannot be added to counts.

## Overall comparison (count families, lower is better)

| Model | Val MAE | Val WAPE % | Test MAE | Test WAPE % | Test WAPE lower than naive |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 9.9762 | 40.7208 | 9.9194 | 40.5558 | 31.4% |
| LightGBM | 10.0426 | 40.9917 | 10.1899 | 41.6618 | 29.5% |
| MLP v2 (T18, D) | 10.0735 | 41.1178 | 10.5447 | 43.1126 | 27.0% |
| MLP v1 (T13, C) | 10.3200 | 42.1239 | 11.2457 | 45.9783 | 22.2% |
| Seasonal naive | 14.5125 | 59.2370 | 14.4521 | 59.0879 | - |

## Selection

Rule fixed before the comparison: the best point model has the lowest validation count-family WAPE. XGBoost is first on validation (40.72%), 0.27 points ahead of LightGBM and 0.40 ahead of MLP v2. The test order is the same (XGBoost 1.11 points ahead of LightGBM); test was reported, not used to choose. XGBoost has the lowest test WAPE in 12 of 14 families. MLP v2 is lowest in HOME CARE (46.13 against 46.41) and LIQUOR,WINE,BEER (55.80 against 56.89). Tuning improved the MLP by 2.87 test WAPE points (45.98 to 43.11), but it stays behind both tree models. On test, MLP v2 is worse than the naive baseline only in EGGS, and MLP v1 in EGGS, MEATS and PRODUCE. On test, count-family WAPE was 31.4% lower than the seasonal naive baseline for XGBoost, 29.5% lower for LightGBM, 27.0% lower for MLP v2 and 22.2% lower for MLP v1.

## Limits

- One seed per model, so no significance is claimed. The XGBoost lead over LightGBM is small (0.27 validation points). T18 ran config D with three seeds: validation WAPE 41.27 to 42.48, a range wider than that gap. The seed noise of the tree models was not measured.
- The MLP v2 validation predictions (41.1178) come from the validation-prediction rerun D_valpred_attempt1, not from the official T18 tuning run (41.2731). These are different runs.
- LightGBM reached its 1,500-tree cap in T10, while the selected XGBoost configuration used 582 trees. A larger LightGBM tree budget might narrow the gap; this was not tested.
- Validation is not fully fresh: item selection and EDA used data to 2017-04-30. The test period was shared by earlier tasks and is not a new independent dataset.
- Future-dependent filled rows (T8) can still influence later lag features. Sales are not necessarily demand, because stockouts can censor sales.

## Relationship to the decision layer and the quantile models

XGBoost is the selected point model (lowest validation WAPE under the pre-fixed rule). The T11 quantile models and the T19 decision layer use LightGBM and were not changed or retrained. Only LightGBM has quantile models; no XGBoost quantiles exist, so interval quality is not compared across models, and the effect of XGBoost-based quantiles was not measured.

Context from lgbm_quantiles_metrics_v1.csv (count families):

| Period | Version | Rows | q10-q90 coverage % | Mean width |
| --- | --- | ---: | ---: | ---: |
| Validation | Raw | 101,562 | 78.36 | 27.35 |
| Validation | Final | 101,562 | 78.47 | 27.31 |
| Test | Raw | 165,512 | 78.34 | 27.13 |
| Test | Final | 165,512 | 78.57 | 27.10 |

On test, raw crossings affect 547 rows (0.33%) and 15,668 raw q10 values in test count-family rows are negative. The final table applies the T11 correction: q10 = min(max(q10_raw, 0), q50), q50 remains unchanged, and q90 = max(q90_raw, q50, 0). This is post-processing, not retraining, and does not improve the underlying quantile model. These figures are not a point-forecast comparison.

## Files

Notebook: notebooks/11_model_comparison_t14.ipynb. In Drive (restockai-work/outputs, not in the repo): model_comparison_overall_v1.csv (5 rows), model_comparison_by_family_v1.csv (155 rows), model_comparison_v1.png. No existing prediction, model or metrics file was changed.
