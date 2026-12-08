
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

| Setting | Best trees | Count-family MAE | Count-family WAPE (%) | Fit seconds | Status |
|---|---:|---:|---:|---:|---|
| S1 | 1,179 | 10.010892 | 40.862309 | 15.697 | Completed |
| S2 | 880 | 10.002782 | 40.829209 | 17.398 | Completed |
| S3 | 1,142 | 10.026958 | 40.927888 | 20.108 | Completed |
| S4 | 625 | 10.004057 | 40.834414 | 15.387 | Completed |
| S5 | 914 | 10.007157 | 40.847064 | 18.234 | Completed |
| **S6** | **582** | **9.976213** | **40.720759** | **14.736** | **Selected** |

All six configurations completed successfully. Total fit time was 101.560 seconds, and total experiment time including scoring was 106.607 seconds.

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
