# T13 results: small MLP (deep model)

Status: OFFICIAL. All numbers are from `dl_metrics_v1.csv` (restockai-work/outputs). They were re-scored with `src/evaluate.py` after T10 merged: same row counts, largest difference 7.1e-15 in WAPE (floating-point rounding). No comparison with LightGBM here: that is T14.

## 1. What was built

- Model: MLP (stacked fully connected layers) with embeddings for family (16 categories + 1 unknown), class (80 + 1), store_nbr (13 + 1), day of week (8 incl. unknown, from the `weekday` column) and month (13 incl. unknown). Embedding size 4, and 3 for day of week and month.
- The embeddings are concatenated with 13 numeric inputs, then Dense 128 (relu), Dropout 0.2, Dense 64 (relu), Dense 1. 12,916 parameters.
- Target: log1p(unit sales), so the model is trained on a compressed scale. Loss: L1 (mean absolute error). Predictions are converted back with expm1 and clipped at 0.
- Training: Adam, batch 1024, up to 30 epochs, early stopping on validation loss (patience 3, best weights restored), seed 42. Horizon: one day ahead.
- Baseline used for comparison: lag_7 (the same store-item's sales seven days earlier), count families only for the overall number.

## 2. Data and rows

- Input table: `features_v1.parquet` (1,900,532 rows, 25 columns).
- Time split (dates from the config constants, used by `dl.make_tables`; the scored keys equal the baseline's, which uses `src/split.py`): fit to 2017-03-05, validation 2017-03-06 to 2017-04-30, test 2017-05-01 to 2017-07-31. No random split and no `validation_split`.
- Fit rows: 1,497,673 (1,523,038 by date, minus 1,269 `fill_after_last_train` rows, minus 24,096 rows with lag_7 missing).
- Scored rows equal the baseline's: validation 142,411 (count-family 101,562), test 232,327 (count-family 165,512). Keys are identical to `baseline_predictions_v1.parquet`.

## 3. Features and missing-value rules

- 13 numeric inputs: 5 history values (lag_1, lag_7, lag_14, roll_mean_7, roll_mean_28), each log1p then standardized; 6 flags (onpromotion, perishable, quake_period, hol_national_dayoff, hol_national_shopping, hol_local); 2 missing flags (lag_1_missing, lag_14_missing).
- lag_1 and lag_14 missing: filled with the fit median, plus a 0/1 missing flag. onpromotion missing: 0, with no flag (the same rule as T10).
- Scaling statistics, medians and vocabularies come from training rows only, and they are recomputed for the final refit. Categories not seen in training get index 0 (unknown). Unknown count in validation and test: 0 for all five keys.
- Not used as inputs: is_filled and is_return (target leakage), item_nbr, unit_sales, date, fill_after_last_train.
- - `fit_prep` and `apply_prep` assert that the target and the five history columns are at least 0 before log1p, and that no NaN reaches the model. These asserts were added after the official run. On the real fit and validation rows they pass (checked in Colab). For the refit and test rows the same checks were printed earlier (0 NaN, minimum 0 for the target and the history columns), not asserted.

## 4. Configurations (validation, one seed)

Chosen by validation count-family WAPE, not by loss.

| config | layers | dropout | learning rate | best epoch | val count WAPE % | val count MAE | minutes |
|---|---|---|---|---|---|---|---|
| A | 128-64 | 0.2 | 0.001 | 3 | 42.3768 | 10.3819 | 0.57 |
| B | 256-128-64 | 0.3 | 0.001 | 10 | 48.4828 | 11.8778 | 1.26 |
| C | 128-64 | 0.2 | 0.0005 | 5 | 42.1239 | 10.3200 | 0.72 |

Chosen: C (frozen at 5 epochs). A and C are practically tied (0.25 points apart, one seed each), so C is a narrow choice and not a proven one. B is clearly worse.

## 5. Final training and time

- Final model: config C refit on fit + validation rows (1,640,084 rows, to 2017-04-30), frozen at 5 epochs, no early stopping. Statistics, vocabularies and cardinalities were recomputed, and the model was rebuilt. Test was scored once from this model.
- Validation rows in the final predictions come from the fit-only model of C. Test rows come from the refit model. Final predictions: 374,738 rows, no missing values, clipped at 0.
- Training time: about 5.8 of the 60 minutes, including smoke tests, the script check and the notebook reproduction run.

## 6. History plot (dl_history_v1.png)

- Validation run of C: validation loss is lowest at epoch 5 (0.4825). After that it rises slightly (0.4833 to 0.4845) while the fit loss keeps falling to 0.4558, which is mild overfitting, caught by early stopping. The gap between the curves at epoch 5 is small. The validation curve is bumpy (a small rise at epoch 2), so differences of one epoch are not meaningful.
- Refit: fit loss falls from 0.549 to 0.463 over 5 epochs and flattens. There is no validation curve because no validation rows are left.

## 7. Results against the baseline

Overall = count families only. The kg families (MEATS, POULTRY, PRODUCE) and mixed families (FROZEN FOODS, PREPARED FOODS) are reported separately and are not in the overall number. Difference = MLP WAPE minus baseline WAPE (negative means the MLP is better).

Overall (count families):

| period | rows | MLP MAE | baseline MAE | MLP WAPE % | baseline WAPE % | difference (points) |
|---|---|---|---|---|---|---|
| validation | 101562 | 10.3200 | 14.5125 | 42.1239 | 59.2370 | -17.1131 |
| test | 165512 | 11.2457 | 14.4521 | 45.9783 | 59.0879 | -13.1096 |

Test, per family:

| family | unit | rows | MLP MAE | baseline MAE | MLP WAPE % | baseline WAPE % | difference (points) |
|---|---|---|---|---|---|---|---|
| BEVERAGES | count | 57902 | 13.6088 | 16.8598 | 48.8396 | 60.5068 | -11.6672 |
| BREAD/BAKERY | count | 8514 | 7.8784 | 8.5305 | 34.0784 | 36.8992 | -2.8207 |
| CLEANING | count | 9248 | 12.1669 | 16.4462 | 60.9541 | 82.3925 | -21.4384 |
| DAIRY | count | 6543 | 6.3092 | 7.5096 | 39.5518 | 47.0768 | -7.5250 |
| DELI | count | 5440 | 8.0477 | 10.1096 | 39.1316 | 49.1571 | -10.0255 |
| EGGS | count | 2943 | 26.1261 | 23.6884 | 49.6302 | 44.9995 | +4.6307 |
| FROZEN FOODS | mixed | 1793 | 10.4338 | 11.4740 | 46.3289 | 50.9477 | -4.6189 |
| GROCERY I | count | 65388 | 10.2573 | 14.1770 | 43.2096 | 59.7214 | -16.5119 |
| HOME CARE | count | 3311 | 5.1580 | 7.7825 | 46.7391 | 70.5219 | -23.7829 |
| LIQUOR,WINE,BEER | count | 2176 | 7.6547 | 10.8828 | 59.9957 | 85.2970 | -25.3013 |
| MEATS | kg | 2850 | 21.8380 | 19.2873 | 36.4909 | 32.2288 | +4.2621 |
| PERSONAL CARE | count | 4047 | 6.7526 | 10.0702 | 41.6107 | 62.0541 | -20.4433 |
| POULTRY | kg | 9948 | 10.2542 | 12.2753 | 47.8970 | 57.3374 | -9.4404 |
| PRODUCE | kg | 52224 | 12.0537 | 11.2951 | 37.1932 | 34.8522 | +2.3410 |

Validation, per family:

| family | unit | rows | MLP MAE | baseline MAE | MLP WAPE % | baseline WAPE % | difference (points) |
|---|---|---|---|---|---|---|---|
| BEVERAGES | count | 36693 | 12.6751 | 17.4447 | 44.9260 | 61.8312 | -16.9052 |
| BREAD/BAKERY | count | 5109 | 6.2495 | 8.2331 | 27.9908 | 36.8754 | -8.8846 |
| CLEANING | count | 5612 | 7.6835 | 10.9077 | 48.0860 | 68.2643 | -20.1783 |
| DAIRY | count | 4025 | 5.9321 | 8.1391 | 38.4923 | 52.8132 | -14.3208 |
| DELI | count | 3302 | 7.2606 | 9.7726 | 36.5085 | 49.1396 | -12.6311 |
| EGGS | count | 1792 | 23.0661 | 24.5848 | 44.9264 | 47.8844 | -2.9580 |
| FROZEN FOODS | mixed | 921 | 11.5298 | 13.6280 | 42.6812 | 50.4483 | -7.7671 |
| GROCERY I | count | 39211 | 9.6982 | 14.4701 | 40.1131 | 59.8505 | -19.7374 |
| HOME CARE | count | 2013 | 6.3160 | 9.3532 | 45.3089 | 67.0967 | -21.7878 |
| LIQUOR,WINE,BEER | count | 1342 | 8.1729 | 10.5298 | 68.5414 | 88.3077 | -19.7663 |
| MEATS | kg | 1733 | 16.2256 | 20.0734 | 28.8920 | 35.7436 | -6.8516 |
| PERSONAL CARE | count | 2463 | 6.0241 | 8.5733 | 39.6403 | 56.4146 | -16.7744 |
| POULTRY | kg | 5883 | 9.2315 | 11.6885 | 45.8112 | 58.0042 | -12.1930 |
| PREPARED FOODS | mixed | 671 | 6.4657 | 8.0537 | 35.3957 | 44.0891 | -8.6933 |
| PRODUCE | kg | 31641 | 9.3414 | 11.9332 | 29.2080 | 37.3120 | -8.1040 |

PREPARED FOODS has scored rows in validation (671) and none in test. The cause was not checked.

## 8. Does the MLP beat the baseline?

Yes, on the overall count-family number in both periods: 17.1 WAPE points lower on validation and 13.1 points lower on test. On test it beats the baseline in 11 of 14 families, and loses in EGGS (+4.6 points), MEATS (+4.3) and PRODUCE (+2.3). MEATS and PRODUCE are kg families. Why these three lose was not investigated. The baseline (lag_7) is a simple one, so beating it is the minimum bar. Whether the MLP beats LightGBM is the question of T14.

Test WAPE (45.98%) is higher than validation WAPE (42.12%). Three things differ between the two: the period (May to July), the model (refit with a frozen epoch), and the fact that validation was used to pick the config and the epoch. We did not separate these effects.

## 9. Caveats

- One seed (42). GPU runs are not perfectly repeatable. A rerun of the whole script with the same seed gave validation WAPE 42.1344 and test WAPE 45.7655 (official: 42.1239 and 45.9783). This is one extra data point, not a variance estimate.
- That rerun scored the test set a second time, into a scratch folder, only to check that the script works. No decision (config, epoch, features) was based on it. The official numbers are the first run.
- A reproduction run in the notebook (same seed, using `dl.train_validation_run`) stopped at best epoch 7 instead of 5 and scored validation count-family WAPE 42.3216 (MAE 10.3684). GPU runs are not perfectly repeatable, and validation loss at epochs 5 and 7 is almost tied (0.4824 and 0.4823 in this run, 0.4825 and 0.4825 in the script rerun), so which epoch has the lowest loss can change from run to run. The two runs whose best epoch was 5 scored 42.1239 and 42.1344 (0.01 points apart). The run whose best epoch was 7 scored about 0.2 points worse, although its validation loss was 0.0001 lower, so such small loss differences do not predict WAPE. The 0.25-point gap between A and C is of the same size as this effect, so the choice of C over A is not a clear win. The official numbers are those of the first run (best epoch 5). None was replaced, and the frozen epoch was not re-chosen.
- Validation is not fully fresh: item selection and EDA used data to 2017-04-30. Validation was also used to choose the config and the best epoch, so the validation numbers are optimistic.
- A and C were practically tied. Only 3 configurations were tried, with one seed each.
- The upstream limitation from T8 still holds: flagged future-dependent filled rows can influence later lag features, including the first test rows.
- The numbers were re-scored with `src/evaluate.py` after T10 merged and match the saved file (largest difference 1.8e-15 in MAE and 7.1e-15 in WAPE).

## 10. Files (restockai-work/outputs)

dl_predictions_v1.parquet, dl_metrics_v1.csv, dl_model_v1.keras (refit model of config C), dl_history_v1.png, dl_run_log_v1.csv. Code: `src/dl.py` (see section 11 for how the official files were produced).

## 11. How the official files were produced

The official files come from the first run, made with the code of the Colab notebook. The same code was then moved into `src/dl.py`. The moved code was checked against the official results:
- `dl.make_tables` returns the same rows as the notebook tables (it now uses `evaluate.eligible_rows` from `src/evaluate.py`).
- `dl.score_predictions` now calls `evaluate.score_period` from `src/evaluate.py`. On the official predictions it reproduces `dl_metrics_v1.csv`: same 31 rows, same order, largest difference 1.8e-15 in MAE and 7.1e-15 in WAPE.
- `dl.to_units` and `dl.predictions_table` reproduced the saved refit test predictions exactly (largest difference 0.0) from the refit model that was still in memory.

A rerun of the whole script (`python -m src.dl`, same seed) into a scratch folder gave slightly different numbers (validation 42.1344%, test 45.7655%), because GPU runs are not perfectly repeatable. The official files were not replaced. The official run log has the rows A, B, C and C_refit. A run of the script appends rows named `C_script_val` and `C_script_refit`, so those rows are not in the official log.

After the last code change (asserts and shared scoring code) the training functions and `run_final` were not run again. Only the preparation, table and scoring functions were checked on the real data.


## 12. T18 tuning (validation only, one session, Tesla T4)

Validation count-family WAPE, chosen on seed 42 only. Rule fixed in advance: a candidate qualifies if C_ref WAPE - candidate WAPE >= 0.20 points; if several qualify, the lowest WAPE wins. All numbers are from `dl_run_log_v2.csv` (rounded to 4 decimals).

### 12.1 Configurations

| Config | Hidden layers | Dropout | Learning rate | Parameters | Change vs C |
|---|---|---|---|---|---|
| C (C_ref) | 128, 64 | 0.2 | 0.0005 | 12,916 | reference |
| D | 256, 128 | 0.2 | 0.0005 | 41,716 | wider |
| E | 128, 64 | 0.1 | 0.0005 | 12,916 | less dropout |
| F | 128, 64, 32 | 0.2 | 0.0005 | 14,964 | deeper |
| G | 256, 128, 64 | 0.2 | 0.0005 | 49,908 | wider and deeper (B's layers with C's dropout and learning rate) |

All use embedding sizes 4 (family, class, store) and 3 (weekday, month).

Note: `build_model` adds dropout after every hidden layer except the last, so C, D and E have one dropout layer and F and G have two. D and E change one aspect of C; F is not only deeper (it also has a second dropout layer), and G changes width, depth and the number of dropout layers.

### 12.2 All attempts

| run_id | Config | Seed | Status | Epochs run | Best epoch | Best val loss | Val count MAE | Val count WAPE | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| C_ref_attempt1 | C_ref | 42 | completed | 8 | 5 | 0.4825 | 10.3176 | 42.1141 | 0.73 |
| D_attempt1 | D | 42 | completed | 12 | 9 | 0.4754 | 10.1115 | 41.2731 | 1.14 |
| E_attempt1 | E | 42 | completed | 11 | 8 | 0.4788 | 10.2194 | 41.7132 | 1.04 |
| F_attempt1 | F | 42 | completed | 22 | 19 | 0.5338 | 12.3505 | 50.4122 | 1.91 |
| G_attempt1 | G | 42 | completed | 11 | 8 | 0.5159 | 11.8517 | 48.3762 | 1.23 |
| D_seed43_attempt1 | D | 43 | completed | 13 | 10 | 0.4762 | 10.1363 | 41.3742 | 1.14 |
| D_seed44_attempt1 | D | 44 | completed | 10 | 7 | 0.4811 | 10.4077 | 42.4822 | 0.87 |
| D_valpred_attempt1 | D | 42 | completed | 19 | 16 | 0.4738 | 10.0735 | 41.1178 | 2.00 |

8 attempts, all completed on their first attempt (no failed or stopped attempts, no reruns). The first 7 are the tuning runs; D_valpred_attempt1 is the validation-prediction rerun of task 12 (same procedure as D_attempt1), not a tuning result. Training minutes used: 10.07 of 60.

### 12.3 Decision rule (seed 42)

| Config | Val count WAPE | C_ref - candidate | Qualifies (>= 0.20) |
|---|---|---|---|
| C_ref | 42.1141 | reference | - |
| D | 41.2731 | +0.8410 | yes |
| E | 41.7132 | +0.4009 | yes |
| F | 50.4122 | -8.2981 | no |
| G | 48.3762 | -6.2621 | no |

Decision (task 10): Path A, winner D (D and E qualify; D has the lower WAPE). C_ref reproduces T13's config C closely (validation WAPE 42.1141 vs 42.1239).

### 12.4 Config D across seeds

| Seed | Role | Epochs run | Best epoch | Val count WAPE |
|---|---|---|---|---|
| 42 | selection seed | 12 | 9 | 41.2731 |
| 43 | extra seed | 13 | 10 | 41.3742 |
| 44 | extra seed | 10 | 7 | 42.4822 |

- Seed 42 (selection seed, reported separately): 41.2731
- Seeds 43 and 44: mean 41.9282, sample std (ddof=1) 0.7834
- All three seeds (descriptive only): mean 41.7098, sample std (ddof=1) 0.6708, range 1.2091
- Seed 42 was used to choose D, so the seed 43 and 44 results are descriptive and subject to selection bias. C_ref was run with seed 42 only.

### 12.5 Official test result (Path A)

- Validation predictions: model trained on fit rows only (D, seed 42, same early-stopping procedure as D_attempt1), logged as D_valpred_attempt1: best epoch 16 (D_attempt1: 9), validation count-family WAPE 41.1178. The official D seed-42 tuning result used for the decision stays 41.2731 (D_attempt1). GPU runs are not perfectly repeatable.
- Final refit (finalization run, recorded in `dl_finalization_log_v2.csv`, not in the tuning budget): D_refit_attempt1, config D, seed 42, frozen at 9 epochs (9 run), 0.83 min, Tesla T4, status completed. Statistics, vocabularies and cardinalities recomputed from fit + validation rows; the test rows were prepared only after the refit.
- Test predicted and scored once.

Count-family results on the same scored rows (validation 142,411 rows, count-family 101,562; test 232,327 rows, count-family 165,512):

| Model | Val. MAE | Val. WAPE | Test MAE | Test WAPE |
|---|---|---|---|---|
| Baseline (lag 7) | 14.5125 | 59.2370 | 14.4521 | 59.0879 |
| LightGBM | 10.0426 | 40.9917 | 10.1899 | 41.6618 |
| MLP v1 (C) | 10.3200 | 42.1239 | 11.2457 | 45.9783 |
| MLP v2 (D) | 10.0735 | 41.1178 | 10.5447 | 43.1126 |

Test WAPE by family (%):

| Family | Baseline | LightGBM | MLP v1 (C) | MLP v2 (D) |
|---|---|---|---|---|
| BEVERAGES | 60.51 | 43.58 | 48.84 | 45.08 |
| BREAD/BAKERY | 36.90 | 27.65 | 34.08 | 30.13 |
| CLEANING | 82.39 | 60.42 | 60.95 | 60.68 |
| DAIRY | 47.08 | 35.58 | 39.55 | 36.40 |
| DELI | 49.16 | 35.80 | 39.13 | 37.59 |
| EGGS | 45.00 | 41.45 | 49.63 | 45.60 |
| FROZEN FOODS | 50.95 | 46.98 | 46.33 | 40.54 |
| GROCERY I | 59.72 | 39.71 | 43.21 | 41.03 |
| HOME CARE | 70.52 | 47.34 | 46.74 | 46.13 |
| LIQUOR,WINE,BEER | 85.30 | 58.84 | 60.00 | 55.80 |
| MEATS | 32.23 | 24.68 | 36.49 | 31.37 |
| PERSONAL CARE | 62.05 | 39.85 | 41.61 | 40.73 |
| POULTRY | 57.34 | 44.67 | 47.90 | 45.65 |
| PRODUCE | 34.85 | 27.06 | 37.19 | 32.00 |

- Re-scored with `src/evaluate.py` from `dl_predictions_v2.parquet` (374,738 rows): same 31 rows and order as `dl_metrics_v2.csv`, largest difference 3.6e-15 in MAE and 7.1e-15 in WAPE.
- Files (restockai-work/outputs): dl_predictions_v2.parquet, dl_metrics_v2.csv, dl_model_v2.keras (refit model of config D), dl_history_v2.png, dl_run_log_v2.csv, dl_finalization_log_v2.csv. Code: `src/dl_final.py` (`refit_and_test_once`). v1 files unchanged.
- Keras version: `dl_model_v2.keras` was saved with Keras 3.15.1 (the Colab runtime of the final run), while `requirements.txt` pins keras 3.13.2 and `dl_model_v1.keras` was saved with 3.13.2. Loading the v2 model under 3.13.2 was not tested.

### 12.6 Interpretation (Raghad)

**B configuration.** In T13, config B had the highest validation error (count-family WAPE 48.48%, compared with 42.38% for A and 42.12% for C). B was wider and deeper and used more dropout. The official log does not include epoch-level history for B, so the cause cannot be isolated. Architecture, dropout, learning rate, and their interactions are possible explanations, not confirmed causes. In T18, F (deeper) and G (B's architecture with C's dropout and learning rate) were also worse than C_ref (50.41% and 48.38%, compared with 42.11%). These results are consistent with the earlier B result but do not identify a cause.

**Tuning results.** C_ref reproduced T13's C result closely (42.114% compared with 42.124%). D (wider) and E (less dropout) both cleared the predefined 0.20-percentage-point threshold on seed 42, with improvements of 0.841 and 0.401 points, respectively. D had the lowest WAPE and was selected. This threshold was a practical selection rule, not a statistical significance test.

**Seeds and validation rerun.** Seed 42 selected D, so results from seeds 43 and 44 (41.374% and 42.482%) are descriptive and subject to selection bias. D's three-seed range (1.209 percentage points) is larger than its seed-42 gain over C_ref (0.841 points). C_ref has only one seed, so D's results for seeds 43 and 44 have no like-for-like C comparison. The validation-prediction rerun, `D_valpred_attempt1`, did not reproduce `D_attempt1` (best epoch 16 and WAPE 41.1178%, compared with best epoch 9 and 41.2731%). This indicates run-to-run variability. The official selection result remains 41.2731%, and the final refit stayed frozen at 9 epochs as decided in advance. The rerun's best epoch of 16 was not used to change the frozen epoch count.

**Test result.** The single scored test run of D (seed 42, refit on fit plus validation, for 9 epochs) gave count-family WAPE of 43.1126%, compared with 45.9783% for v1 C. This is a lower WAPE on this test run, not evidence of a reliable improvement across seeds or repeated runs. The validation rows in `dl_predictions_v2` come from the rerun `D_valpred_attempt1`, not from `D_attempt1`. The test period did not influence model selection or the frozen epoch decision.

**Limitations.** Validation had already been used in T13 and is not fully fresh. Embedding size was not evaluated. C_ref has only one seed, and the D test result is based on one run and one seed.

**Did tuning change the MLP's position?** The validation results do not establish a robust improvement: D's seed-42 gain over C_ref is smaller than D's own three-seed range, and C_ref has only one seed. On test, D had a lower WAPE than v1 C in one run, which is insufficient to conclude that tuning reliably improved the MLP. The comparison between ML and DL is left to T14.
