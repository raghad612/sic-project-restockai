# Shared data log

Data lives in Google Drive, not in this repo.
- restockai-raw: original files (read-only for the team)
- restockai-work: generated files (interim, processed, outputs)

Do not paste Drive links here, because this repo is public. The leader shares the folder directly.

| File | Folder | Made by | Script | Date |
|------|--------|---------|--------|------|
| favorita-grocery-sales-forecasting.zip (458 MiB, contains 8 .7z files) | restockai-raw | Raghad | Manual Colab cell using the Kaggle API (token in Colab Secrets, not in repo) | 2026-11-12 |
| sales_sample_v1.parquet (5.6 MB, 1,741,225 rows: 12 stores x 250 items, 2015-08-01 to 2017-07-31) | restockai-work/interim | Ali | src/subsample.py | 2026-11-15 |
| stores_v1.parquet (<0.01 MB, 54 rows, full stores.csv) | restockai-work/interim | Leen | src/small_tables.py | 2026-11-14 |
| items_v1.parquet (0.03 MB, 4,100 rows, full items.csv) | restockai-work/interim | Leen | src/small_tables.py | 2026-11-14 |
| holidays_events_v1.parquet (0.01 MB, 350 rows, full holidays_events.csv) | restockai-work/interim | Leen | src/small_tables.py | 2026-11-14 |
| sales_clean_v1.parquet (5.2 MB, 1,900,532 rows: 1,741,225 in + 159,307 zero-filled; flags is_filled, is_return, quake_period) | restockai-work/interim | Ali and Leen | src/clean.py | 2026-11-20 |
| sales_quarantine_v1.parquet (5 KB, 0 rows, written so we know the check ran) | restockai-work/interim | Ali and Leen | src/clean.py | 2026-11-20 |
| features_v1.parquet (34.5 MB, 1,900,532 rows = same as sales_clean_v1, 25 columns: target, calendar, holiday flags, lags 1/7/14, rolling means 7/28, fill_after_last_train) | restockai-work/processed | Zahraa | src/features.py | 2026-11-22 |
| baseline_predictions_v1.parquet (374,738 rows; validation 142,411 + test 232,327; columns: date, store_nbr, item_nbr, prediction, target) | restockai-work/outputs | Nour | src/baseline.py | 2026-11-23 |
| baseline_metrics_v1.csv (31 rows; validation 16 + test 15; columns: period, family, unit_type, rows, MAE, WAPE_percent; includes COUNT_OVERALL for each period) | restockai-work/outputs | Nour | src/baseline.py | 2026-11-23 |
| lgbm_predictions_v1.parquet (374,738 rows) | restockai-work/outputs | Fatima and Zahraa | src/lgbm.py | 2026-11-28 |
| lgbm_metrics_v1.csv (per-family and count-overall MAE and WAPE for validation and test) | restockai-work/outputs | Fatima and Zahraa | src/lgbm.py | 2026-11-28 |
| lgbm_model_v1.txt (set B, regression_l1, learning rate 0.10, 1,500 trees, 31 leaves, min_child_samples 100, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, seed 42) | restockai-work/outputs | Fatima and Zahraa | src/lgbm.py | 2026-11-28 |
| dl_predictions_v1.parquet (374,738 rows; validation 142,411 from the fit-only model + test 232,327 from the refit model; columns: date, store_nbr, item_nbr, prediction, target; clipped at 0) | restockai-work/outputs | Raghad (feature preparation by Ali) | Colab notebook code (first run), moved into src/dl.py and checked against this file | 2026-11-29 |
| dl_metrics_v1.csv (31 rows; validation 16 + test 15; columns: period, family, unit_type, rows, MAE, WAPE_percent; includes COUNT_OVERALL for each period; re-scored with src/evaluate.py) | restockai-work/outputs | Raghad (feature preparation by Ali) | Colab notebook code (first run), moved into src/dl.py; src/dl.py now scores with src/evaluate.py and reproduces this file | 2026-11-29 |
| dl_model_v1.keras (0.23 MB, refit model of config C: MLP with embeddings for family, class, store, day of week, month + 13 numeric inputs, Dense 128-64, dropout 0.2, Adam learning rate 0.0005, batch 1024, frozen at 5 epochs, seed 42, 12,916 parameters) | restockai-work/outputs | Raghad (feature preparation by Ali) | Colab notebook code (first run), moved into src/dl.py | 2026-11-29 |
| dl_history_v1.png (loss curves of config C: validation run with early stopping, and the final refit) | restockai-work/outputs | Raghad (feature preparation by Ali) | Colab notebook code (first run) | 2026-11-29 |
| dl_run_log_v1.csv (4 rows: runs A, B, C and C_refit with best epoch, validation loss, validation count-family MAE and WAPE, minutes; a run of src/dl.py appends C_script_ rows) | restockai-work/outputs | Raghad (feature preparation by Ali) | Colab notebook code (first run) | 2026-11-29 |
| xgb_tuning_v1.csv (6 rows; hyperparameters, best tree count, validation count-family MAE and WAPE, fit time, elapsed time, status and errors) | restockai-work/outputs | Nour | notebooks/08_xgb_tuning_nour.ipynb using src/xgb.py | 2026-12-08 |
| xgb_tuning_validation_v1.csv (16 rows; 15 families + COUNT_OVERALL; 142,411 eligible validation rows, 101,562 count-family rows; selected config S6) | restockai-work/outputs | Nour | notebooks/08_xgb_tuning_nour.ipynb using src/xgb.py and src/evaluate.py | 2026-12-08 |
| xgb_tuning_selection_v1.json (selected config S6, fixed tree count 582, hyperparameters, validation metrics, feature list, row counts, seed and tuning times) | restockai-work/outputs | Nour | notebooks/08_xgb_tuning_nour.ipynb | 2026-12-08 |
| xgb_predictions_v1.parquet (374,738 rows; validation 142,411 from the fit-only model + test 232,327 from the refit model; columns: date, store_nbr, item_nbr, prediction, target; prediction float64, clipped at 0) | restockai-work/outputs | Leen | src/xgb.py | 2026-12-08 |
| xgb_metrics_v1.csv (31 rows; validation 16 + test 15; columns: period, family, unit_type, rows, MAE, WAPE_percent; includes COUNT_OVERALL for each period; scored using src/evaluate.py) | restockai-work/outputs | Leen | src/xgb.py | 2026-12-08 |
| xgb_model_v1.json (final refit model; SET_B, reg:absoluteerror, max_depth 8, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, fixed 582 trees, seed 42, XGBoost 3.4.1) | restockai-work/outputs | Leen | src/xgb.py | 2026-12-08 |
| lgbm_quantiles_stub_v1.parquet (STUB: synthetic placeholder, not a model forecast. q10 = 0.8 x q50, q90 = 1.2 x q50. Columns date, store_nbr, item_nbr, family, perishable, q10, q50, q90; 374,738 rows) | restockai-work/outputs | Fatima and Zahraa | src/lgbm_quantiles.py --stub | 2026-12-08 |
| lgbm_quantiles_raw_v1.parquet (raw q10/q90 model outputs, no correction or clipping. Columns date, store_nbr, item_nbr, q10_raw, q90_raw; 374,738 rows) | restockai-work/outputs | Fatima and Zahraa | src/lgbm_quantiles.py | 2026-12-08 |
| lgbm_quantiles_v1.parquet (final table: q50 = T10, q10 = min(max(q10_raw, 0), q50), q90 = max(q90_raw, q50, 0). Columns date, store_nbr, item_nbr, family, perishable, q10, q50, q90; 374,738 rows) | restockai-work/outputs | Fatima and Zahraa | src/lgbm_quantiles.py | 2026-12-08 |
| lgbm_q10_model_v1.txt (set B, objective quantile, alpha 0.1, T10 chosen settings, 1,186 trees, refit on fit + validation, seed 42) | restockai-work/outputs | Fatima and Zahraa | src/lgbm_quantiles.py | 2026-12-08 |
| lgbm_q90_model_v1.txt (set B, objective quantile, alpha 0.9, T10 chosen settings, 1,491 trees, refit on fit + validation, seed 42) | restockai-work/outputs | Fatima and Zahraa | src/lgbm_quantiles.py | 2026-12-08 |
| lgbm_quantiles_metrics_v1.csv (raw and final metrics, validation and test, COUNT_OVERALL and per family. Columns period, version, family, unit_type, rows, metric, value; 558 rows) | restockai-work/outputs | Fatima and Zahraa | src/quantiles.py | 2026-12-08 |
| lgbm_quantiles_run_log_v1.csv (per quantile: alpha, trees, validation quantile loss, fit and refit minutes; 2 rows) | restockai-work/outputs | Fatima and Zahraa | src/lgbm_quantiles.py | 2026-12-08 |
| orders_v1.parquet (374,738 rows; validation 142,411 + test 232,327; 12 columns: date, store_nbr, item_nbr, family, perishable, q10, q50, q90, stock_on_hand, stock_source, rule_used, order_qty; sorted by date, store_nbr, item_nbr; DEMO: stock_mode="demo_zero", policy perishable q50 / nonperishable q90, count families rounded up, kg and mixed not rounded; q10/q50/q90 copied unchanged from lgbm_quantiles_v1.parquet) | restockai-work/outputs | Leen | Stage B run on commit 1717b79: src/decision.py recommend_orders + save_orders with stock_mode="demo_zero" (not a notebook) | 2026-12-11 |
| model_comparison_overall_v1.csv (5 rows, 12 columns; overall comparison of seasonal naive, LightGBM, XGBoost, MLP v1 and MLP v2, validation and test) | restockai-work/outputs | Raghad | notebooks/11_model_comparison_t14.ipynb | 2026-12-13 |
| model_comparison_by_family_v1.csv (155 rows, 7 columns; per-family comparison of the five point models) | restockai-work/outputs | Raghad | notebooks/11_model_comparison_t14.ipynb | 2026-12-13 |
| model_comparison_v1.png (chart of validation and test count-family WAPE per model) | restockai-work/outputs | Raghad | notebooks/11_model_comparison_t14.ipynb | 2026-12-13 |

T14 reuses saved predictions; it creates no new model predictions.
