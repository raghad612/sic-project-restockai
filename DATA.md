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
| dl_predictions_v2.parquet (2.9 MB, 374,738 rows; validation 142,411 from the validation-prediction model D_valpred_attempt1, trained on fit rows only + test 232,327 from the refit model of config D; columns: date, store_nbr, item_nbr, prediction, target; clipped at 0) | restockai-work/outputs | Ali (tuning workflow by Raghad) | src/dl_final.py (refit_and_test_once) | 2026-12-12 |
| dl_metrics_v2.csv (31 rows; validation 16 + test 15; columns: period, family, unit_type, rows, MAE, WAPE_percent; includes COUNT_OVERALL for each period; re-scored with src/evaluate.py, largest difference 7.1e-15 in WAPE) | restockai-work/outputs | Ali (tuning workflow by Raghad) | src/dl_final.py (refit_and_test_once) | 2026-12-12 |
| dl_model_v2.keras (0.58 MB, refit model of config D: MLP with embeddings for family, class, store, day of week, month + 13 numeric inputs, Dense 256-128, dropout 0.2, Adam learning rate 0.0005, batch 1024, frozen at 9 epochs, seed 42, 41,716 parameters) | restockai-work/outputs | Ali (tuning workflow by Raghad) | src/dl_final.py (refit_and_test_once) | 2026-12-12 |
| dl_history_v2.png (loss curves of config D: validation-prediction run with early stopping, and the final refit frozen at 9 epochs) | restockai-work/outputs | Ali (tuning workflow by Raghad) | src/dl_final.py (refit_and_test_once) | 2026-12-12 |
| dl_run_log_v2.csv (8 rows, 14 columns: T18 attempts C_ref, D, E, F, G with seed 42, D with seeds 43 and 44, and D_valpred_attempt1; run_id, config, seed, status, start and end time, epochs run, best epoch, best validation loss, validation count-family MAE and WAPE, minutes, GPU, note; append only) | restockai-work/outputs | Ali (tune_one by Raghad) | src/dl_log.py (BudgetLog), written by Colab runs of src/dl_tune.py and by src/dl_final.py | 2026-12-11 (last row 2026-12-12) |
| dl_finalization_log_v2.csv (1 row: D_refit_attempt1, config D, seed 42, frozen 9 epochs, 9 run, 0.83 minutes, test_scored True; separate from the tuning log, not in the tuning budget) | restockai-work/outputs | Ali | src/dl_final.py (refit_and_test_once) | 2026-12-12 |
