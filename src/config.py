# One place for shared paths, so nobody hardcodes them in notebooks.
# Everyone must have the shared folders as shortcuts in My Drive with these exact names.
RAW = "/content/drive/MyDrive/restockai-raw"        # original data, read-only
WORK = "/content/drive/MyDrive/restockai-work"      # everything we generate
INTERIM = f"{WORK}/interim"                         # cleaned data
PROCESSED = f"{WORK}/processed"                     # features and splits
OUTPUTS = f"{WORK}/outputs"                         # predictions and metrics

SEED = 42  # fixed random seed so results can be repeated

# T4 additions
ZIP_PATH = f"{RAW}/favorita-grocery-sales-forecasting.zip"  # raw zip in Drive
LOCAL = "/content/favorita"  # Colab local disk only: wiped on reset, never Drive or GitHub

# versioned output names (one writer per file, see DATA.md)
SALES_SAMPLE = f"{INTERIM}/sales_sample_v1.parquet"
STORES_OUT = f"{INTERIM}/stores_v1.parquet"
ITEMS_OUT = f"{INTERIM}/items_v1.parquet"
HOLIDAYS_OUT = f"{INTERIM}/holidays_events_v1.parquet"

# T7 additions
SALES_CLEAN = f"{INTERIM}/sales_clean_v1.parquet"
SALES_QUARANTINE = f"{INTERIM}/sales_quarantine_v1.parquet"

# T8 additions
FEATURES = f"{PROCESSED}/features_v1.parquet"

# T9 additions: chronological fit, validation, and test periods
FIT_END = "2017-03-05"
VAL_START = "2017-03-06"
VAL_END = "2017-04-30"
TEST_START = "2017-05-01"
TEST_END = "2017-07-31"
BASELINE_PREDICTIONS = f"{OUTPUTS}/baseline_predictions_v1.parquet"
BASELINE_METRICS = f"{OUTPUTS}/baseline_metrics_v1.csv"

# T13 additions: deep model (MLP) files, version in the name
DL_RUNS = f"{INTERIM}/dl_runs"                      # per-run scratch files (one writer: Raghad)
DL_PREDICTIONS = f"{OUTPUTS}/dl_predictions_v1.parquet"
DL_METRICS = f"{OUTPUTS}/dl_metrics_v1.csv"
DL_MODEL = f"{OUTPUTS}/dl_model_v1.keras"
DL_HISTORY = f"{OUTPUTS}/dl_history_v1.png"
DL_RUN_LOG = f"{OUTPUTS}/dl_run_log_v1.csv"
# T18 tuning outputs (v2). v1 files from T13 are never overwritten.
DL_PREDICTIONS_V2 = f"{OUTPUTS}/dl_predictions_v2.parquet"
DL_METRICS_V2 = f"{OUTPUTS}/dl_metrics_v2.csv"
DL_MODEL_V2 = f"{OUTPUTS}/dl_model_v2.keras"
DL_HISTORY_V2 = f"{OUTPUTS}/dl_history_v2.png"
DL_RUN_LOG_V2 = f"{OUTPUTS}/dl_run_log_v2.csv"

# T10 additions
LGBM_PREDICTIONS = f"{OUTPUTS}/lgbm_predictions_v1.parquet"
LGBM_METRICS = f"{OUTPUTS}/lgbm_metrics_v1.csv"
LGBM_MODEL = f"{OUTPUTS}/lgbm_model_v1.txt"

# T17 additions
XGB_PREDICTIONS = f"{OUTPUTS}/xgb_predictions_v1.parquet"
XGB_METRICS = f"{OUTPUTS}/xgb_metrics_v1.csv"
XGB_MODEL = f"{OUTPUTS}/xgb_model_v1.json"

# T11 additions: quantile forecasts (q10, q50, q90)
LGBM_QUANTILES_STUB = f"{OUTPUTS}/lgbm_quantiles_stub_v1.parquet"      # STUB: synthetic placeholder
LGBM_QUANTILES_RAW = f"{OUTPUTS}/lgbm_quantiles_raw_v1.parquet"        # raw model outputs, never overwritten by final
LGBM_QUANTILES = f"{OUTPUTS}/lgbm_quantiles_v1.parquet"                # final table (correction applied)
LGBM_Q10_MODEL = f"{OUTPUTS}/lgbm_q10_model_v1.txt"
LGBM_Q90_MODEL = f"{OUTPUTS}/lgbm_q90_model_v1.txt"
LGBM_QUANTILES_METRICS = f"{OUTPUTS}/lgbm_quantiles_metrics_v1.csv"    # raw and final metrics, long format
LGBM_QUANTILES_RUN_LOG = f"{OUTPUTS}/lgbm_quantiles_run_log_v1.csv"    # tree counts, validation metric, minutes
