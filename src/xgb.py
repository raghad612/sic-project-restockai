"""T17: XGBoost point forecast, on the same rows, features and scoring as T10."""

import argparse
import os
import time

import pandas as pd
import xgboost as xgb

from src.config import (
    BASELINE_PREDICTIONS,
    FEATURES,
    SEED,
    TEST_END,
    TEST_START,
    VAL_END,
    VAL_START,
    XGB_METRICS,
    XGB_MODEL,
    XGB_PREDICTIONS,
)
from src.evaluate import KG_FAMILIES, MIXED_FAMILIES, eligible_rows, score_period
from src.lgbm import SET_B, prepare
from src.split import split_by_date

# Checked in Colab with xgboost 3.4.1 (step 2, 50 trees on 5% of fit rows):
# reg:absoluteerror exists, early_stopping_rounds goes in the constructor,
# best_iteration is 0-based, and predict() already stops at the best iteration.
# The same fit used tree_method="hist" with enable_categorical=True on store_nbr,
# family and class as pandas categories and ran without error (as did all Stage 2
# and 3 fits). It was not tested separately, e.g. against enable_categorical=False.
# The check also found that class has different category lists per period, hence
# shared_categories().

CAT_COLS = ["store_nbr", "family", "class"]
MAX_TREES = 1500
EARLY_STOPPING_ROUNDS = 50  # same patience as T10

# same scored rows as the baseline (T9/T10)
EXPECTED_ROWS = {"validation": 142_411, "test": 232_327}
EXPECTED_COUNT_ROWS = {"validation": 101_562, "test": 165_512}

BASE_PARAMS = {
    "objective": "reg:absoluteerror",
    "tree_method": "hist",
    "enable_categorical": True,
    "n_estimators": MAX_TREES,
    "random_state": SEED,
}

# Stage 3 freeze. Stage 2 (Nour) chose setting S6 on validation count-family WAPE only
# (xgb_tuning_selection_v1.json in restockai-work/outputs). Its early-stopped model kept
# 582 trees: n_trees(model) = best_iteration + 1. No retuning after this point.
CHOSEN_PARAMS = {
    "max_depth": 8,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}
FROZEN_TREES = 582
EXPECTED_VAL_WAPE = 40.720759  # Stage 2 validation count-family WAPE (file: 40.72075947019047)
# Our choice, not set by the Issue: Raghad asked to stop if the difference is "more than a
# few hundredths of a percentage point". 0.03 allows small GPU drift (an MLP rerun drifted
# about 0.01) but catches real mistakes (S2, the next-best setting, was 0.11 worse).
# Accepted by Zahraa in the PR #43 review. The run prints the exact difference.
VAL_WAPE_TOLERANCE = 0.03  # percentage points

KEY_COLUMNS = ["date", "store_nbr", "item_nbr"]
PERIODS = {"validation": (VAL_START, VAL_END), "test": (TEST_START, TEST_END)}


def shared_categories(fit, validation):
    """One category list per column, built from fit + validation rows.
    Tables built separately get different lists (class: fit 79, validation 78,
    test 76 values), and then the same code means a different class."""
    return {
        col: sorted(pd.concat([fit[col], validation[col]]).dropna().astype(object).unique())
        for col in CAT_COLS
    }


def prepare_xgb(data, categories):
    """T10 rules (onpromotion NaN = 0), then the shared category lists."""
    data = prepare(data)
    for col in CAT_COLS:
        before = data[col].isna()
        data[col] = data[col].astype(object).astype(pd.CategoricalDtype(categories[col]))
        unseen = data[col].isna() & ~before
        if unseen.any():
            raise ValueError(
                f"{unseen.sum():,} rows have a {col} value outside the shared list"
            )
    return data


def make_model(params, device, **extra):
    """XGBRegressor with the base settings, one setting on top, and the device."""
    return xgb.XGBRegressor(**{**BASE_PARAMS, **params, **extra, "device": device})


def train(fit, validation, features, params, categories, device="cpu"):
    """Fit on fit rows, early stopping on scored validation rows.
    Returns the model and the fit time in seconds."""
    assert not fit["fill_after_last_train"].any(), "flagged rows in fit"
    fit = prepare_xgb(fit, categories)
    validation = eligible_rows(prepare_xgb(validation, categories))
    model = make_model(params, device, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    start = time.perf_counter()
    model.fit(
        fit[features], fit["target"],
        eval_set=[(validation[features], validation["target"])],
        verbose=100,
    )
    return model, time.perf_counter() - start


def n_trees(model):
    """Tree count for the refit: best_iteration is 0-based in xgboost."""
    return model.best_iteration + 1


def predict(model, data, features, categories):
    """Predict the scored rows, clipped at 0 because demand is never negative.
    With early stopping, predict() uses the trees up to best_iteration."""
    data = eligible_rows(prepare_xgb(data, categories))
    # float64, the same type as LightGBM's predictions (xgboost returns float32)
    data["prediction"] = model.predict(data[features]).astype("float64").clip(0, None)
    return data


def refit(data, features, params, trees, categories, device="cpu"):
    """Fit with a fixed tree count: no early stopping and no validation eval_set.
    Used for the fit-only validation model and the fit + validation refit."""
    assert not data["fill_after_last_train"].any(), "flagged rows in refit"
    data = prepare_xgb(data, categories)
    model = make_model(params, device, n_estimators=trees)
    model.fit(data[features], data["target"], verbose=False)
    return model


def check_rows(metrics, name):
    """Scored rows must equal the baseline's."""
    period = metrics.loc[metrics["period"] == name]
    total = period.loc[period["family"] != "COUNT_OVERALL", "rows"].sum()
    count = period.loc[period["family"] == "COUNT_OVERALL", "rows"].item()
    assert total == EXPECTED_ROWS[name], f"{name}: {total:,} scored rows"
    assert count == EXPECTED_COUNT_ROWS[name], f"{name}: {count:,} count-family rows"


def check_scored(scored, name):
    """Checks on the predicted rows themselves, before any scoring:
    row counts, count-family row counts, no missing and no negative predictions."""
    families = scored["family"].astype(str).str.strip().str.upper()
    count_rows = (~families.isin(KG_FAMILIES | MIXED_FAMILIES)).sum()
    assert len(scored) == EXPECTED_ROWS[name], f"{name}: {len(scored):,} scored rows"
    assert count_rows == EXPECTED_COUNT_ROWS[name], f"{name}: {count_rows:,} count-family rows"
    assert scored["prediction"].notna().all(), f"{name}: missing predictions"
    assert scored["prediction"].min() >= 0, f"{name}: negative predictions"
    print(f"{name}: {len(scored):,} rows ({count_rows:,} count-family), "
          "no missing or negative predictions")


def key_table(data):
    """(date, store_nbr, item_nbr) with plain types, sorted, for comparing row sets."""
    keys = pd.DataFrame({
        "date": pd.to_datetime(data["date"]),
        "store_nbr": data["store_nbr"].astype("int64"),
        "item_nbr": data["item_nbr"].astype("int64"),
    })
    return keys.sort_values(KEY_COLUMNS).reset_index(drop=True)


def check_keys(scored, baseline, name):
    """The scored rows must be exactly the baseline's rows for this period."""
    start, end = PERIODS[name]
    dates = pd.to_datetime(baseline["date"])
    expected = key_table(baseline.loc[dates.between(start, end)])
    assert key_table(scored).equals(expected), f"{name}: keys differ from the baseline"
    print(f"{name}: keys match the baseline ({len(expected):,} rows)")


def check_validation_wape(metrics):
    """Stop before the refit if the frozen model does not reproduce Stage 2."""
    wape = metrics.loc[metrics["family"] == "COUNT_OVERALL", "WAPE_percent"].item()
    diff = wape - EXPECTED_VAL_WAPE
    print(f"Validation count-family WAPE: {wape:.6f}% "
          f"(Stage 2: {EXPECTED_VAL_WAPE:.6f}%, difference {diff:+.6f} points)")
    if abs(diff) > VAL_WAPE_TOLERANCE:
        raise SystemExit(
            f"STOP: difference above {VAL_WAPE_TOLERANCE} points. Message Raghad before "
            "the refit. Nothing was refit, test was not predicted, nothing was saved."
        )


def main():
    # Stage 3 changes (Leen): Stage 2 ran early stopping to choose S6 and its tree count.
    # Here nothing reruns early stopping. The fit-only model is fitted with exactly
    # FROZEN_TREES trees (refit(), no eval_set) and must reproduce the Stage 2 validation
    # WAPE within VAL_WAPE_TOLERANCE, or the run stops before the refit. Before test is
    # scored, rows, count-family rows, missing/negative predictions and keys against the
    # baseline are checked. Test is scored once. --validation-only stops after the
    # validation check, writes nothing, and skips the output-file check.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing output files",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help='"cpu" or "cuda" (Colab GPU)',
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Stop after the validation check: no refit, no test, no files written",
    )
    args = parser.parse_args()

    for path in (FEATURES, BASELINE_PREDICTIONS):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    # --validation-only writes nothing, so it needs no --overwrite (PR #43 review)
    for path in (XGB_PREDICTIONS, XGB_METRICS, XGB_MODEL):
        if os.path.exists(path) and not args.overwrite and not args.validation_only:
            raise FileExistsError(
                f"{path} already exists. Use --overwrite to replace it."
            )

    baseline = pd.read_parquet(BASELINE_PREDICTIONS, columns=KEY_COLUMNS)
    df = pd.read_parquet(FEATURES)
    fit, validation, test = split_by_date(df)
    categories = shared_categories(fit, validation)

    # fit-only model with the frozen tree count: validation predictions
    start = time.perf_counter()
    model = refit(fit, SET_B, CHOSEN_PARAMS, FROZEN_TREES, categories, args.device)
    print(f"Fit-only model: {FROZEN_TREES} trees, {time.perf_counter() - start:.1f} s")
    val_scored = predict(model, validation, SET_B, categories)
    check_scored(val_scored, "validation")
    check_keys(val_scored, baseline, "validation")
    val_metrics = score_period(val_scored, "validation")
    check_rows(val_metrics, "validation")
    check_validation_wape(val_metrics)

    if args.validation_only:
        print("--validation-only: stopping here. No refit, test not predicted, nothing saved.")
        return

    # refit once on fit + validation (flagged rows out), same trees and categories
    refit_data = pd.concat(
        [fit, validation.loc[~validation["fill_after_last_train"]]],
        ignore_index=True,
    )
    start = time.perf_counter()
    final = refit(refit_data, SET_B, CHOSEN_PARAMS, FROZEN_TREES, categories, args.device)
    print(f"Final refit: {FROZEN_TREES} trees, {time.perf_counter() - start:.1f} s")

    # all checks on the test rows pass before test is scored, once
    test_scored = predict(final, test, SET_B, categories)
    check_scored(test_scored, "test")
    check_keys(test_scored, baseline, "test")
    test_metrics = score_period(test_scored, "test")

    metrics = pd.concat([val_metrics, test_metrics], ignore_index=True)
    check_rows(metrics, "validation")
    check_rows(metrics, "test")
    print(metrics.to_string(index=False))

    # same columns and types as the baseline and LightGBM predictions
    columns = ["date", "store_nbr", "item_nbr", "prediction", "target"]
    predictions = pd.concat(
        [val_scored[columns], test_scored[columns]], ignore_index=True
    )
    predictions["store_nbr"] = predictions["store_nbr"].astype(df["store_nbr"].dtype)

    os.makedirs(os.path.dirname(XGB_METRICS), exist_ok=True)
    predictions.to_parquet(XGB_PREDICTIONS, index=False)
    metrics.to_csv(XGB_METRICS, index=False)
    final.save_model(XGB_MODEL)

    print(f"\nPredictions saved to: {XGB_PREDICTIONS} ({len(predictions):,} rows)")
    print(f"Metrics saved to: {XGB_METRICS}")
    print(f"Model saved to: {XGB_MODEL}")

    # the saved model file loads and has the frozen tree count
    reloaded = xgb.XGBRegressor()
    reloaded.load_model(XGB_MODEL)
    assert reloaded.get_booster().num_boosted_rounds() == FROZEN_TREES, "saved model trees"
    print(f"Model file reloads with {FROZEN_TREES} trees")


if __name__ == "__main__":
    main()
