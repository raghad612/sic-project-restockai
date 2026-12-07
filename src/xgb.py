"""T17: XGBoost point forecast, on the same rows, features and scoring as T10."""

import argparse
import os
import time

import pandas as pd
import xgboost as xgb

from src.config import FEATURES, SEED, XGB_METRICS, XGB_MODEL, XGB_PREDICTIONS
from src.evaluate import eligible_rows, score_period
from src.lgbm import SET_B, prepare
from src.split import split_by_date

# Checked in Colab with xgboost 3.4.1 (step 2): reg:absoluteerror exists,
# early_stopping_rounds goes in the constructor, best_iteration is 0-based,
# and predict() already stops at the best iteration.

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

# Stage 2: the setting chosen on validation count-family WAPE. Set before running main().
CHOSEN_PARAMS = None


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
    """Refit on fit + validation with a fixed tree count, no early stopping."""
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


def main():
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
    args = parser.parse_args()

    if CHOSEN_PARAMS is None:
        raise SystemExit("CHOSEN_PARAMS is not set. Choose the setting in Stage 2 first.")

    if not os.path.isfile(FEATURES):
        raise FileNotFoundError(FEATURES)

    for path in (XGB_PREDICTIONS, XGB_METRICS, XGB_MODEL):
        if os.path.exists(path) and not args.overwrite:
            raise FileExistsError(
                f"{path} already exists. Use --overwrite to replace it."
            )

    df = pd.read_parquet(FEATURES)
    fit, validation, test = split_by_date(df)
    categories = shared_categories(fit, validation)

    # fit-only model: validation predictions and the tree count
    model, seconds = train(
        fit, validation, SET_B, CHOSEN_PARAMS, categories, args.device
    )
    trees = n_trees(model)
    print(f"Trees chosen on the fit-only model: {trees} ({seconds / 60:.1f} min)")
    val_scored = predict(model, validation, SET_B, categories)

    # refit once on fit + validation (flagged rows out), then score test once
    refit_data = pd.concat(
        [fit, validation.loc[~validation["fill_after_last_train"]]],
        ignore_index=True,
    )
    final = refit(refit_data, SET_B, CHOSEN_PARAMS, trees, categories, args.device)
    test_scored = predict(final, test, SET_B, categories)

    metrics = pd.concat(
        [score_period(val_scored, "validation"), score_period(test_scored, "test")],
        ignore_index=True,
    )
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


if __name__ == "__main__":
    main()
