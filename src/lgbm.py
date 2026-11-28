"""T10: LightGBM point forecast."""

import argparse
import os

import lightgbm as lgb
import pandas as pd

from src.config import FEATURES, LGBM_METRICS, LGBM_PREDICTIONS, SEED
from src.evaluate import eligible_rows, score_period
from src.split import split_by_date

SET_A = [
    "lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_mean_28",
    "weekday", "day_of_month", "month", "week_of_year",
    "hol_national_dayoff", "hol_national_shopping", "hol_local",
    "quake_period", "onpromotion", "family", "class", "perishable",
]
SET_B = SET_A + ["store_nbr"]

START_PARAMS = {
    "objective": "regression_l1",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "n_estimators": 2000,
    "seed": SEED,
}


def prepare(data, fill_promo=True):
    """Step 2 NaN rule. onpromotion is NaN only on zero-filled rows (target 0),
    so NaN would leak the answer: it becomes 0 (no promotion)."""
    data = data.copy()
    nan_promo = data["onpromotion"].isna()
    print(f"NaN onpromotion rows: {nan_promo.sum():,} "
          f"(target 0: {(data.loc[nan_promo, 'target'] == 0).sum():,})")
    if fill_promo:
        data["onpromotion"] = data["onpromotion"].fillna(0)
    data["store_nbr"] = data["store_nbr"].astype("category")
    return data


def train(fit, validation, features, params, fill_promo=True):
    """Step 3: fit on fit rows, early stopping on scored validation rows."""
    assert not fit["fill_after_last_train"].any(), "flagged rows in fit"
    fit = prepare(fit, fill_promo)
    validation = eligible_rows(prepare(validation, fill_promo))
    model = lgb.LGBMRegressor(**params)
    model.fit(
        fit[features], fit["target"],
        eval_set=[(validation[features], validation["target"])],
        callbacks=[lgb.early_stopping(50)],
    )
    return model


def predict(model, data, features, fill_promo=True):
    """Predict the scored rows, clipped at 0 because demand is never negative."""
    data = eligible_rows(prepare(data, fill_promo))
    data["prediction"] = model.predict(data[features]).clip(0, None)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing output files",
    )
    args = parser.parse_args()

    if not os.path.isfile(FEATURES):
        raise FileNotFoundError(FEATURES)

    for path in (LGBM_PREDICTIONS, LGBM_METRICS):
        if os.path.exists(path) and not args.overwrite:
            raise FileExistsError(
                f"{path} already exists. Use --overwrite to replace it."
            )

    df = pd.read_parquet(FEATURES)
    fit, validation, _ = split_by_date(df)    # test is scored only in step 7

    model = train(fit, validation, SET_B, START_PARAMS)
    print("Best iteration:", model.best_iteration_)

    scored = predict(model, validation, SET_B)
    metrics = score_period(scored, "validation")
    print(metrics.to_string(index=False))

    # same columns and types as the baseline predictions (prepare made store_nbr a category)
    predictions = scored[
        ["date", "store_nbr", "item_nbr", "prediction", "target"]
    ].reset_index(drop=True)
    predictions["store_nbr"] = predictions["store_nbr"].astype(df["store_nbr"].dtype)

    os.makedirs(os.path.dirname(LGBM_METRICS), exist_ok=True)
    predictions.to_parquet(LGBM_PREDICTIONS, index=False)
    metrics.to_csv(LGBM_METRICS, index=False)

    print(f"\nPredictions saved to: {LGBM_PREDICTIONS} ({len(predictions):,} rows)")
    print(f"Metrics saved to: {LGBM_METRICS}")


if __name__ == "__main__":
    main()
