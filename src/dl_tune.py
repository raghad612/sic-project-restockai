"""Validation-only MLP tuning for T18."""

import time
import numpy as np
import pandas as pd
import tensorflow as tf
import copy

from src import config, dl, evaluate


EXPECTED_VAL_ROWS = 142_411
EXPECTED_COUNT_ROWS = 101_562
PATIENCE = 3
DEFAULT_MAX_EPOCHS = 30


def load_fit_val_rows():
    """Load only dates through validation end; exclude test-period rows."""
    val_end = pd.Timestamp(config.VAL_END)

    df = pd.read_parquet(
        config.FEATURES,
        filters=[("date", "<=", val_end)]
    )

    max_date = pd.to_datetime(df["date"]).max()
    assert max_date <= val_end, (
        f"Test-period rows loaded: max date is {max_date}"
    )

    fit_df, val_df, test_df, refit_df = dl.make_tables(df)

    assert test_df.empty, (
        f"Expected an empty test partition, got {len(test_df)} rows"
    )
    assert len(val_df) == EXPECTED_VAL_ROWS, (
        f"Expected {EXPECTED_VAL_ROWS} validation rows, got {len(val_df)}"
    )

    return fit_df, val_df, refit_df


def prepare_validation_data():
    """Prepare fit and validation data using fit-only preprocessing."""
    fit_df, val_df, refit_df = load_fit_val_rows()

    # Fit preprocessing statistics on fit data only.
    stats = dl.fit_prep(fit_df)

    # Apply the same fitted statistics to both datasets.
    X_fit, y_fit = dl.apply_prep(fit_df, stats)
    X_val, y_val = dl.apply_prep(val_df, stats)

    # Verify validation row counts and target alignment.
    assert len(val_df) == EXPECTED_VAL_ROWS
    assert len(y_fit) == len(fit_df)
    assert len(y_val) == len(val_df)

    # Count-family rows exclude kg and mixed families.
    non_count_families = evaluate.KG_FAMILIES | evaluate.MIXED_FAMILIES
    count_mask = ~val_df["family"].isin(non_count_families)
    count_rows = int(count_mask.sum())

    assert count_rows == EXPECTED_COUNT_ROWS, (
        f"Expected {EXPECTED_COUNT_ROWS} count-family rows, "
        f"got {count_rows}"
    )

    card = dl.cardinalities(stats)
    n_numeric = X_fit["numeric"].shape[1]

    return {
        "fit_df": fit_df,
        "val_df": val_df,
        "refit_df": refit_df,
        "stats": stats,
        "X_fit": X_fit,
        "y_fit": y_fit,
        "X_val": X_val,
        "y_val": y_val,
        "card": card,
        "n_numeric": n_numeric,
        "count_rows": count_rows,
    }

def validate_tuning_inputs(run_id, config_name, seed):
    """Validate a T18 tuning attempt before any training starts."""

    allowed_configs = {"C_ref", "D", "E", "F", "G"}

    if config_name not in allowed_configs:
        raise ValueError(
            f"Invalid T18 configuration: {config_name}"
        )

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    if seed <= 0:
        raise ValueError("seed must be positive")

    config_key = "C" if config_name == "C_ref" else config_name

    return config_key, copy.deepcopy(dl.CONFIGS[config_key])
