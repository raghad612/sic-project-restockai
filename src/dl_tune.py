"""Validation-only MLP tuning for T18."""

import time
import numpy as np
import pandas as pd
import tensorflow as tf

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
