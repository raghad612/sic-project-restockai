
"""Validation-only MLP tuning for T18."""

import time
import copy

import pandas as pd
import tensorflow as tf

from src import config, dl, evaluate


EXPECTED_VAL_ROWS = 142_411
EXPECTED_COUNT_ROWS = 101_562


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


def tune_one(run_id, config_name, seed, prepared_data=None, max_epochs=None):
    """Run one validation-only T18 MLP tuning attempt."""

    _, config_dict = validate_tuning_inputs(
        run_id, config_name, seed
    )

    if max_epochs is not None:
        if (
            not isinstance(max_epochs, int)
            or isinstance(max_epochs, bool)
            or max_epochs <= 0
        ):
            raise ValueError("max_epochs must be a positive integer or None")

    # Reuse prepared data when supplied.
    if prepared_data is None:
        prepared_data = prepare_validation_data()

    # T18 requires a GPU. Never silently fall back to CPU.
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError(
            "No GPU detected. T18 training requires a GPU."
        )

    gpu = tf.config.experimental.get_device_details(gpus[0]).get(
        "device_name", "GPU"
    )

    # Extract the fixed fit and validation data.
    X_fit = prepared_data["X_fit"]
    y_fit = prepared_data["y_fit"]
    X_val = prepared_data["X_val"]
    y_val = prepared_data["y_val"]
    val_df = prepared_data["val_df"]
    card = prepared_data["card"]
    n_numeric = prepared_data["n_numeric"]

    # Check the supplied data before training.
    assert len(val_df) == EXPECTED_VAL_ROWS
    assert len(X_val["numeric"]) == EXPECTED_VAL_ROWS
    assert len(y_val) == EXPECTED_VAL_ROWS
    assert prepared_data["count_rows"] == EXPECTED_COUNT_ROWS

    # Record the attempt start time in UTC.
    start_time = pd.Timestamp.now(tz="UTC")
    train_start = time.time()

    model = None
    hist = None
    best_epoch = None
    best_val_loss = None
    epochs_run = 0
    val_count_mae = None
    val_count_wape = None
    train_minutes = 0.0
    note = ""
    training_call_completed = False

    try:
        model, hist, best_epoch, train_minutes = dl.train_validation_run(
            config_dict,
            X_fit,
            y_fit,
            X_val,
            y_val,
            card,
            n_numeric,
            max_minutes=dl.BUDGET_RUN_MIN,
            seed=seed,
            max_epochs=max_epochs,
        )

        training_call_completed = True

        epochs_run = len(hist.history["loss"])
        best_val_loss = float(min(hist.history["val_loss"]))

        if hist.time_limit_reached:
            status = "stopped_time"
            note = "Time limit reached; metrics excluded from selection."

        else:
            predictions = dl.to_units(model, X_val)

            metrics = dl.score_predictions(
                val_df, predictions, "validation"
            )

            count_metric = metrics.loc[
                metrics["family"] == "COUNT_OVERALL"
            ]

            assert len(count_metric) == 1, (
                "Expected exactly one COUNT_OVERALL metric row."
            )

            val_count_mae = float(count_metric.iloc[0]["MAE"])
            val_count_wape = float(
                count_metric.iloc[0]["WAPE_percent"]
            )

            status = "completed"

    except Exception as exc:
        status = "failed"

        # If training itself failed, conservatively record elapsed time.
        # If training completed and scoring failed, retain training time only.
        if not training_call_completed:
            train_minutes = max(
                train_minutes,
                (time.time() - train_start) / 60,
            )

        # Failed attempts must not retain selection metrics.
        val_count_mae = None
        val_count_wape = None

        note = f"{type(exc).__name__}: {exc}"

    finally:
        end_time = pd.Timestamp.now(tz="UTC").isoformat()

        if model is not None:
            del model

        tf.keras.backend.clear_session()

    return {
        "run_id": run_id,
        "config": config_name,
        "seed": seed,
        "status": status,
        "start_time": start_time.isoformat(),
        "end_time": end_time,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_count_mae": val_count_mae,
        "val_count_wape": val_count_wape,
        "train_minutes": float(train_minutes),
        "gpu": gpu,
        "note": note,
    }
