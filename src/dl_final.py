"""T18 task 12 (Ali): refit the winning config and score the test period once.
Path A only. Never imported or called by src/dl_tune.py or by the tuning cells of notebook 09."""
import os

import pandas as pd

from src import config, dl

WINNER = "D"                 # T18 decision (task 10): Path A, winner D
SEED = 42                    # the selection seed
FROZEN_EPOCHS = 9            # best epoch of D_attempt1 (seed 42), counted from 1
EXPECTED_VAL_ROWS = 142_411
EXPECTED_TEST_ROWS = 232_327


def v2_paths():
    """The four v2 output files. The v1 paths (config.DL_*) are never used here."""
    return {"predictions": config.DL_PREDICTIONS_V2, "metrics": config.DL_METRICS_V2,
            "model": config.DL_MODEL_V2, "history": config.DL_HISTORY_V2}


def write_guard(paths):
    """Runs FIRST, before any data is loaded or any training starts.
    1) No output path may be a v1 path.  2) If any v2 file already exists, stop:
    the test is scored once, so there is no overwrite option."""
    v1 = {config.DL_PREDICTIONS, config.DL_METRICS, config.DL_MODEL,
          config.DL_HISTORY, config.DL_RUN_LOG}
    clash = [p for p in paths.values() if p in v1]
    assert not clash, f"output path is a v1 file: {clash}"
    existing = [p for p in paths.values() if os.path.exists(p)]
    if existing:
        raise FileExistsError("v2 files already exist, nothing was run "
                              "(the test is scored once): " + ", ".join(existing))
    for p in paths.values():
        os.makedirs(os.path.dirname(p), exist_ok=True)


def load_tables():
    """Load ALL rows and split them with the shared rule (dl.make_tables).
    This is the only T18 code that reads the test period."""
    df = pd.read_parquet(config.FEATURES)
    fit_df, val_df, test_df, refit_df = dl.make_tables(df)

    # 1) Row counts: the agreed scored rows
    assert len(val_df) == EXPECTED_VAL_ROWS, f"validation rows: {len(val_df)}"
    assert len(test_df) == EXPECTED_TEST_ROWS, f"test rows: {len(test_df)}"

    # 2) The refit rows are fit + validation, and never test
    assert len(refit_df) == len(fit_df) + len(val_df), "refit rows are not fit + validation"
    assert pd.to_datetime(refit_df["date"]).max() <= pd.Timestamp(config.VAL_END), "test rows in refit"

    # 3) Same scored rows as the baseline (same check as T13's run_final)
    bp = pd.read_parquet(config.BASELINE_PREDICTIONS)
    scored = pd.concat([val_df[dl.KEYS], test_df[dl.KEYS]], ignore_index=True)
    assert not scored.duplicated().any(), "duplicate scored keys"
    merged = scored.merge(bp[dl.KEYS], on=dl.KEYS, how="outer", indicator=True)
    assert len(merged) == len(bp) and (merged["_merge"] == "both").all(), \
        "scored keys differ from the baseline"

    print("tables: fit", len(fit_df), "| validation", len(val_df),
          "| test", len(test_df), "| refit", len(refit_df))
    return fit_df, val_df, test_df, refit_df


def prepare_refit(refit_df, test_df):
    """Learn the preparation from fit + validation rows only (refit_df),
    then apply it, frozen, to the test rows. Nothing is learned from test."""
    stats_r = dl.fit_prep(refit_df)
    X_refit, y_refit = dl.apply_prep(refit_df, stats_r)
    X_test, _ = dl.apply_prep(test_df, stats_r)
    card_r = dl.cardinalities(stats_r)
    n_numeric = X_refit["numeric"].shape[1]

    assert n_numeric == 13, f"expected 13 numeric inputs, got {n_numeric}"
    assert len(X_test["numeric"]) == EXPECTED_TEST_ROWS, "test rows lost in preparation"

    unseen = {k: int((X_test[k] == 0).sum()) for k in dl.CATEGORY_KEYS}
    print("numeric inputs:", n_numeric, "| cardinalities:", card_r)
    print("test rows with a category unseen in fit + validation (index 0):", unseen)
    return X_refit, y_refit, X_test, card_r, n_numeric


def refit_and_test_once():
    """Path A, task 12: refit D with seed 42 for exactly 9 epochs, score the test ONCE,
    write the four v2 files. Validation predictions come from a model trained on fit rows
    only (as in T13), so they are out-of-sample. Run only after Raghad's explicit approval."""
    import time
    import tensorflow as tf
    import matplotlib.pyplot as plt
    from src import dl_log

    # 1) Guards, BEFORE any data is loaded
    paths = v2_paths()
    write_guard(paths)
    assert tf.config.list_physical_devices("GPU"), "no GPU: the final run must use the T4"
    log = dl_log.BudgetLog(config.DL_RUN_LOG_V2, budget_minutes=dl.BUDGET_TOTAL_MIN)
    used_before = log.used_minutes()
    assert log.can_start(), "60-minute budget already spent"
    cfg = dl.CONFIGS[WINNER]

    # 2) Tables: the only read of the test period in T18
    fit_df, val_df, test_df, refit_df = load_tables()
    bm = pd.read_csv(config.BASELINE_METRICS)

    # 3) Validation predictions: D trained on fit rows only, seed 42 (out-of-sample, as in T13)
    stats = dl.fit_prep(fit_df)
    X_fit, y_fit = dl.apply_prep(fit_df, stats)
    X_val, y_val = dl.apply_prep(val_df, stats)
    model_v, hist_v, best_epoch, min_v = dl.train_validation_run(
        cfg, X_fit, y_fit, X_val, y_val, dl.cardinalities(stats), X_fit["numeric"].shape[1],
        seed=SEED)
    assert not hist_v.time_limit_reached, "validation run stopped by the time limit"
    val_pred = dl.to_units(model_v, X_val)
    val_metrics = dl.score_predictions(val_df, val_pred, "validation")
    print("validation run: best epoch", best_epoch, "| frozen epochs for the refit:", FROZEN_EPOCHS)
    if best_epoch != FROZEN_EPOCHS:
        print("NOTE: best epoch differs from D_attempt1 (GPU runs are not perfectly repeatable). "
              "The refit still uses", FROZEN_EPOCHS, "as decided.")

    # 4) Refit on fit + validation: D, seed 42, exactly 9 epochs
    X_refit, y_refit, X_test, card_r, n_numeric = prepare_refit(refit_df, test_df)
    model_r, hist_r, min_r = dl.train_refit(cfg, X_refit, y_refit, card_r, n_numeric,
                                            FROZEN_EPOCHS, seed=SEED)
    assert len(hist_r.history["loss"]) == FROZEN_EPOCHS and not hist_r.time_limit_reached

    # 5) THE TEST: predicted and scored ONCE
    test_pred = dl.to_units(model_r, X_test)
    test_metrics = dl.score_predictions(test_df, test_pred, "test")

    # 6) Checks: same rows and same layout as the baseline (and v1)
    final = pd.concat([dl.predictions_table(val_df, val_pred),
                       dl.predictions_table(test_df, test_pred)], ignore_index=True)
    metrics = pd.concat([val_metrics, test_metrics], ignore_index=True)
    assert len(final) == EXPECTED_VAL_ROWS + EXPECTED_TEST_ROWS, f"prediction rows: {len(final)}"
    assert final.isna().sum().sum() == 0 and (final["prediction"] >= 0).all()
    assert list(metrics.columns) == list(bm.columns), "metrics layout differs from the baseline"
    assert list(zip(metrics["period"], metrics["family"])) == list(zip(bm["period"], bm["family"]))

    # 7) Write the four v2 files (only now, at the very end)
    final.to_parquet(paths["predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    model_r.save(paths["model"])

    vl, rl = hist_v.history["val_loss"], hist_r.history["loss"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    e1 = list(range(1, len(vl) + 1))
    ax[0].plot(e1, hist_v.history["loss"], marker="o", label="fit loss")
    ax[0].plot(e1, vl, marker="o", label="validation loss")
    ax[0].axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch {best_epoch}")
    ax[0].set_title(f"Config {WINNER}, validation run (early stopping)")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("L1 loss on log1p(target)")
    ax[0].legend()
    e2 = list(range(1, len(rl) + 1))
    ax[1].plot(e2, rl, marker="o", color="tab:green", label="fit loss (fit + validation rows)")
    ax[1].set_xticks(e2)
    ax[1].set_title(f"Config {WINNER}, final refit (frozen at {FROZEN_EPOCHS} epochs)")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(paths["history"], dpi=120)
    plt.close(fig)

    # 8) Summary
    train_min = min_v + min_r
    ov = metrics[metrics["family"] == "COUNT_OVERALL"].set_index("period")
    print(f"training minutes: validation {min_v:.2f} | refit {min_r:.2f} | total {train_min:.2f}"
          f" | budget used incl. tuning {used_before + train_min:.2f} of {dl.BUDGET_TOTAL_MIN}")
    print(f"COUNT_OVERALL WAPE: validation {ov.loc['validation', 'WAPE_percent']:.4f}"
          f" | test {ov.loc['test', 'WAPE_percent']:.4f}")
    for p in paths.values():
        print("written:", p)
    return metrics
