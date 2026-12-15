"""T18 task 12 (Ali): refit the winning config and score the test period once.
Path A only. Never imported or called by src/dl_tune.py or by the tuning cells of notebook 09."""
import os

import pandas as pd

from src import config, dl

WINNER = "D"                 # T18 decision (task 10): Path A, winner D
SEED = 42                    # the selection seed
FROZEN_EPOCHS = 9            # best epoch of D_attempt1 (seed 42), counted from 1
OFFICIAL_D_VAL_WAPE = 41.273096   # D_attempt1, the official seed-42 result used for the decision
# The final refit is a finalization run, not a tuning attempt: it is NOT written to
# dl_run_log_v2.csv and its minutes are NOT counted in the 60-minute tuning budget.
# It is recorded here instead (append only, one row per attempt).
FINALIZATION_LOG = f"{config.OUTPUTS}/dl_finalization_log_v2.csv"
FINALIZATION_COLUMNS = ["run_id", "config", "seed", "frozen_epochs", "epochs_run", "status",
                        "start_time", "end_time", "train_minutes", "gpu", "test_scored", "note"]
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


def assert_test_not_scored():
    """Second lock on "test scored once": if the finalization record shows that a refit
    already scored the test (even if writing the v2 files failed afterwards), stop."""
    if os.path.exists(FINALIZATION_LOG):
        rec = pd.read_csv(FINALIZATION_LOG)
        assert list(rec.columns) == FINALIZATION_COLUMNS, "finalization log columns changed"
        done = rec[rec["test_scored"].astype(str) == "True"]
        if len(done):
            raise RuntimeError("the test was already scored by " + ", ".join(done["run_id"])
                               + ": nothing was run")


def record_finalization(row):
    """Append one finalization-run row (refit). Never rewritten, separate from the tuning log."""
    os.makedirs(os.path.dirname(FINALIZATION_LOG), exist_ok=True)
    pd.DataFrame([row], columns=FINALIZATION_COLUMNS).to_csv(
        FINALIZATION_LOG, mode="a", header=not os.path.exists(FINALIZATION_LOG), index=False)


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


def prepare_refit(refit_df):
    """Learn the preparation from fit + validation rows only (refit_df) and apply it to them.
    The test rows are NOT touched here: they are prepared only after the refit has finished."""
    stats_r = dl.fit_prep(refit_df)                              # fit + validation rows only
    X_refit, y_refit = dl.apply_prep(refit_df, stats_r)
    card_r = dl.cardinalities(stats_r)
    n_numeric = X_refit["numeric"].shape[1]
    assert n_numeric == 13, f"expected 13 numeric inputs, got {n_numeric}"
    print("numeric inputs:", n_numeric, "| cardinalities:", card_r)
    return stats_r, X_refit, y_refit, card_r, n_numeric


def prepare_test(test_df, stats_r):
    """Called only AFTER train_refit has finished. Applies the frozen fit + validation statistics
    to the test rows (apply_prep also reads the test target; it is discarded here and used only
    for scoring). Nothing is fitted on test."""
    X_test, _ = dl.apply_prep(test_df, stats_r)
    assert len(X_test["numeric"]) == EXPECTED_TEST_ROWS, "test rows lost in preparation"
    unseen = {k: int((X_test[k] == 0).sum()) for k in dl.CATEGORY_KEYS}
    print("test rows with a category unseen in fit + validation (index 0):", unseen)
    return X_test


def refit_and_test_once(valpred_attempt=1, refit_attempt=1):
    """Path A, task 12 (option A): refit D with seed 42 for exactly 9 epochs, score the test ONCE,
    write the four v2 files. Validation predictions come from a model trained on fit rows only
    (as in T13), so they are out-of-sample. That validation-prediction run is a new training
    attempt and is logged in dl_run_log_v2.csv as D_valpred_attempt<N> (counted in the budget).
    The refit is a finalization run: recorded in dl_finalization_log_v2.csv as D_refit_attempt<N>,
    not in the tuning log and not counted in the 60-minute tuning budget.
    Run only after Raghad's explicit approval."""
    import tensorflow as tf
    import matplotlib.pyplot as plt
    from src import dl_log

    # 1) Guards, BEFORE any data is loaded
    for name, n in (("valpred_attempt", valpred_attempt), ("refit_attempt", refit_attempt)):
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError(f"{name} must be a positive integer, got {n!r}")
    run_id = f"{WINNER}_valpred_attempt{valpred_attempt}"
    refit_id = f"{WINNER}_refit_attempt{refit_attempt}"
    paths = v2_paths()
    write_guard(paths)
    assert_test_not_scored()
    gpus = tf.config.list_physical_devices("GPU")
    assert gpus, "no GPU: the final run must use the T4"
    gpu = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
    log = dl_log.BudgetLog(config.DL_RUN_LOG_V2, budget_minutes=dl.BUDGET_TOTAL_MIN)
    assert log.can_start(), "60-minute budget already spent"     # checked once, before the valpred attempt
    # Duplicate run_ids are refused BEFORE any training (dl_log.BudgetLog.add would refuse them
    # only after training, when the minutes are already spent).
    assert run_id not in set(log.read()["run_id"].astype(str)), f"{run_id} is already in the run log"
    if os.path.exists(FINALIZATION_LOG):
        assert refit_id not in set(pd.read_csv(FINALIZATION_LOG)["run_id"].astype(str)), \
            f"{refit_id} is already in the finalization log"
    cfg = dl.CONFIGS[WINNER]

    # 2) Tables: the only read of the test period in T18
    fit_df, val_df, test_df, refit_df = load_tables()
    bm = pd.read_csv(config.BASELINE_METRICS)

    # 3) Validation predictions (option A): a NEW training attempt, logged in dl_run_log_v2.csv.
    #    Same procedure as D_attempt1 (dl.train_validation_run, as used by tune_one): config D,
    #    seed 42, fit-only preprocessing statistics, explicit validation data, early stopping on
    #    validation loss (patience 3, best weights restored), at most 30 epochs, 10-minute limit.
    stats = dl.fit_prep(fit_df)                                  # fit rows only
    X_fit, y_fit = dl.apply_prep(fit_df, stats)
    X_val, y_val = dl.apply_prep(val_df, stats)
    row = {"run_id": run_id, "config": WINNER, "seed": SEED, "status": "failed",
           "start_time": pd.Timestamp.now(tz="UTC").isoformat(), "end_time": None,
           "epochs_run": 0, "best_epoch": None, "best_val_loss": None, "val_count_mae": None,
           "val_count_wape": None, "train_minutes": 0.0, "gpu": gpu,
           "note": "validation-prediction rerun for v2 (task 12, option A); "
                   f"official D seed-42 WAPE stays {OFFICIAL_D_VAL_WAPE}"}
    t0 = pd.Timestamp.now(tz="UTC")
    try:
        model_v, hist_v, best_epoch, min_v = dl.train_validation_run(
            cfg, X_fit, y_fit, X_val, y_val, dl.cardinalities(stats), X_fit["numeric"].shape[1],
            seed=SEED)
        row.update(epochs_run=len(hist_v.history["loss"]), best_epoch=best_epoch,
                   best_val_loss=float(min(hist_v.history["val_loss"])), train_minutes=float(min_v))
        if hist_v.time_limit_reached:
            row["status"] = "stopped_time"
        else:
            val_pred = dl.to_units(model_v, X_val)
            val_metrics = dl.score_predictions(val_df, val_pred, "validation")
            ov_v = val_metrics[val_metrics["family"] == "COUNT_OVERALL"].iloc[0]
            row.update(status="completed", val_count_mae=float(ov_v["MAE"]),
                       val_count_wape=float(ov_v["WAPE_percent"]))
    except Exception as exc:
        row["train_minutes"] = max(row["train_minutes"],
                                   (pd.Timestamp.now(tz="UTC") - t0).total_seconds() / 60)
        row["note"] += f"; {type(exc).__name__}: {exc}"
        raise
    finally:
        row["end_time"] = pd.Timestamp.now(tz="UTC").isoformat()
        log.add(row)                                             # every attempt is logged
        print("logged:", row["run_id"], row["status"], "| minutes", round(row["train_minutes"], 2))
    assert row["status"] == "completed", "validation-prediction run did not complete: nothing scored on test"
    print(f"validation-prediction run: best epoch {best_epoch} (D_attempt1: {FROZEN_EPOCHS}) | "
          f"val WAPE {row['val_count_wape']:.6f} (official D_attempt1: {OFFICIAL_D_VAL_WAPE})")
    if best_epoch != FROZEN_EPOCHS or abs(row["val_count_wape"] - OFFICIAL_D_VAL_WAPE) > 1e-6:
        print("NOTE: differs from D_attempt1 (GPU runs are not perfectly repeatable). Report both "
              "values. The selection decision and the frozen", FROZEN_EPOCHS, "epochs do not change.")
    print(f"tuning budget used (tuning attempts + validation-prediction run): "
          f"{log.used_minutes():.2f} of {dl.BUDGET_TOTAL_MIN}")

    # 4) Refit on fit + validation (finalization run): D, seed 42, exactly 9 epochs,
    # 5) then THE TEST: predicted and scored ONCE. The outcome is recorded whatever happens.
    frow = {"run_id": refit_id, "config": WINNER, "seed": SEED,
            "frozen_epochs": FROZEN_EPOCHS, "epochs_run": 0, "status": "failed",
            "start_time": pd.Timestamp.now(tz="UTC").isoformat(), "end_time": None,
            "train_minutes": 0.0, "gpu": gpu, "test_scored": False,
            "note": "finalization run (refit on fit + validation); not in the tuning budget"}
    t1 = pd.Timestamp.now(tz="UTC")
    try:
        stats_r, X_refit, y_refit, card_r, n_numeric = prepare_refit(refit_df)
        t1 = pd.Timestamp.now(tz="UTC")
        model_r, hist_r, min_r = dl.train_refit(cfg, X_refit, y_refit, card_r, n_numeric,
                                                FROZEN_EPOCHS, seed=SEED)
        frow.update(epochs_run=len(hist_r.history["loss"]), train_minutes=float(min_r))
        assert len(hist_r.history["loss"]) == FROZEN_EPOCHS and not hist_r.time_limit_reached
        X_test = prepare_test(test_df, stats_r)                  # test touched only after the refit
        test_pred = dl.to_units(model_r, X_test)                 # the ONLY test prediction
        frow["test_scored"] = True
        test_metrics = dl.score_predictions(test_df, test_pred, "test")
        ov_t = test_metrics[test_metrics["family"] == "COUNT_OVERALL"].iloc[0]
        frow.update(status="completed",
                    note=frow["note"] + f"; test count-family WAPE {float(ov_t['WAPE_percent']):.6f}")
    except Exception as exc:
        if frow["train_minutes"] == 0.0:
            frow["train_minutes"] = (pd.Timestamp.now(tz="UTC") - t1).total_seconds() / 60
        frow["note"] += f"; {type(exc).__name__}: {exc}"
        raise
    finally:
        frow["end_time"] = pd.Timestamp.now(tz="UTC").isoformat()
        record_finalization(frow)
        print("finalization run recorded:", frow["run_id"], frow["status"],
              "| test scored:", frow["test_scored"], "| minutes", round(frow["train_minutes"], 2))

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
    ov = metrics[metrics["family"] == "COUNT_OVERALL"].set_index("period")
    print(f"tuning budget from dl_run_log_v2.csv (after the validation-prediction attempt): "
          f"{log.used_minutes():.2f} of {dl.BUDGET_TOTAL_MIN} | finalization refit {min_r:.2f} min "
          f"(recorded in {os.path.basename(FINALIZATION_LOG)}, not in the budget)")
    print(f"COUNT_OVERALL WAPE: validation {ov.loc['validation', 'WAPE_percent']:.4f}"
          f" | test {ov.loc['test', 'WAPE_percent']:.4f}")
    for p in paths.values():
        print("written:", p)
    return metrics
