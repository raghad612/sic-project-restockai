import os
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# Model contract (from Raghad):
# inputs: dict with int32 arrays of shape (n, 1) for each key in cardinalities
#         (family, class, store; dow and month only if kept) + "numeric" float32 (n, n_numeric)
# cardinalities[key] = number of categories + 1 (index 0 = unknown)
# target: log1p(sales), loss = L1 (mae), output is linear; predict with expm1 and clip at 0

CONFIG_A = {"hidden_units": [128, 64], "dropout": 0.2, "learning_rate": 0.001,
            "embed_dim": 4, "calendar_embed_dim": 3}
CONFIG_B = {"hidden_units": [256, 128, 64], "dropout": 0.3, "learning_rate": 0.001,
            "embed_dim": 4, "calendar_embed_dim": 3}
CONFIG_C = {"hidden_units": [128, 64], "dropout": 0.2, "learning_rate": 0.0005,
            "embed_dim": 4, "calendar_embed_dim": 3}
# ---- T18 tuning candidates (Ali). Same embeddings. D and E change one aspect of C; F and G also
# ---- get a second dropout layer (build_model adds dropout after every hidden layer except the last).
CONFIG_D = {"hidden_units": [256, 128], "dropout": 0.2, "learning_rate": 0.0005,
            "embed_dim": 4, "calendar_embed_dim": 3}      # wider
CONFIG_E = {"hidden_units": [128, 64], "dropout": 0.1, "learning_rate": 0.0005,
            "embed_dim": 4, "calendar_embed_dim": 3}      # less dropout
CONFIG_F = {"hidden_units": [128, 64, 32], "dropout": 0.2, "learning_rate": 0.0005,
            "embed_dim": 4, "calendar_embed_dim": 3}      # deeper
CONFIG_G = {"hidden_units": [256, 128, 64], "dropout": 0.2, "learning_rate": 0.0005,
            "embed_dim": 4, "calendar_embed_dim": 3}      # wider and deeper


def build_model(config, cardinalities, n_numeric):
    inputs, parts = {}, []

    # One embedding per category key present in cardinalities
    for name, n_cat in cardinalities.items():
        inp = keras.Input(shape=(1,), dtype="int32", name=name)
        dim = config["calendar_embed_dim"] if name in ("dow", "month") else config["embed_dim"]
        # input_dim = n_cat already includes the +1 "unknown" slot (index 0)
        emb = layers.Embedding(input_dim=n_cat, output_dim=dim, name=f"emb_{name}")(inp)
        parts.append(layers.Flatten(name=f"flat_{name}")(emb))
        inputs[name] = inp

    # Numeric block: scaled lags, rolling means, missing flags, 0/1 flags
    num = keras.Input(shape=(n_numeric,), dtype="float32", name="numeric")
    inputs["numeric"] = num
    parts.append(num)

    x = layers.Concatenate(name="concat")(parts)

    # Dropout after every hidden layer except the last
    units_list = config["hidden_units"]
    for i, units in enumerate(units_list):
        x = layers.Dense(units, activation="relu", name=f"dense_{i}")(x)
        if i < len(units_list) - 1:
            x = layers.Dropout(config["dropout"], name=f"drop_{i}")(x)

    out = layers.Dense(1, name="output")(x)

    model = keras.Model(inputs=inputs, outputs=out, name="mlp")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=config["learning_rate"]),
                  loss="mae")
    return model


# ---- T13 feature preparation (Ali). Settings: each team decision is one line here.
CATEGORY_KEYS = {"family": "family", "class": "class", "store_nbr": "store_nbr",
                 "dow": "weekday", "month": "month"}          # input key -> column
HISTORY_COLS = ["lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_mean_28"]
FLAG_COLS = ["onpromotion", "perishable", "quake_period",
             "hol_national_dayoff", "hol_national_shopping", "hol_local"]
MISSING_FLAG_COLS = ["lag_1", "lag_14"]
EXTRA_NUMERIC = []   # e.g. ["day_of_month", "week_of_year"] if the team wants them
# Not inputs (leakage or not allowed): is_filled, is_return, unit_sales, item_nbr,
# date, fill_after_last_train.


def _assert_non_negative(values, name):
    """log1p needs values >= 0. Stop loudly, so a negative value can never turn into NaN or garbage."""
    low = float(np.nanmin(np.asarray(values, dtype="float64")))
    assert low >= 0, f"{name} has a negative value ({low}): log1p needs values >= 0"


def fit_prep(fit_df):
    """Learn the preparation statistics from training rows only."""
    stats = {"median": {}, "mean": {}, "std": {}, "vocab": {}}
    for c in MISSING_FLAG_COLS:
        stats["median"][c] = float(fit_df[c].median())
    for c in HISTORY_COLS:
        x = fit_df[c].fillna(stats["median"].get(c, 0.0))
        _assert_non_negative(x, f"fit {c}")
        x = np.log1p(x.astype("float64"))
        stats["mean"][c] = float(x.mean())
        stats["std"][c] = float(x.std())
    for c in EXTRA_NUMERIC:
        stats["mean"][c] = float(fit_df[c].mean())
        stats["std"][c] = float(fit_df[c].std())
    for key, col in CATEGORY_KEYS.items():
        cats = sorted(fit_df[col].dropna().unique().tolist())
        stats["vocab"][key] = {v: i + 1 for i, v in enumerate(cats)}   # 0 = unknown
    return stats


def apply_prep(df, stats):
    """Turn rows into model inputs with the frozen statistics. Returns (inputs, y)."""
    numeric = []
    for c in HISTORY_COLS:
        x = df[c].fillna(stats["median"].get(c, 0.0)).astype("float64")
        _assert_non_negative(x, c)
        x = (np.log1p(x) - stats["mean"][c]) / stats["std"][c]
        numeric.append(x.to_numpy())
    for c in FLAG_COLS:
        numeric.append(df[c].fillna(0).astype("float64").to_numpy())
    for c in MISSING_FLAG_COLS:
        numeric.append(df[c].isna().astype("float64").to_numpy())
    for c in EXTRA_NUMERIC:
        numeric.append(((df[c] - stats["mean"][c]) / stats["std"][c]).to_numpy())
    inputs = {"numeric": np.column_stack(numeric).astype("float32")}
    for key, col in CATEGORY_KEYS.items():
        idx = df[col].astype("object").map(stats["vocab"][key]).fillna(0).astype("int32")
        inputs[key] = idx.to_numpy().reshape(-1, 1)
    assert df["target"].notna().all(), "target has missing values"
    _assert_non_negative(df["target"], "target")
    y = np.log1p(df["target"].astype("float64")).to_numpy().astype("float32")
    # No NaN may reach the model (Step 3 of the Issue).
    assert not np.isnan(inputs["numeric"]).any(), "NaN in the numeric inputs"
    assert not np.isnan(y).any(), "NaN in the target"
    return inputs, y


def cardinalities(stats):
    """Vocabulary size + 1 (index 0 = unknown) for each category key."""
    return {key: len(v) + 1 for key, v in stats["vocab"].items()}


# ---- T13 training helpers (Raghad). Moved from the Colab notebook, same logic. ----
import time

import pandas as pd
import tensorflow as tf

from src import config, evaluate

KEYS = ["date", "store_nbr", "item_nbr"]     # row identity, same as the baseline files
CONFIGS = {"A": CONFIG_A, "B": CONFIG_B, "C": CONFIG_C,
           "D": CONFIG_D, "E": CONFIG_E, "F": CONFIG_F, "G": CONFIG_G}
BUDGET_TOTAL_MIN = 60                        # whole task, from the Issue
BUDGET_RUN_MIN = 10                          # max per run, from the Issue


class TimeLimit(tf.keras.callbacks.Callback):
    """Stop a run by itself when its time is up, so the budget cannot be overspent.
    time_limit_reached says afterwards whether this callback stopped the run (T18)."""

    def __init__(self, max_minutes):
        super().__init__()
        self.max_seconds = max_minutes * 60
        self.start = None
        self.time_limit_reached = False

    def on_train_begin(self, logs=None):
        self.start = time.time()
        self.time_limit_reached = False

    def on_epoch_end(self, epoch, logs=None):
        if time.time() - self.start > self.max_seconds:
            print(f"Time limit reached after epoch {epoch + 1}")
            self.time_limit_reached = True
            self.model.stop_training = True


def make_tables(df):
    """Fit, validation, test and refit rows. The eligibility rule is the shared one from
    src/evaluate.py (lag_7 present and not fill_after_last_train), so the scored rows are the
    baseline's. Pitfall: a different filter would change the scored rows and break the comparison."""
    eligible = evaluate.eligible_rows(df)
    d = pd.to_datetime(eligible["date"])
    fit_df = eligible[d <= config.FIT_END]
    val_df = eligible[(d >= config.VAL_START) & (d <= config.VAL_END)]
    test_df = eligible[(d >= config.TEST_START) & (d <= config.TEST_END)]
    refit_df = eligible[d <= config.VAL_END]           # fit + validation, never test
    return fit_df, val_df, test_df, refit_df


def score_predictions(data, prediction, period):
    """Per-family and COUNT_OVERALL MAE and WAPE, computed by the shared src/evaluate.py.
    The family is turned into plain text first, so the row order is the same as in the
    baseline metrics file."""
    scored = pd.DataFrame({"family": data["family"].astype(str).values,
                           "target": data["target"].values,
                           "prediction": np.asarray(prediction)})
    return evaluate.score_period(scored, period)


def to_units(model, X):
    """Predict, undo log1p, clip at 0 (sales cannot be negative)."""
    log_pred = model.predict(X, batch_size=4096, verbose=0).ravel()
    return np.clip(np.expm1(log_pred), 0, None).astype("float32")


def predictions_table(df, pred):
    """Same columns as the baseline predictions file."""
    out = df[KEYS].copy()
    out["prediction"] = np.asarray(pred, dtype="float32")
    out["target"] = df["target"].values
    return out


def train_validation_run(config_dict, X_fit, y_fit, X_val, y_val, card, n_numeric,
                         max_minutes=BUDGET_RUN_MIN, seed=None, max_epochs=None):
    """Train with early stopping on explicit validation data (never validation_split).
    Returns model (best weights restored), history, best epoch counted from 1, minutes.
    seed=None uses config.SEED and max_epochs=None uses 30, so T13 calls behave as before."""
    seed = config.SEED if seed is None else seed
    max_epochs = 30 if max_epochs is None else max_epochs
    tf.keras.utils.set_random_seed(seed)
    model = build_model(config_dict, card, n_numeric)
    early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                             restore_best_weights=True)
    limit = TimeLimit(max_minutes)
    t0 = time.time()
    hist = model.fit(X_fit, y_fit, validation_data=(X_val, y_val), epochs=max_epochs,
                     batch_size=1024, callbacks=[early, limit], verbose=2)
    hist.time_limit_reached = limit.time_limit_reached   # True -> status stopped_time
    minutes = (time.time() - t0) / 60
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
    return model, hist, best_epoch, minutes


def train_refit(config_dict, X, y, card, n_numeric, epochs, max_minutes=BUDGET_RUN_MIN,
                seed=None):
    """Refit with a frozen number of epochs and no early stopping (no validation rows left).
    Pitfall: if the time limit stops the run early, the model is not the one we froze.
    seed=None uses config.SEED, so T13 calls behave as before."""
    seed = config.SEED if seed is None else seed
    tf.keras.utils.set_random_seed(seed)
    model = build_model(config_dict, card, n_numeric)
    limit = TimeLimit(max_minutes)
    t0 = time.time()
    hist = model.fit(X, y, epochs=epochs, batch_size=1024,
                     callbacks=[limit], verbose=2)
    hist.time_limit_reached = limit.time_limit_reached
    minutes = (time.time() - t0) / 60
    assert len(hist.history["loss"]) == epochs, "training stopped early: do not use this model"
    return model, hist, minutes


# ---- T13 final run (Raghad): validation run, frozen refit, one test scoring, five files. ----
import argparse

CHOSEN_CONFIG = "C"      # chosen on validation count-family WAPE (A 42.3768, B 48.4828, C 42.1239)
FROZEN_EPOCHS = 5        # best epoch of config C in the validation run, counted from 1


def default_paths():
    """The four protected output files. The run log is handled separately (append only)."""
    return {"predictions": config.DL_PREDICTIONS, "metrics": config.DL_METRICS,
            "model": config.DL_MODEL, "history": config.DL_HISTORY}


def run_final(overwrite=False, paths=None, run_log=None,
              config_name=CHOSEN_CONFIG, frozen_epochs=FROZEN_EPOCHS):
    """Run everything and write the five files.
    Pitfalls: leakage (stats recomputed from refit rows only), scored rows must equal the
    baseline's, test scored once, and no silent overwrite."""
    paths = paths or default_paths()
    run_log = run_log or config.DL_RUN_LOG

    # 1) Refuse BEFORE any training if a protected file exists and --overwrite was not given.
    existing = [p for p in paths.values() if os.path.exists(p)]
    if existing and not overwrite:
        raise FileExistsError("Output files already exist, nothing was run. "
                              "Use --overwrite to replace them: " + ", ".join(existing))
    if existing:
        print("WARNING: --overwrite given, replacing:", existing)
    for p in list(paths.values()) + [run_log]:
        os.makedirs(os.path.dirname(p), exist_ok=True)

    # 2) Tables and key check against the baseline.
    df = pd.read_parquet(config.FEATURES)
    fit_df, val_df, test_df, refit_df = make_tables(df)
    bp = pd.read_parquet(config.BASELINE_PREDICTIONS)
    bm = pd.read_csv(config.BASELINE_METRICS)
    scored = pd.concat([val_df[KEYS], test_df[KEYS]], ignore_index=True)
    assert not scored.duplicated().any(), "duplicate scored keys"
    merged = scored.merge(bp[KEYS], on=KEYS, how="outer", indicator=True)
    assert len(merged) == len(bp) and (merged["_merge"] == "both").all(), "scored keys differ from baseline"
    print("tables:", len(fit_df), len(val_df), len(test_df), len(refit_df))

    # 3) Validation run: statistics from fit rows only, early stopping on validation.
    #    fit_prep and apply_prep assert: target and history columns >= 0 before log1p, no NaN.
    stats = fit_prep(fit_df)
    X_fit, y_fit = apply_prep(fit_df, stats)
    X_val, y_val = apply_prep(val_df, stats)
    card = cardinalities(stats)
    n_numeric = X_fit["numeric"].shape[1]
    model_v, hist_v, best_epoch, min_v = train_validation_run(
        CONFIGS[config_name], X_fit, y_fit, X_val, y_val, card, n_numeric)
    print("validation run: best epoch", best_epoch, "| frozen epochs for the refit:", frozen_epochs)
    if best_epoch != frozen_epochs:
        print("WARNING: best epoch differs from the frozen one. GPU runs are not perfectly "
              "repeatable. The refit still uses", frozen_epochs, "as decided; note it in results-dl.md.")
    val_pred = to_units(model_v, X_val)
    val_metrics = score_predictions(val_df, val_pred, "validation")

    # 4) Refit on fit + validation: statistics, vocabularies and cardinalities recomputed.
    stats_r = fit_prep(refit_df)
    X_refit, y_refit = apply_prep(refit_df, stats_r)
    X_test, _ = apply_prep(test_df, stats_r)
    card_r = cardinalities(stats_r)
    n_numeric_r = X_refit["numeric"].shape[1]
    model_r, hist_r, min_r = train_refit(
        CONFIGS[config_name], X_refit, y_refit, card_r, n_numeric_r, frozen_epochs)

    # 5) Test scored once.
    test_pred = to_units(model_r, X_test)
    test_metrics = score_predictions(test_df, test_pred, "test")

    final = pd.concat([predictions_table(val_df, val_pred),
                       predictions_table(test_df, test_pred)], ignore_index=True)
    metrics = pd.concat([val_metrics, test_metrics], ignore_index=True)
    assert len(final) == len(bp) and final.isna().sum().sum() == 0 and (final["prediction"] >= 0).all()
    assert list(metrics.columns) == list(bm.columns), "metrics layout differs from the baseline"
    assert list(zip(metrics["period"], metrics["family"])) == list(zip(bm["period"], bm["family"]))
    total_min = min_v + min_r
    assert total_min < BUDGET_TOTAL_MIN, "time budget exceeded"
    print("training minutes: validation", round(min_v, 2), "| refit", round(min_r, 2),
          "| total", round(total_min, 2), "of", BUDGET_TOTAL_MIN)

    # 6) Write the files.
    final.to_parquet(paths["predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    model_r.save(paths["model"])

    import matplotlib.pyplot as plt
    vl = hist_v.history["val_loss"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    e1 = list(range(1, len(vl) + 1))
    ax[0].plot(e1, hist_v.history["loss"], marker="o", label="fit loss")
    ax[0].plot(e1, vl, marker="o", label="validation loss")
    ax[0].axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch {best_epoch}")
    ax[0].set_title(f"Config {config_name}, validation run (early stopping)")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("L1 loss on log1p(target)")
    ax[0].legend()
    rl = hist_r.history["loss"]
    e2 = list(range(1, len(rl) + 1))
    ax[1].plot(e2, rl, marker="o", color="tab:green", label="fit loss (fit + validation rows)")
    ax[1].set_xticks(e2)
    ax[1].set_title(f"Config {config_name}, final refit (frozen at {frozen_epochs} epochs)")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(paths["history"], dpi=120)
    plt.close(fig)

    # Run log: append only, so the A/B/C comparison rows are never lost.
    ov = val_metrics[val_metrics["family"] == "COUNT_OVERALL"].iloc[0]
    rows = [{"run": f"{config_name}_script_val", "best_epoch": best_epoch, "epochs_run": len(vl),
             "val_loss": min(vl), "val_count_MAE": ov["MAE"], "val_count_WAPE": ov["WAPE_percent"],
             "minutes": round(min_v, 2)},
            {"run": f"{config_name}_script_refit", "best_epoch": frozen_epochs, "epochs_run": len(rl),
             "val_loss": float("nan"), "val_count_MAE": float("nan"), "val_count_WAPE": float("nan"),
             "minutes": round(min_r, 2)}]
    pd.DataFrame(rows).to_csv(run_log, mode="a", header=not os.path.exists(run_log), index=False)

    for p in list(paths.values()) + [run_log]:
        print("written:", p)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="T13 final MLP run: validation, refit, test, files.")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace existing output files (default: stop if any exists)")
    args = parser.parse_args()
    run_final(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
