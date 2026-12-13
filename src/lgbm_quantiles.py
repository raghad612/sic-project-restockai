"""T11: LightGBM quantile forecasts (q10, q50, q90). Issue #39.

STUB: lgbm_quantiles_stub_v1.parquet is a synthetic placeholder, not a model forecast
      (q10 = 0.8 x q50, q90 = 1.2 x q50). Never use its numbers in results.

q50      = the T10 regression_l1 predictions, taken by key from lgbm_predictions_v1.
           A median approximation, not an alpha 0.5 model. Never recomputed, averaged or altered.
q10, q90 = two LightGBM models, params {**CHOSEN_PARAMS, "objective": "quantile", "alpha": 0.1 / 0.9},
           features SET_B, onpromotion NaN = 0 (all imported from src/lgbm.py, not copied).

Tree count per model: chosen on validation only (train from src/lgbm.py: early stopping 50,
cap 1,500), then model.best_iteration_. Validation predictions come from these fit-only models.
Test predictions come from models refit on fit + validation with the tree count fixed
(refit from src/lgbm.py, refit data built exactly as T10 main). Test results change nothing.

RAW   = model.predict on eligible_rows(prepare(part)), no clipping (lgbm.predict clips at 0
        and would hide raw values). Saved in lgbm_quantiles_raw_v1.parquet, never overwritten.
FINAL = correction, q50 untouched, no sorting of the three values (src.quantiles.correct):
        q10 = min(max(q10_raw, 0), q50), q50 = q50, q90 = max(q90_raw, q50, 0)

Run from the repo root (one at a time, never two trainings on the same Colab):
  python -m src.lgbm_quantiles --verify        Stage 0: inspect inputs (dtypes, rows, min prediction)
  python -m src.lgbm_quantiles --stub          Stage 0: STUB table
  python -m src.lgbm_quantiles --time-check    Stage 1: time one q10 fit on 10% of fit rows
  python -m src.lgbm_quantiles                 Stages 1-2: fit, refit, save models, raw and final
Add --overwrite to replace existing output files. src/lgbm.py is not edited.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    LGBM_PREDICTIONS,
    LGBM_Q10_MODEL,
    LGBM_Q90_MODEL,
    LGBM_QUANTILES,
    LGBM_QUANTILES_RAW,
    LGBM_QUANTILES_RUN_LOG,
    LGBM_QUANTILES_STUB,
    SEED,
)
from src.evaluate import eligible_rows
from src.lgbm import CHOSEN_PARAMS, SET_B, prepare, refit, train
from src.quantiles import (EXPECTED, FINAL_SCHEMA, KEYS, RAW_SCHEMA, check_tables, correct,
                           period_of)
from src.split import split_by_date

ALPHAS = {"q10": 0.1, "q90": 0.9}
MODEL_PATHS = {"q10": LGBM_Q10_MODEL, "q90": LGBM_Q90_MODEL}
TREE_CAP = CHOSEN_PARAMS["n_estimators"]  # 1,500, same cap as T10
FIT_LIMIT_MINUTES = 5


# ---------------------------------------------------------------- helpers
def q_params(alpha):
    return {**CHOSEN_PARAMS, "objective": "quantile", "alpha": alpha}


def check_free(paths, overwrite):
    """No silent overwrite: stop before any work if an output already exists."""
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise FileExistsError("Already exist: " + ", ".join(existing)
                              + ". Delete them on purpose or use --overwrite.")


def check_objective(model, alpha, label):
    params = model.get_params()
    assert params["objective"] == "quantile", f"{label}: objective is {params['objective']}"
    assert params["alpha"] == alpha, f"{label}: alpha is {params['alpha']}, expected {alpha}"


def warn_if_slow(minutes, label):
    if minutes > FIT_LIMIT_MINUTES:
        print(f"WARNING: {label} took {minutes:.2f} minutes (limit about {FIT_LIMIT_MINUTES}). "
              "Lower the cap and tell Raghad.")


def load_inputs():
    t10 = pd.read_parquet(LGBM_PREDICTIONS)
    info = pd.read_parquet(FEATURES, columns=KEYS + ["family", "perishable"])
    return t10, info


# ---------------------------------------------------------------- stage 0
def verify_inputs(t10=None, features=None, expected=None):
    """Stage 0, VERIFY FIRST: print what the card asks and stop if it differs."""
    expected = EXPECTED if expected is None else expected
    t10 = pd.read_parquet(LGBM_PREDICTIONS) if t10 is None else t10
    features = pd.read_parquet(FEATURES) if features is None else features

    print("lgbm_predictions_v1 columns and dtypes:")
    print(t10.dtypes.to_string())
    print("\nfeatures_v1 columns and dtypes:")
    print(features.dtypes.to_string())

    periods = pd.Series(period_of(t10["date"])).value_counts()
    print("\nT10 rows per period:", periods.to_dict(), "| total:", f"{len(t10):,}")
    min_pred = float(t10["prediction"].min())
    print("min(prediction):", min_pred)

    assert len(t10) == expected["total"], "T10 total rows differ: tell Raghad before coding"
    assert periods.get("validation", 0) == expected["validation"], "validation rows differ: tell Raghad"
    assert periods.get("test", 0) == expected["test"], "test rows differ: tell Raghad"
    assert min_pred >= 0, "STOP: min(prediction) < 0, T10 should clip at 0. Tell Raghad."
    assert t10["store_nbr"].dtype == features["store_nbr"].dtype, "store_nbr dtype differs"

    # Decision 5: target from features_v1 equals the T10 target, by key (never row order)
    tg = t10[KEYS + ["target"]].merge(features[KEYS + ["target"]], on=KEYS, how="left",
                                      suffixes=("_t10", "_features"), validate="one_to_one")
    assert tg["target_features"].notna().all(), "T10 keys missing from features_v1"
    assert (tg["target_t10"].to_numpy() == tg["target_features"].to_numpy()).all(), (
        "target in features_v1 differs from the T10 target")

    print("Stage 0 verify: PASS")
    return features["store_nbr"].dtype


def build_stub(t10, info):
    """STUB: synthetic placeholder, not a model forecast."""
    stub = t10.merge(info, on=KEYS, how="left", validate="one_to_one")
    stub["q50"] = stub["prediction"]
    stub["q10"] = 0.8 * stub["q50"]
    stub["q90"] = 1.2 * stub["q50"]
    stub = stub[FINAL_SCHEMA]
    assert len(stub) == len(t10) and not stub.duplicated(KEYS).any()
    assert stub[["family", "perishable"]].notna().all().all(), "rows without family"
    return stub


def check_stub(stub, t10):
    """An existing STUB must still follow the card (q10 = 0.8 x q50, q90 = 1.2 x q50)."""
    assert list(stub.columns) == FINAL_SCHEMA, "STUB schema differs"
    m = stub.merge(t10[KEYS + ["prediction"]], on=KEYS, validate="one_to_one")
    assert len(m) == len(t10), "STUB keys differ from T10"
    assert np.allclose(m["q50"], m["prediction"]), "STUB q50 differs from T10"
    assert np.allclose(m["q10"], 0.8 * m["q50"]) and np.allclose(m["q90"], 1.2 * m["q50"])


# ---------------------------------------------------------------- stage 1
def fit_quantile(fit, validation, alpha, label):
    """Fit-only model, tree count chosen on validation (early stopping 50, cap 1,500)."""
    start = time.time()
    model = train(fit, validation, SET_B, q_params(alpha))
    minutes = (time.time() - start) / 60
    check_objective(model, alpha, label)

    eval_names = list(model.evals_result_["valid_0"].keys())
    print(f"{label} validation metric names: {eval_names}")
    assert eval_names == ["quantile"], f"{label}: validation metric is {eval_names}, not quantile"

    n_trees = model.best_iteration_
    assert isinstance(n_trees, (int, np.integer)) and 1 <= n_trees <= TREE_CAP, (
        f"{label}: tree count {n_trees!r} is not an integer between 1 and {TREE_CAP}")
    n_trees = int(n_trees)
    trained = len(model.evals_result_["valid_0"]["quantile"])  # iterations trained before stopping
    early_stopped = trained < TREE_CAP
    val_metric = float(model.best_score_["valid_0"]["quantile"])
    print(f"{label}: {n_trees} trees "
          f"({'early stopping' if early_stopped else f'no early stop, best of {TREE_CAP}'}), "
          f"validation quantile loss {val_metric:.6f}, {minutes:.2f} minutes")
    warn_if_slow(minutes, f"{label} fit")
    return model, n_trees, early_stopped, val_metric, minutes


def time_check(fit, validation, frac=0.1):
    """Timing only: one q10 fit on a sample of fit rows."""
    small = fit.sample(frac=frac, random_state=SEED)
    print(f"Time check (timing only): q10 on {len(small):,} fit rows ({frac:.0%})")
    _, _, _, _, minutes = fit_quantile(small, validation, ALPHAS["q10"], "q10 time check")
    estimate = minutes / frac
    print(f"Rough full-fit estimate: {estimate:.1f} minutes (limit about {FIT_LIMIT_MINUTES})")
    return estimate


# ---------------------------------------------------------------- stage 2
def raw_predictions(model, part, name, store_dtype):
    """RAW: eligible_rows(prepare(part)) then model.predict(rows[SET_B]); no clipping.
    prepare() makes store_nbr a category: cast it back before any join or save (as T10 main)."""
    rows = eligible_rows(prepare(part))
    out = rows[KEYS].copy()
    out[name] = model.predict(rows[SET_B])
    out["store_nbr"] = out["store_nbr"].astype(store_dtype)
    return out


def refit_quantile(refit_data, alpha, n_trees, label):
    start = time.time()
    model = refit(refit_data, SET_B, q_params(alpha), n_trees)
    minutes = (time.time() - start) / 60
    check_objective(model, alpha, label)
    assert model.booster_.num_trees() == n_trees, f"{label}: refit has {model.booster_.num_trees()} trees"
    print(f"{label}: {n_trees} trees, {minutes:.2f} minutes")
    warn_if_slow(minutes, label)
    return model, minutes


def build_raw(parts):
    """Raw table: date, store_nbr, item_nbr, q10_raw, q90_raw."""
    raw = parts["q10"].merge(parts["q90"], on=KEYS, how="inner", validate="one_to_one")
    raw = raw.rename(columns={"q10": "q10_raw", "q90": "q90_raw"})[RAW_SCHEMA]
    return raw.sort_values(KEYS).reset_index(drop=True)


def build_final(raw, t10, info):
    """Final table: q50 taken by key from T10 and never altered; correction on q10 and q90."""
    final = (t10[KEYS + ["prediction"]].rename(columns={"prediction": "q50"})
             .merge(raw, on=KEYS, how="inner", validate="one_to_one")
             .merge(info, on=KEYS, how="left", validate="one_to_one"))
    assert len(final) == len(t10), "final rows differ from T10"
    final["q10"], final["q90"] = correct(final["q10_raw"], final["q50"], final["q90_raw"])
    return final[FINAL_SCHEMA].sort_values(KEYS).reset_index(drop=True)


def run_full(overwrite=False):
    outputs = [LGBM_Q10_MODEL, LGBM_Q90_MODEL, LGBM_QUANTILES_RAW, LGBM_QUANTILES,
               LGBM_QUANTILES_RUN_LOG]
    check_free(outputs, overwrite)  # fail now, not after 20 minutes of training

    t10, info = load_inputs()
    features = pd.read_parquet(FEATURES)
    store_dtype = verify_inputs(t10, features)
    fit, validation, test = split_by_date(features)
    # refit data exactly as T10 main
    refit_data = pd.concat(
        [fit, validation.loc[~validation["fill_after_last_train"]]], ignore_index=True)

    val_parts, test_parts, log = {}, {}, []
    for name, alpha in ALPHAS.items():
        model, n_trees, early_stopped, val_metric, fit_minutes = fit_quantile(
            fit, validation, alpha, f"{name} fit")
        val_parts[name] = raw_predictions(model, validation, name, store_dtype)

        final_model, refit_minutes = refit_quantile(refit_data, alpha, n_trees, f"{name} refit")
        test_parts[name] = raw_predictions(final_model, test, name, store_dtype)
        final_model.booster_.save_model(MODEL_PATHS[name])
        print(f"Saved: {MODEL_PATHS[name]}")

        log.append({"quantile": name, "alpha": alpha, "trees": n_trees,
                    "early_stopped": bool(early_stopped),
                    "validation_metric": "quantile", "validation_value": val_metric,
                    "fit_rows": len(fit), "refit_rows": len(refit_data),
                    "fit_minutes": round(fit_minutes, 2),
                    "refit_minutes": round(refit_minutes, 2)})

    parts = {n: pd.concat([val_parts[n], test_parts[n]], ignore_index=True) for n in ALPHAS}
    raw = build_raw(parts)
    final = build_final(raw, t10, info)
    counts = check_tables(raw, final, t10)
    print("Stage 3 checks PASS:", counts)

    raw.to_parquet(LGBM_QUANTILES_RAW, index=False)
    print(f"Saved: {LGBM_QUANTILES_RAW} ({len(raw):,} rows, raw, before correction)")
    final.to_parquet(LGBM_QUANTILES, index=False)
    print(f"Saved: {LGBM_QUANTILES} ({len(final):,} rows, final)")
    log = pd.DataFrame(log)
    log.to_csv(LGBM_QUANTILES_RUN_LOG, index=False)
    print(f"Saved: {LGBM_QUANTILES_RUN_LOG}")
    print(log.to_string(index=False))
    return raw, final, log


def main():
    parser = argparse.ArgumentParser(description="T11: LightGBM quantile forecasts")
    parser.add_argument("--verify", action="store_true", help="Stage 0: inspect inputs")
    parser.add_argument("--stub", action="store_true", help="Stage 0: build the STUB table")
    parser.add_argument("--time-check", action="store_true", help="Stage 1: time a 10%% fit")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = parser.parse_args()

    if args.verify:
        verify_inputs()
    elif args.stub:
        check_free([LGBM_QUANTILES_STUB], args.overwrite)
        t10, info = load_inputs()
        stub = build_stub(t10, info)
        stub.to_parquet(LGBM_QUANTILES_STUB, index=False)
        print("STUB (synthetic placeholder, not a model forecast):")
        print(stub.head().to_string(index=False))
        print(f"Saved: {LGBM_QUANTILES_STUB} ({len(stub):,} rows)")
    elif args.time_check:
        fit, validation, _ = split_by_date(pd.read_parquet(FEATURES))
        time_check(fit, validation)
    else:
        run_full(args.overwrite)


if __name__ == "__main__":
    main()
