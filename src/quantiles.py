"""T11: checks and metrics for the quantile forecasts (q10, q50, q90). Issue #39.

RAW   = model outputs before any correction or clipping (q10_raw, q90_raw), with q50 from T10.
FINAL = after the correction: q10 = min(max(q10_raw, 0), q50), q50 unchanged,
        q90 = max(q90_raw, q50, 0).
Raw numbers describe the models; final numbers describe the table we ship.

Definitions
  pinball(y, p, t) : mean of max(t * (y - p), (t - 1) * (y - p)); lower is better
  coverage         : share of rows with q10 <= y <= q90 (boundaries included).
                     80% is a reference, not a guarantee; always read it with the mean width.
  crossing         : q10_raw > q50, q50 > q90_raw, and either of the two (counted on RAW values)

Run from the repo root (after src.lgbm_quantiles has saved the raw and final tables):
  python -m src.quantiles              checks + metrics, saved to LGBM_QUANTILES_METRICS
  python -m src.quantiles --overwrite  replace the metrics file
"""

import argparse
import os

import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    LGBM_PREDICTIONS,
    LGBM_QUANTILES,
    LGBM_QUANTILES_METRICS,
    LGBM_QUANTILES_RAW,
    TEST_START,
)
from src.evaluate import KG_FAMILIES, MIXED_FAMILIES, unit_type

KEYS = ["date", "store_nbr", "item_nbr"]
FINAL_SCHEMA = KEYS + ["family", "perishable", "q10", "q50", "q90"]
RAW_SCHEMA = KEYS + ["q10_raw", "q90_raw"]
METRICS_COLUMNS = ["period", "version", "family", "unit_type", "rows", "metric", "value"]

# Scored rows of T10 (T9 rules). Any difference must be explained before going on.
EXPECTED = {"total": 374_738, "validation": 142_411, "test": 232_327,
            "count_validation": 101_562, "count_test": 165_512}
MIN_FAMILY_ROWS = 100  # per-family numbers only where the sample is big enough


# ---------------------------------------------------------------- metric functions
def pinball(y, p, t):
    """Mean pinball loss for quantile t."""
    d = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    return float(np.mean(np.maximum(t * d, (t - 1) * d)))


def coverage(y, q10, q90):
    """Share of rows with q10 <= y <= q90 (boundaries included)."""
    y = np.asarray(y, dtype=float)
    return float(np.mean((y >= np.asarray(q10, dtype=float)) & (y <= np.asarray(q90, dtype=float))))


def mean_width(q10, q90):
    """Average interval width, q90 - q10."""
    return float(np.mean(np.asarray(q90, dtype=float) - np.asarray(q10, dtype=float)))


def crossings(q10_raw, q50, q90_raw):
    """Crossing counts on RAW values: q10_raw > q50, q50 > q90_raw, and either."""
    q10_raw, q50, q90_raw = (np.asarray(a, dtype=float) for a in (q10_raw, q50, q90_raw))
    low = q10_raw > q50
    high = q50 > q90_raw
    return {"q10_raw_above_q50": int(low.sum()),
            "q50_above_q90_raw": int(high.sum()),
            "either": int((low | high).sum())}


def period_of(dates):
    return np.where(pd.to_datetime(dates) >= pd.Timestamp(TEST_START), "test", "validation")


def family_label(family):
    """Same labels as evaluate.score_period."""
    return family.astype(str).str.strip().str.upper()


# ---------------------------------------------------------------- correction
def correct(q10_raw, q50, q90_raw):
    """Decision 6: q50 untouched, no sorting of the three values."""
    q10_raw = np.asarray(q10_raw, dtype=float)
    q50 = np.asarray(q50, dtype=float)
    q90_raw = np.asarray(q90_raw, dtype=float)
    q10 = np.minimum(np.maximum(q10_raw, 0.0), q50)
    q90 = np.maximum(np.maximum(q90_raw, q50), 0.0)
    return q10, q90


# ---------------------------------------------------------------- checks (Stage 3)
def _assert_unique(df, name):
    assert not df.duplicated(KEYS).any(), f"{name}: duplicate keys"


def _key_index(df):
    return pd.MultiIndex.from_frame(df[KEYS]).sort_values()


def check_tables(raw, final, t10, expected=None):
    """All Stage 3 assertions. Stops at the first failure with the reason."""
    expected = EXPECTED if expected is None else expected

    # schemas
    assert list(raw.columns) == RAW_SCHEMA, f"raw columns {list(raw.columns)}"
    assert list(final.columns) == FINAL_SCHEMA, f"final columns {list(final.columns)}"

    # keys unique and equal in raw, final and T10
    for name, df in [("raw", raw), ("final", final), ("T10", t10)]:
        _assert_unique(df, name)
    k_t10 = _key_index(t10)
    assert _key_index(raw).equals(k_t10), "raw keys differ from T10"
    assert _key_index(final).equals(k_t10), "final keys differ from T10"

    # row counts: total, per period, count families per period
    periods = pd.Series(period_of(final["date"]), index=final.index)
    is_count = family_label(final["family"]).map(unit_type).eq("count")
    counts = {"total": len(final),
              "validation": int((periods == "validation").sum()),
              "test": int((periods == "test").sum()),
              "count_validation": int(((periods == "validation") & is_count).sum()),
              "count_test": int(((periods == "test") & is_count).sum())}
    for k, v in expected.items():
        assert counts[k] == v, f"{k}: {counts[k]:,} rows, expected {v:,}. Explain before going on."

    # no NaN or infinite values in the raw table (the model outputs)
    q_raw = raw[["q10_raw", "q90_raw"]].to_numpy(dtype=float)
    assert np.isfinite(q_raw).all(), "NaN or infinite values in raw q10 or q90"

    # no NaN or infinite values in the final table
    q = final[["q10", "q50", "q90"]].to_numpy(dtype=float)
    assert np.isfinite(q).all(), "NaN or infinite values in the final table"
    assert final[KEYS + ["family", "perishable"]].notna().all().all(), "missing keys or item info"

    # 0 <= q10 <= q50 <= q90 on every final row
    assert (final["q10"] >= 0).all(), "q10 below 0"
    assert (final["q10"] <= final["q50"]).all(), "q10 above q50"
    assert (final["q50"] <= final["q90"]).all(), "q50 above q90"

    # q50 equals the T10 prediction exactly, by key (no tolerance)
    m = final[KEYS + ["q50"]].merge(t10[KEYS + ["prediction"]], on=KEYS, how="inner",
                                    validate="one_to_one")
    assert len(m) == len(final)
    assert (m["q50"].to_numpy() == m["prediction"].to_numpy()).all(), "q50 differs from T10"
    assert final["q50"].dtype == t10["prediction"].dtype, "q50 dtype differs from T10"
    return counts


# ---------------------------------------------------------------- metrics (Stage 4)
def _joined(raw, final, t10, targets):
    """One frame per scored key: target, raw values, q50 and final values."""
    d = (final.merge(raw, on=KEYS, how="inner", validate="one_to_one")
              .merge(targets[KEYS + ["target"]], on=KEYS, how="left", validate="one_to_one"))
    assert len(d) == len(t10) and d["target"].notna().all(), "rows without target"
    d["period"] = period_of(d["date"])
    d["family"] = family_label(d["family"])
    d["unit_type"] = d["family"].map(unit_type)
    return d


def _group_metrics(g):
    y = g["target"]
    raw_values = g[["q10_raw", "q90_raw"]].to_numpy(dtype=float)
    cross = crossings(g["q10_raw"], g["q50"], g["q90_raw"])
    n = len(g)
    raw = {"pinball_q10": pinball(y, g["q10_raw"], 0.1),
           "pinball_q50": pinball(y, g["q50"], 0.5),
           "pinball_q90": pinball(y, g["q90_raw"], 0.9),
           "coverage_pct": 100 * coverage(y, g["q10_raw"], g["q90_raw"]),
           "mean_width": mean_width(g["q10_raw"], g["q90_raw"]),
           "crossing_q10_raw_above_q50_rows": cross["q10_raw_above_q50"],
           "crossing_q50_above_q90_raw_rows": cross["q50_above_q90_raw"],
           "crossing_either_rows": cross["either"],
           "crossing_either_pct": 100 * cross["either"] / n,
           "negative_q10_raw_values": int((g["q10_raw"] < 0).sum()),
           "negative_q90_raw_values": int((g["q90_raw"] < 0).sum()),
           "nonfinite_raw_values": int((~np.isfinite(raw_values)).sum())}
    q10_changed = int((g["q10"].to_numpy(dtype=float) != g["q10_raw"].to_numpy(dtype=float)).sum())
    q90_changed = int((g["q90"].to_numpy(dtype=float) != g["q90_raw"].to_numpy(dtype=float)).sum())
    final = {"coverage_pct": 100 * coverage(y, g["q10"], g["q90"]),
             "mean_width": mean_width(g["q10"], g["q90"]),
             "q10_changed_rows": q10_changed,
             "q10_changed_pct": 100 * q10_changed / n,
             "q90_changed_rows": q90_changed,
             "q90_changed_pct": 100 * q90_changed / n}
    return raw, final


def quantile_metrics(raw, final, t10, targets, min_family_rows=MIN_FAMILY_ROWS):
    """Long table: period, version, family, unit_type, rows, metric, value.
    COUNT_OVERALL (count families only, never pooled with kg or mixed) first, then families."""
    d = _joined(raw, final, t10, targets)
    # headline = count families only: never pool kg (KG_FAMILIES) or mixed (MIXED_FAMILIES) rows
    not_count = d["family"].isin(KG_FAMILIES | MIXED_FAMILIES)
    assert (not_count == (d["unit_type"] != "count")).all(), "unit types differ from src.evaluate"
    out = []
    for period in ["validation", "test"]:
        p = d[d["period"] == period]
        groups = [("COUNT_OVERALL", "count", p[p["unit_type"] == "count"])]
        for family, g in p.groupby("family", sort=True):
            if len(g) >= min_family_rows:
                groups.append((family, g["unit_type"].iloc[0], g))
        for family, utype, g in groups:
            raw_m, final_m = _group_metrics(g)
            for version, values in [("raw", raw_m), ("final", final_m)]:
                for metric, value in values.items():
                    out.append({"period": period, "version": version, "family": family,
                                "unit_type": utype, "rows": len(g),
                                "metric": metric, "value": float(value)})
    return pd.DataFrame(out, columns=METRICS_COLUMNS)


def headline(metrics):
    """COUNT_OVERALL, one row per period and version, one column per metric."""
    h = metrics[metrics["family"] == "COUNT_OVERALL"]
    return (h.pivot_table(index=["period", "version"], columns="metric", values="value",
                          aggfunc="first", sort=False)
             .reindex(pd.MultiIndex.from_product([["validation", "test"], ["raw", "final"]])))


def stub_metrics(stub, targets):
    """STUB only (synthetic placeholder): pinball, coverage, width per period, count families."""
    d = stub.merge(targets[KEYS + ["target"]], on=KEYS, how="left", validate="one_to_one")
    d["period"] = period_of(d["date"])
    d = d[family_label(d["family"]).map(unit_type) == "count"]
    rows = []
    for period, g in d.groupby("period", sort=False):
        rows.append({"period": period, "rows": len(g),
                     "pinball_q10": pinball(g["target"], g["q10"], 0.1),
                     "pinball_q50": pinball(g["target"], g["q50"], 0.5),
                     "pinball_q90": pinball(g["target"], g["q90"], 0.9),
                     "coverage_pct": 100 * coverage(g["target"], g["q10"], g["q90"]),
                     "mean_width": mean_width(g["q10"], g["q90"])})
    return pd.DataFrame(rows)


def load_tables():
    raw = pd.read_parquet(LGBM_QUANTILES_RAW)
    final = pd.read_parquet(LGBM_QUANTILES)
    t10 = pd.read_parquet(LGBM_PREDICTIONS)
    targets = pd.read_parquet(FEATURES, columns=KEYS + ["target"])
    return raw, final, t10, targets


def build_and_save(overwrite=False):
    """Checks, then metrics saved once (no silent overwrite)."""
    if os.path.exists(LGBM_QUANTILES_METRICS) and not overwrite:
        raise FileExistsError(f"{LGBM_QUANTILES_METRICS} already exists. Use --overwrite.")
    raw, final, t10, targets = load_tables()
    counts = check_tables(raw, final, t10)
    print("Checks PASS:", counts)
    metrics = quantile_metrics(raw, final, t10, targets)
    metrics.to_csv(LGBM_QUANTILES_METRICS, index=False)
    print(f"Saved: {LGBM_QUANTILES_METRICS} ({len(metrics):,} rows)")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="T11: quantile checks and metrics")
    parser.add_argument("--overwrite", action="store_true", help="replace the metrics file")
    args = parser.parse_args()
    metrics = build_and_save(args.overwrite)
    pd.set_option("display.width", 220)
    print(headline(metrics).round(4).to_string())


if __name__ == "__main__":
    main()
