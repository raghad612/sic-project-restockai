"""T19: demonstration decision layer.

Turns the final T11 forecast range (q10, q50, q90) and stock on hand into a recommended
order quantity for each store-item-day. No model is trained or loaded here.

DEMO: everything marked DEMO is an assumption for this demonstration, not a business rule
validated against operational data. This is not an optimized or operationally validated policy.
- DEMO policy: perishable items use q50, non-perishable items use q90 (passed in as `policy`).
- DEMO stock: with no stock table the caller must choose stock_mode="demo_zero" (stock = 0).
- DEMO rounding: count families round UP to whole units; kg and mixed families are not rounded.
  No real order increments, pack sizes or minimum order quantities are defined.
- DEMO timing: the order is placed at the end of the previous day and serves `date` the next
  morning. stock_on_hand is the stock at the end of the previous day. Incoming orders are
  ignored. This does not establish a real supplier lead time.

q50 is the T10 LightGBM regression_l1 prediction used as a median approximation, not a
separately trained 50% quantile. q10, q50 and q90 are validated, never repaired, and copied
unchanged into the output.
"""
import os

import numpy as np
import pandas as pd

from src.evaluate import KG_FAMILIES, MIXED_FAMILIES, unit_type

KEYS = ["date", "store_nbr", "item_nbr"]
QUANTILES = ["q10", "q50", "q90"]
FORECAST_COLUMNS = KEYS + ["family", "perishable"] + QUANTILES
OUTPUT_COLUMNS = FORECAST_COLUMNS + ["stock_on_hand", "stock_source", "rule_used", "order_qty"]

POLICY_KEYS = ["perishable", "nonperishable"]   # policy = {"perishable": "q50", "nonperishable": "q90"}
N_EXAMPLES = 3                                  # example keys shown in an error message


def family_names(df):
    """Family as plain upper-case text, the same normalization as src/evaluate.py.
    Why: family is stored as a category column."""
    return df["family"].astype(str).str.strip().str.upper()


def example_keys(df, mask):
    """A few keys of the failing rows for the error message, never the whole table."""
    return df.loc[mask, KEYS].head(N_EXAMPLES).to_dict("records")


def fail_if(df, mask, message):
    """Raise ValueError with the failure count and example keys if any row fails."""
    n_bad = int(np.sum(mask))
    if n_bad > 0:
        raise ValueError(f"{message}: {n_bad:,} rows, e.g. {example_keys(df, mask)}")


def missing_family_mask(df):
    """Rows with a null or empty family name.
    Decision (Raghad, Dec 11, #44): src/evaluate.py and src/config.py have no complete list
    of the 15 families, so no second family list is created and unit_type() is not changed.
    Only null or empty family names are rejected. A new, unrecognized family would fall back
    to "count" in unit_type() and be rounded up (documented under Open in PROGRESS.md).
    Stage 0 checked that all 15 families in the real T11 table are known."""
    names = df["family"].astype("object")
    is_null = names.isna().to_numpy()
    is_empty = names.astype(str).str.strip().eq("").to_numpy()
    return is_null | is_empty


def validate_forecasts(df, policy):
    """Check the final T11 table and the policy. Raise ValueError if anything is invalid.
    Never repairs or modifies df: no sorting, clipping, rounding or filling."""
    # 1. required columns (every later check needs them)
    missing = [c for c in FORECAST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required forecast columns: {missing}")
    # empty input cannot be validated or ordered
    if len(df) == 0:
        raise ValueError("forecast table is empty: 0 rows")
    

    # 2. policy must name valid forecast columns
    if not isinstance(policy, dict) or sorted(policy) != sorted(POLICY_KEYS):
        raise ValueError(f"policy must be a dict with keys {POLICY_KEYS}, got {policy!r}")
    bad_columns = {k: v for k, v in policy.items() if v not in QUANTILES}
    if bad_columns:
        raise ValueError(f"policy refers to columns that are not {QUANTILES}: {bad_columns}")

    # 3. one row per forecast key
    fail_if(df, df.duplicated(KEYS, keep=False), "duplicate forecast keys")

    # 4. q10, q50, q90: numeric, no null/NaN/inf, no negatives
    for c in QUANTILES:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"{c} is not numeric (dtype {df[c].dtype})")
        values = df[c].to_numpy(dtype="float64")
        fail_if(df, ~np.isfinite(values), f"{c} has null, NaN or infinite values")
        fail_if(df, values < 0, f"{c} has negative values")

    # 5. order, exact comparisons, no tolerance
    fail_if(df, (df["q10"] > df["q50"]).to_numpy(), "q10 > q50")
    fail_if(df, (df["q50"] > df["q90"]).to_numpy(), "q50 > q90")

    # 6. perishable: only 0 and 1, as boolean or integer, no nulls
    p = df["perishable"]
    fail_if(df, p.isna().to_numpy(), "perishable has null values")
    if not (pd.api.types.is_bool_dtype(p) or pd.api.types.is_integer_dtype(p)):
        raise ValueError(f"perishable must be boolean or integer 0/1 (dtype {p.dtype})")
    fail_if(df, (~p.isin([0, 1])).to_numpy(), "perishable has values other than 0/1")

        # 7. family: null or empty names rejected (see missing_family_mask for the decision)
    fail_if(df, missing_family_mask(df), "null or empty family names")


def resolve_stock(df, stock, stock_mode):
    """Return a copy of df with stock_on_hand (float64) and stock_source added, same rows.
    Two explicit modes (issue section 3):
    A. stock=None: allowed only with stock_mode="demo_zero" (DEMO: stock 0 for every row).
    B. stock table: one finite, non-negative stock_on_hand per forecast key, merged on the keys.
    Never assumes zero stock silently, never fills missing stock, never broadcasts one value."""
    out = df.copy()

    # A. no stock table: zero stock only when explicitly chosen
    if stock is None:
        if stock_mode != "demo_zero":
            raise ValueError('no stock table given: pass stock_mode="demo_zero" explicitly '
                             "(stock is never assumed to be 0 silently)")
        out["stock_on_hand"] = 0.0           # DEMO stock
        out["stock_source"] = "demo_zero"
        return out

    # B. stock table supplied
    if stock_mode is not None:
        # Why: a table with stock_mode="demo_zero" is contradictory, and no other mode exists.
        raise ValueError(f"stock table given together with stock_mode={stock_mode!r}: "
                         "use stock_mode=None with a stock table")
    if not isinstance(stock, pd.DataFrame):
        # Why: one scalar value would be broadcast to every store-item row.
        raise ValueError("stock must be a DataFrame with one row per forecast key")

    missing = [c for c in KEYS + ["stock_on_hand"] if c not in stock.columns]
    if missing:
        raise ValueError(f"stock table is missing columns: {missing}")

    fail_if(stock, stock.duplicated(KEYS, keep=False), "duplicate stock keys")

    if not pd.api.types.is_numeric_dtype(stock["stock_on_hand"]):
        raise ValueError(f"stock_on_hand is not numeric (dtype {stock['stock_on_hand'].dtype})")
    values = stock["stock_on_hand"].to_numpy(dtype="float64")
    fail_if(stock, ~np.isfinite(values), "stock_on_hand has null, NaN or infinite values")
    fail_if(stock, np.less(values, 0), "stock_on_hand has negative values")

        # left merge on the keys only: keeps every forecast row in its order; extra stock rows
    # with keys absent from the forecast are ignored; the indicator finds keys with no stock row
    merged = out[KEYS].merge(stock[KEYS + ["stock_on_hand"]], on=KEYS, how="left",
                             validate="one_to_one", indicator=True)
    fail_if(merged, (merged["_merge"] == "left_only").to_numpy(), "forecast keys with no stock row")

    # Why: copy only the stock values back, so forecast columns keep their exact values and
    # dtypes (a merge can change key dtypes when the stock table uses other integer types).
    out["stock_on_hand"] = merged["stock_on_hand"].to_numpy(dtype="float64")
    out["stock_source"] = "provided"
    return out


    # DEMO rounding: unit types whose order quantity is rounded UP to a whole unit.
# kg and mixed are not rounded. Unit types come from the existing mapping in src/evaluate.py.
ROUND_UP_UNIT_TYPES = ["count"]
# Only for the ceiling: removes float noise (3.0000000001 must stay 3, not become 4).
# Never used on forecast values or in quantile validation.
CEIL_TOLERANCE = 1e-9


def recommend_orders(df, policy, stock=None, stock_mode=None):
    """DEMO decision layer: one recommended order quantity per store-item-day.
    1. validate the forecast table and the policy (raises ValueError, never repairs)
    2. resolve stock (explicit demo_zero or a provided stock table)
    3. selected = policy column for the row's perishable flag
    4. order_qty = max(0, selected - stock_on_hand)
    5. count families rounded UP to a whole unit; kg and mixed not rounded
    Returns exactly OUTPUT_COLUMNS, sorted by date, store_nbr, item_nbr.
    q10, q50 and q90 are copied unchanged. df is never modified."""
    validate_forecasts(df, policy)
    data = resolve_stock(df[FORECAST_COLUMNS], stock, stock_mode)

    # 3. policy column per row, chosen only by the perishable flag and the supplied policy
    is_perishable = data["perishable"].astype(bool).to_numpy()
    perishable_values = data[policy["perishable"]].to_numpy(dtype="float64")
    nonperishable_values = data[policy["nonperishable"]].to_numpy(dtype="float64")
    selected = np.where(is_perishable, perishable_values, nonperishable_values)
    rule_used = np.where(is_perishable,
                         "perishable_" + policy["perishable"],
                         "nonperishable_" + policy["nonperishable"])

    # 4. unrounded recommendation
    stock_values = data["stock_on_hand"].to_numpy(dtype="float64")
    order = np.maximum(0.0, selected - stock_values)

    # 5. DEMO rounding by unit type (existing mapping, no second family list)
    units = family_names(data).map(unit_type).to_numpy()
    round_up = np.isin(units, ROUND_UP_UNIT_TYPES)
    # Why "+ 0.0": ceil of a tiny negative number gives -0.0; adding 0.0 turns it into 0.0.
    rounded = np.maximum(np.ceil(order - CEIL_TOLERANCE), 0.0) + 0.0
    order_qty = np.where(round_up, rounded, order)

    data["rule_used"] = rule_used
    # Why "+ 0.0": a zero order must be positive 0.0, never -0.0 (kg and mixed rows included).
    data["order_qty"] = (order_qty + 0.0).astype("float64")
    # exact agreed columns and order; rows sorted by key (values are not changed by sorting rows)
    out = data[OUTPUT_COLUMNS].sort_values(KEYS, kind="mergesort").reset_index(drop=True)
    return out


def save_orders(out, path, overwrite=False):
    """Save the recommend_orders output as parquet.
    Refuses to replace an existing file unless overwrite=True (same pattern as src/lgbm.py).
    Raises ValueError if the columns are not exactly OUTPUT_COLUMNS in the agreed order."""
    if list(out.columns) != OUTPUT_COLUMNS:
        raise ValueError(f"columns must be exactly {OUTPUT_COLUMNS}, got {list(out.columns)}")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} already exists. Use overwrite=True to replace it.")
    out.to_parquet(path, index=False)
