"""T20: app logic with no Streamlit code, so it can be tested directly.

Hard rules (issue #45): this module never trains or loads a model, never changes q10, q50 or q90,
and never copies the decision rules. Order quantities come only from src.decision.recommend_orders.
"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.decision import FORECAST_COLUMNS, KEYS, OUTPUT_COLUMNS, QUANTILES, recommend_orders

ORDERS_PATH_ENV = "RESTOCK_ORDERS_PATH"   # path to orders_v1.parquet; unset means use the STUB
DEFAULT_POLICY = {"perishable": "q50", "nonperishable": "q90"}   # the T19 DEMO policy (display default only)
STUB_FAMILIES = ["GROCERY I", "BEVERAGES", "CLEANING", "DAIRY", "DELI", "BREAD/BAKERY",
                 "PRODUCE", "MEATS", "POULTRY", "PERSONAL CARE"]
PERISHABLE_FAMILIES = {"DAIRY", "DELI", "BREAD/BAKERY", "PRODUCE", "MEATS", "POULTRY"}


def make_stub(seed=42, n_stores=4, n_items=10, n_days=5):
    """STUB: fake forecasts with the real 12-column schema (about 200 rows). Not model output.
    Orders are made by the real recommend_orders with DEMO zero stock, so the schema is exact."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2017-07-24", periods=n_days)
    stores = [11, 24, 31, 44][:n_stores]
    items = [900000 + 17 * i for i in range(n_items)]
    fam = {it: STUB_FAMILIES[i % len(STUB_FAMILIES)] for i, it in enumerate(items)}
    rows = []
    for d in dates:
        for s in stores:
            for it in items:
                q50 = float(rng.gamma(2.0, 6.0))
                q10 = float(q50 * rng.uniform(0.3, 0.8))
                q90 = float(q50 * rng.uniform(1.2, 2.2))
                rows.append((d, s, it, fam[it], int(fam[it] in PERISHABLE_FAMILIES), q10, q50, q90))
    fc = pd.DataFrame(rows, columns=FORECAST_COLUMNS)
    fc["date"] = pd.to_datetime(fc["date"])
    fc["family"] = fc["family"].astype("category")
    return recommend_orders(fc, DEFAULT_POLICY, stock_mode="demo_zero")


def orders_source():
    """Return the configured parquet path, or None when the STUB is used."""
    path = os.environ.get(ORDERS_PATH_ENV, "").strip()
    return path or None


def check_saved_columns(columns) -> None:
    """Raise ValueError if a saved orders table lacks any of the T19 output columns.
    `explanation` is the only optional column and is not part of OUTPUT_COLUMNS."""
    missing = [c for c in OUTPUT_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"the saved orders table is missing columns: {missing}")


def saved_policy(orders):
    """The ordering policy that produced a saved slice, read from its `rule_used` column.
    Returns None when the rows of one group disagree (then the original policy is unknown).
    A group with no rows keeps the demonstration default."""
    policy = dict(DEFAULT_POLICY)
    flags = orders["perishable"].astype(bool)
    for group, is_perishable in (("perishable", True), ("nonperishable", False)):
        rules = set(orders.loc[flags == is_perishable, "rule_used"].astype(str))
        if len(rules) > 1:
            return None
        if rules:
            quantile = rules.pop().rpartition("_")[2]
            if quantile not in QUANTILES:
                return None
            policy[group] = quantile
    return policy


def load_choices(path):
    """Dates and stores available, reading only those two columns (the real table has 374,738 rows).
    Raises OSError if the file cannot be read and ValueError if it is not a valid orders table."""
    if path is None:
        df = make_stub()
    else:
        check_saved_columns(pq.read_schema(path).names)
        df = pd.read_parquet(path, columns=["date", "store_nbr"])
    dates = sorted(pd.to_datetime(df["date"]).dt.normalize().unique())
    stores = sorted(int(s) for s in df["store_nbr"].unique())
    return [pd.Timestamp(d) for d in dates], stores


def load_orders(path, date, store):
    """The one loading function: all rows of the table for one date and store (filtered before display).
    path=None gives the STUB. For a parquet file the filter is pushed into the reader."""
    date = pd.Timestamp(date)
    if path is None:
        df = make_stub()
        out = df[(pd.to_datetime(df["date"]) == date) & (df["store_nbr"] == int(store))]
    else:
        check_saved_columns(pq.read_schema(path).names)
        out = pd.read_parquet(path, filters=[("date", "==", date), ("store_nbr", "==", int(store))])
    return out.reset_index(drop=True)


def has_explanation(df):
    return "explanation" in df.columns


def forecasts_of(orders):
    """The forecast part of a saved-orders slice, exactly as stored."""
    return orders[FORECAST_COLUMNS].reset_index(drop=True)


def build_stock_table(forecasts, stock_values):
    """One stock row per forecast key (date, store_nbr, item_nbr). stock_values has one value per forecast row,
    in the same order. A single value is never broadcast to several items."""
    if len(stock_values) != len(forecasts):
        raise ValueError(f"need one stock value per item: got {len(stock_values)} for {len(forecasts)} items")
    stock = forecasts[KEYS].copy()
    stock["stock_on_hand"] = pd.to_numeric(pd.Series(list(stock_values)), errors="coerce").to_numpy()
    return stock


def run_whatif(forecasts, policy, stock_values):
    """Recompute orders with the existing T19 function. Returns (result, error_message).
    ValueError from T19 becomes a readable message instead of a crash."""
    try:
        stock = build_stock_table(forecasts, stock_values)
        return recommend_orders(forecasts, policy, stock=stock, stock_mode=None), None
    except ValueError as exc:
        return None, str(exc)
