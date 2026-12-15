"""Scenario execution: original vs simulated recommendation, both from T19 recommend_orders.

Input: the saved T19 orders of ONE store and ONE date (the 12 OUTPUT_COLUMNS) and a validated
Scenario. Steps:
1. take the forecast columns exactly as saved (never changed),
2. read the saved policy from rule_used and the saved stock from stock_on_hand,
3. recompute the ORIGINAL with recommend_orders and check it reproduces the saved order_qty,
4. apply the scenario to a COPY of the stock / policy only,
5. compute the SIMULATED orders with recommend_orders,
6. check the forecasts are identical in both results, and build the comparison.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.decision import FORECAST_COLUMNS, KEYS, OUTPUT_COLUMNS, QUANTILES, recommend_orders
from src.evaluate import unit_type
from src.whatif.schema import POLICY_GROUPS, family_key

REPRODUCE_TOLERANCE = 1e-9


class WhatIfError(Exception):
    """The saved table cannot be used for a simulation (shown as a message, never a crash)."""


@dataclass
class Simulation:
    comparison: pd.DataFrame      # one row per product, original vs simulated
    affected: list                # item_nbr whose INPUTS changed (stock or ordering basis)
    base_policy: dict
    new_policy: dict


def check_slice(orders):
    """The saved slice must have the T19 columns, one store, one date and one row per item."""
    missing = [c for c in OUTPUT_COLUMNS if c not in orders.columns]
    if missing:
        raise WhatIfError(f"the saved orders are missing columns: {missing}")
    if len(orders) == 0:
        raise WhatIfError("there are no saved orders for this store and date")
    if orders["store_nbr"].nunique() != 1 or pd.to_datetime(orders["date"]).nunique() != 1:
        raise WhatIfError("the simulator works on one store and one date at a time")
    if orders["item_nbr"].duplicated().any():
        raise WhatIfError("the saved orders have duplicate items")


def saved_policy(orders):
    """Policy that produced the saved slice, read from rule_used ("perishable_q50" -> q50).
    A group with no rows keeps the T19 DEMO default. Mixed rules in one group -> WhatIfError."""
    policy = {"perishable": "q50", "nonperishable": "q90"}      # T19 DEMO default
    flags = orders["perishable"].astype(bool)
    for group, is_perishable in (("perishable", True), ("nonperishable", False)):
        rules = set(orders.loc[flags == is_perishable, "rule_used"].astype(str))
        if len(rules) > 1:
            raise WhatIfError(f"the saved {group} products use more than one ordering rule: {sorted(rules)}")
        if rules:
            prefix, _, quantile = rules.pop().rpartition("_")
            if prefix != group or quantile not in QUANTILES:
                raise WhatIfError(f"unexpected rule_used value in the saved orders: {prefix}_{quantile}")
            policy[group] = quantile
    return policy


def stock_table(forecasts, values):
    """One stock row per forecast key, in forecast order (never one value broadcast)."""
    stock = forecasts[KEYS].copy()
    stock["stock_on_hand"] = np.asarray(values, dtype="float64")
    return stock


def apply_stock(base_stock, change):
    """New {item: stock}. Only the items of the change are touched."""
    new = dict(base_stock)
    if change is None:
        return new
    for item in change.items:
        if change.action == "set":
            new[item] = change.amount
        elif change.action == "add":
            new[item] = base_stock[item] + change.amount
        elif change.action == "remove":
            new[item] = base_stock[item] - change.amount
        if not np.isfinite(new[item]) or new[item] < 0:
            raise WhatIfError(f"the new stock of item {item} would be {new[item]:g}; stock must be 0 or more")
    return new


def run_scenario(orders, scenario):
    """Return a Simulation. Raises WhatIfError with a readable message if anything is wrong."""
    check_slice(orders)
    saved = orders.sort_values(KEYS, kind="mergesort").reset_index(drop=True)
    forecasts = saved[FORECAST_COLUMNS].copy()
    items = [int(i) for i in saved["item_nbr"]]
    base_stock = dict(zip(items, saved["stock_on_hand"].astype("float64")))
    base_policy = saved_policy(saved)

    try:
        original = recommend_orders(forecasts, base_policy,
                                    stock=stock_table(forecasts, [base_stock[i] for i in items]))
    except ValueError as exc:
        raise WhatIfError(f"the saved forecasts could not be used: {exc}") from exc

    # the original must be reproducible from the saved inputs, otherwise a comparison is meaningless
    diff = np.abs(original["order_qty"].to_numpy() - saved["order_qty"].to_numpy(dtype="float64"))
    if (original["item_nbr"].to_numpy() != saved["item_nbr"].to_numpy()).any() or (diff > REPRODUCE_TOLERANCE).any():
        raise WhatIfError("the saved order quantities could not be reproduced with the decision layer, "
                          "so a comparison would not be reliable")

    new_policy = dict(base_policy)
    new_policy.update({g: q for g, q in scenario.policy.items() if g in POLICY_GROUPS})
    new_stock = apply_stock(base_stock, scenario.stock)

    try:
        simulated = recommend_orders(forecasts, new_policy,
                                     stock=stock_table(forecasts, [new_stock[i] for i in items]))
    except ValueError as exc:
        raise WhatIfError(f"the scenario could not be calculated: {exc}") from exc

    # forecasts must be identical in the saved table, the original and the simulated result
    for column in QUANTILES:
        a = saved[column].to_numpy(dtype="float64")
        if not (np.array_equal(a, original[column].to_numpy(dtype="float64"))
                and np.array_equal(a, simulated[column].to_numpy(dtype="float64"))):
            raise WhatIfError(f"internal check failed: forecast column {column} changed")

    comparison = build_comparison(saved, original, simulated)
    affected = comparison.loc[comparison["input_changed"], "item_nbr"].astype(int).tolist()
    return Simulation(comparison, affected, base_policy, new_policy)


def build_comparison(saved, original, simulated):
    out = pd.DataFrame({
        "item_nbr": saved["item_nbr"].astype(int).to_numpy(),
        "family": saved["family"].astype(str).map(family_key).to_numpy(),
        "perishable": saved["perishable"].astype(bool).to_numpy(),
        "q10": saved["q10"].to_numpy(dtype="float64"),
        "q50": saved["q50"].to_numpy(dtype="float64"),
        "q90": saved["q90"].to_numpy(dtype="float64"),
        "stock_before": original["stock_on_hand"].to_numpy(dtype="float64"),
        "stock_after": simulated["stock_on_hand"].to_numpy(dtype="float64"),
        "rule_before": original["rule_used"].to_numpy(),
        "rule_after": simulated["rule_used"].to_numpy(),
        "order_before": original["order_qty"].to_numpy(dtype="float64"),
        "order_after": simulated["order_qty"].to_numpy(dtype="float64"),
    })
    out["unit"] = out["family"].map(unit_type)
    out["delta"] = out["order_after"] - out["order_before"] + 0.0
    out["input_changed"] = (out["stock_before"] != out["stock_after"]) | (out["rule_before"] != out["rule_after"])
    out["order_changed"] = np.abs(out["delta"]) > REPRODUCE_TOLERANCE
    return out


def totals(comparison, items=None):
    """Order totals per unit type, original vs simulated: {"count": (before, after), "kg": (...),
    "mixed": n_mixed_rows}. Mixed-unit products are never added to a total."""
    frame = comparison if items is None else comparison[comparison["item_nbr"].isin(items)]
    out = {}
    for unit in ("count", "kg"):
        sub = frame[frame["unit"] == unit]
        out[unit] = (float(sub["order_before"].sum()), float(sub["order_after"].sum()))
    out["mixed"] = int((frame["unit"] == "mixed").sum())
    return out
