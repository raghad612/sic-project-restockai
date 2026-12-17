"""What-If scenario state and comparison, with no Streamlit code so it can be tested directly.

A scenario belongs to one store and one date. Stock edits are stored by item ID (never by row position),
so filtering or sorting the table cannot move an edit onto the wrong product.
"""
from typing import TypedDict

import numpy as np
import pandas as pd

from app.logic import DEFAULT_POLICY
from app.present import EPS


class Scenario(TypedDict):
    stock: dict[int, float]        # item_nbr -> edited stock (only items that differ from the saved stock)
    policy: dict[str, str]         # current ordering strategy per group
    base_policy: dict[str, str]    # the strategy of the saved recommendation ("original")
    nonce: int                     # bumped to remount the stock grid after a reset or a rejected edit


def scope_key(store, date) -> str:
    return f"{int(store)}_{pd.Timestamp(date):%Y%m%d}"


def new_scenario(base_policy=None) -> Scenario:
    base = dict(base_policy or DEFAULT_POLICY)
    return {"stock": {}, "policy": dict(base), "base_policy": base, "nonce": 0}


def get_scenario(scenarios, scope, base_policy=None) -> Scenario:
    """Return the scenario of this store and date, creating an untouched one if needed.
    base_policy is only used when the scenario is created."""
    if scope not in scenarios:
        scenarios[scope] = new_scenario(base_policy)
    return scenarios[scope]


def stock_values(baseline, edits, item_ids):
    """One stock value per item, in the order of item_ids: the edit if there is one, else the baseline."""
    return [float(edits.get(i, baseline[i])) for i in item_ids]


def fold_edits(edits, baseline, shown_ids, edited_rows, column="stock_on_hand"):
    """Merge the grid's edits into the scenario.

    shown_ids: item IDs in the row order of the grid at the time of the edit.
    edited_rows: Streamlit data_editor state, {row position: {column: new value}}.
    Returns (new_edits, problems). A blank, non-numeric, infinite or negative value is rejected: the
    item keeps its previous stock and a plain-English problem is returned. A value equal to the
    baseline removes the edit."""
    new = dict(edits)
    problems = []
    for pos, change in (edited_rows or {}).items():
        if column not in change:
            continue
        item = shown_ids[int(pos)]
        raw = change[column]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        if not np.isfinite(value) or value < 0:
            shown = "blank" if raw is None or (isinstance(raw, float) and np.isnan(raw)) else str(raw)
            problems.append(f"Item {item}: stock must be a number that is 0 or more (got {shown}). "
                            "The previous value was kept.")
            continue
        if abs(value - baseline[item]) < 1e-12:
            new.pop(item, None)
        else:
            new[item] = value
    return new, problems


def compare_orders(original, result):
    """Per product: original order, scenario order, difference and status. Rows are matched on item_nbr."""
    both = result[["item_nbr", "order_qty"]].rename(columns={"order_qty": "new_order"}).merge(
        original[["item_nbr", "order_qty"]].rename(columns={"order_qty": "original_order"}),
        on="item_nbr", validate="one_to_one")
    both["delta"] = both["new_order"] - both["original_order"]
    both["status"] = np.where(both["delta"] > EPS, "up", np.where(both["delta"] < -EPS, "down", "same"))
    return both


def scenario_totals(frame):
    """Totals per unit type for original and scenario orders, as {"count": (original, scenario),
    "kg": (original, scenario)}. Mixed-unit items are never added to either total; their number is
    returned under "mixed" so the page can say they were left out."""
    out = {}
    for unit in ("count", "kg"):
        sub = frame[frame["unit"] == unit]
        out[unit] = (float(sub["original_order"].sum()), float(sub["new_order"].sum()))
    out["mixed"] = int((frame["unit"] == "mixed").sum())
    return out
