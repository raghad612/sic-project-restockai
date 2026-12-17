"""Presentation helpers for the ReStock AI app: no Streamlit code, so they can be tested directly.

Everything here is DISPLAY ONLY. It formats numbers, builds plain-English text from the decision-layer
columns and filters rows. It never changes q10, q50, q90 or order_qty, and it never re-implements the
ordering rules: order quantities always come from src.decision.recommend_orders (see app/logic.py).
"""
import re

import numpy as np
import pandas as pd

from src.evaluate import unit_type

EPS = 1e-9

UNIT_LABEL = {"count": "units", "kg": "kg", "mixed": "units / kg"}

# forecast column -> plain business wording
BASIS_NAME = {"q10": "Lower demand estimate", "q50": "Expected demand estimate", "q90": "Higher demand estimate"}
BASIS_SHORT = {"q10": "Lower demand", "q50": "Expected demand", "q90": "Higher demand"}
BASIS_BLURB = {
    "q10": "Order closer to the lower forecast.",
    "q50": "Order based on the central forecast.",
    "q90": "Allow for higher possible demand.",
}
BASIS_CHOICE = {"q10": "Lower", "q50": "Expected", "q90": "Higher"}

QUICK_FILTERS = ["all", "order", "no_order", "perishable_order"]
KIND_OPTIONS = ["All", "Perishable", "Other"]
SORT_OPTIONS = {
    "group": "Product group, then largest order",
    "order": "Largest order first (units and kg mixed)",
    "item": "Item ID",
}


STATUS_TEXT = {"up": "▲ Increased", "down": "▼ Decreased", "same": "No change"}


# ---------- formatting ----------
def unit_of(family):
    """kg / count / mixed, from the one existing mapping in src.evaluate."""
    return unit_type(str(family).strip().upper())


def fmt_num(x, decimals=1):
    """12.0 -> '12', 12.345 -> '12.3'. Display only; never rounds the stored value."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    text = f"{float(x):,.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def fmt_signed(x):
    """+12 / -5 / 0 using a real minus sign."""
    if abs(x) < EPS:
        return "0"
    return ("+" if x > 0 else "−") + fmt_num(abs(x))


def fmt_date(d):
    """Monday, 31 July 2017"""
    d = pd.Timestamp(d)
    return f"{d:%A}, {d.day} {d:%B %Y}"


def pretty_family(name):
    """'LIQUOR,WINE,BEER' -> 'Liquor, wine, beer'; 'BREAD/BAKERY' -> 'Bread / bakery'; 'GROCERY I' -> 'Grocery I'."""
    s = str(name).strip()
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    s = s.lower().capitalize()
    return re.sub(r"\b(i{1,3}|iv|v)\b$", lambda m: m.group(1).upper(), s)


def parse_rule(rule):
    """'nonperishable_q90' -> ('nonperishable', 'q90')."""
    group, _, q = str(rule).rpartition("_")
    return group, q


def basis_of(rule):
    return parse_rule(rule)[1]


def basis_label(rule):
    """'nonperishable_q90' -> 'Higher demand'."""
    return BASIS_SHORT[basis_of(rule)]


# ---------- explanations ----------
def explain(row):
    """One deterministic sentence from the actual decision-layer values of one row.
    row needs: family, q10, q50, q90, stock_on_hand, stock_source, rule_used, order_qty."""
    q = basis_of(row["rule_used"])
    unit = UNIT_LABEL[unit_of(row["family"])]
    demand = float(row[q])
    stock = float(row["stock_on_hand"])
    order = float(row["order_qty"])
    name = BASIS_SHORT[q].lower() + " estimate"
    assumed = row.get("stock_source") == "demo_zero"
    stock_txt = (f"{fmt_num(stock)} {unit} assumed in stock (stock is not measured yet)" if assumed
                 else f"{fmt_num(stock)} {unit} in stock")
    if order <= EPS:
        if demand <= EPS:
            return f"The {name} is 0 {unit}, so no order is suggested."
        return (f"The {name} is {fmt_num(demand)} {unit} and {stock_txt}, "
                f"which already covers it, so no order is suggested.")
    text = (f"Based on the {name} of {fmt_num(demand)} {unit} and {stock_txt}, "
            f"the suggested order is {fmt_num(order)} {unit}.")
    gap = max(demand - stock, 0.0)
    if unit_of(row["family"]) == "count" and abs(order - gap) > EPS:
        text += f" The gap of {fmt_num(gap)} is rounded up to whole units."
    return text


# ---------- summary and filtering ----------
def summarize(orders):
    """Counts that help the manager decide where to look. Kilograms and units are never added together."""
    has_order = orders["order_qty"] > EPS
    return {
        "total": int(len(orders)),
        "to_order": int(has_order.sum()),
        "no_order": int((~has_order).sum()),
        "perishable_order": int((has_order & orders["perishable"].astype(bool)).sum()),
        "groups": int(orders["family"].astype(str).nunique()),
    }


def filter_orders(orders, quick="all", search="", groups=(), kind="All"):
    """Return the rows that match every active filter, in the original order.
    quick: all | order | no_order | perishable_order; kind: All | Perishable | Other;
    search matches the item ID or the product group (case-insensitive)."""
    df = orders
    mask = pd.Series(True, index=df.index)
    has_order = df["order_qty"] > EPS
    if quick == "order":
        mask &= has_order
    elif quick == "no_order":
        mask &= ~has_order
    elif quick == "perishable_order":
        mask &= has_order & df["perishable"].astype(bool)
    if kind == "Perishable":
        mask &= df["perishable"].astype(bool)
    elif kind == "Other":
        mask &= ~df["perishable"].astype(bool)
    if groups:
        mask &= df["family"].astype(str).isin(list(groups))
    term = str(search or "").strip().lower()
    if term:
        ids = df["item_nbr"].astype(str)
        fam = df["family"].astype(str).str.lower() + " " + df["family"].astype(str).map(pretty_family).str.lower()
        mask &= ids.str.contains(re.escape(term)) | fam.str.contains(re.escape(term))
    return df[mask]


def sort_orders(df, how="group"):
    """Stable display sort (group | order | item | group_item). The stored values are untouched."""
    df = df.assign(_fam=df["family"].astype(str))
    if how == "order":
        out = df.sort_values(["order_qty", "item_nbr"], ascending=[False, True], kind="mergesort")
    elif how == "item":
        out = df.sort_values("item_nbr", kind="mergesort")
    elif how == "group_item":
        out = df.sort_values(["_fam", "item_nbr"], kind="mergesort")
    else:
        out = df.sort_values(["_fam", "order_qty", "item_nbr"], ascending=[True, False, True], kind="mergesort")
    return out.drop(columns="_fam")


# ---------- display frames (rounded, renamed copies for the tables; the source frames are never modified) ----------
def orders_table(df):
    """Columns of the Recommended orders table."""
    return pd.DataFrame({
        "item": df["item_nbr"].astype(str),
        "group": df["family"].astype(str).map(pretty_family),
        "order": df["order_qty"].round(1),
        "unit": df["family"].map(unit_of).map(UNIT_LABEL),
        "q50": df["q50"].round(1), "q10": df["q10"].round(1), "q90": df["q90"].round(1),
        "stock": df["stock_on_hand"].round(1),
        "basis": df["rule_used"].map(basis_label),
    })


def whatif_table(view):
    """Columns of the What-if table. `view` needs the scenario result, the comparison and a `unit` column."""
    return pd.DataFrame({
        "item": view["item_nbr"].astype(str),
        "group": view["family"].astype(str).map(pretty_family),
        "unit": view["unit"].map(UNIT_LABEL),
        "q50": view["q50"].round(1),
        "stock_on_hand": view["stock_on_hand"].round(3),
        "basis": view["rule_used"].map(basis_label),
        "original_order": view["original_order"].round(1),
        "new_order": view["new_order"].round(1),
        "delta": view["delta"].round(1),
        "status": view["status"].map(STATUS_TEXT),
    })
