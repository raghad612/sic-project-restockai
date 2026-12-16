"""Scenario schema and validation for the What-If simulator.

Both parsers (LLM and rules) produce the same RAW dictionary:

    {
      "intent": "whatif" | "unsupported" | "unclear",
      "stock_change": null | {
          "action": "set" | "add" | "remove",
          "amount": number,
          "target": "item" | "family" | "all",
          "item_nbr": int or null,
          "family": str or null,
          "stated_current": number or null      # "from 10 to 30" -> 10
      },
      "policy_change": null | {"perishable": level or null, "nonperishable": level or null},
      "reason": str                              # why unsupported / unclear
    }

    level = "low" | "expected" | "high"  (also accepted: q10 | q50 | q90)

validate_raw() checks it against the saved orders of ONE store and ONE date and returns an
Interpretation. Nothing from the parser is trusted: every value is checked here in Python.
"""
import math
from dataclasses import dataclass, field

import pandas as pd

from src.decision import QUANTILES

LEVEL_TO_QUANTILE = {"low": "q10", "expected": "q50", "high": "q90",
                     "q10": "q10", "q50": "q50", "q90": "q90"}
QUANTILE_NAME = {"q10": "low", "q50": "expected", "q90": "high"}
POLICY_GROUPS = ["perishable", "nonperishable"]
STOCK_ACTIONS = ["set", "add", "remove"]
STOCK_TARGETS = ["item", "family", "all"]

MAX_STOCK = 100_000          # sanity limit for one product's stock (units or kg)
MAX_ITEMS_LISTED = 10        # item numbers listed in a clarification question

SUPPORTED_TEXT = ("I can simulate: (1) a different stock on hand for a product, a product group, "
                  "or zero stock for everything, and (2) a different ordering basis "
                  "(low, expected or high demand estimate) for perishable or other products. "
                  "Forecasts, prices and promotions cannot be changed.")


@dataclass(frozen=True)
class Choice:
    """A clarification question that the user can answer by picking one of these items."""
    message: str
    items: list


def with_item(raw, item_nbr):
    """Copy of a RAW scenario with its stock change narrowed to one picked item."""
    new = dict(raw)
    new["stock_change"] = dict(raw["stock_change"], target="item", item_nbr=int(item_nbr))
    return new


@dataclass(frozen=True)
class StockChange:
    action: str                 # set | add | remove
    amount: float
    items: tuple                # item_nbr values the change applies to (already resolved)
    target: str                 # item | family | all (as understood)
    family: str | None = None


@dataclass(frozen=True)
class Scenario:
    stock: StockChange | None = None
    policy: dict = field(default_factory=dict)   # partial: {"perishable": "q90"}

    def is_empty(self):
        return self.stock is None and not self.policy


@dataclass
class Interpretation:
    status: str                         # ok | clarify | unsupported
    scenario: Scenario | None = None
    message: str = ""                   # question to ask, or reason for rejecting
    source: str = "rules"               # llm | rules
    warnings: list = field(default_factory=list)
    llm_error: str | None = None        # why the LLM answer was not used (if it was not)
    raw: dict | None = None             # parser output, for the "technical details" view
    choices: list = field(default_factory=list)   # item numbers the user can pick to resolve a question


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def family_key(name):
    """Family as plain upper-case text, same normalization as src/decision.py."""
    return str(name).strip().upper()


def as_number(value):
    """Return a finite float, or None. Booleans and text are not numbers here."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def as_item(value):
    """Return an int item number, or None."""
    x = as_number(value)
    if x is None or x != int(x):
        return None
    return int(x)


def level_to_quantile(level):
    if level is None:
        return None
    return LEVEL_TO_QUANTILE.get(str(level).strip().lower())


def clarify(message, raw, source, warnings=None, choices=None):
    return Interpretation("clarify", None, message, source, list(warnings or []), raw=raw,
                          choices=list(choices or []))


def items_text(item_ids):
    shown = ", ".join(str(i) for i in item_ids[:MAX_ITEMS_LISTED])
    more = len(item_ids) - MAX_ITEMS_LISTED
    return shown + (f" and {more} more" if more > 0 else "")


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def validate_raw(raw, orders, source="rules"):
    """Check a parser result against the saved orders of one store and date.
    Returns an Interpretation. Never raises for bad parser output."""
    if not isinstance(raw, dict):
        return clarify("I could not understand the question. " + SUPPORTED_TEXT, raw, source)

    intent = str(raw.get("intent", "")).strip().lower()
    reason = str(raw.get("reason") or "").strip()
    if intent == "unsupported":
        message = (reason + " " if reason else "") + SUPPORTED_TEXT
        return Interpretation("unsupported", None, message.strip(), source, raw=raw)
    if intent == "unclear":
        return clarify((reason + " " if reason else "") + SUPPORTED_TEXT, raw, source)
    if intent != "whatif":
        return clarify("I could not understand the question. " + SUPPORTED_TEXT, raw, source)

    warnings = []

    # ---- policy change ----
    policy = {}
    policy_raw = raw.get("policy_change")
    if policy_raw is not None:
        if not isinstance(policy_raw, dict):
            return clarify("Which ordering basis should be used: low, expected or high demand estimate?",
                           raw, source)
        for group in POLICY_GROUPS:
            level = policy_raw.get(group)
            if level is None:
                continue
            quantile = level_to_quantile(level)
            if quantile not in QUANTILES:
                return clarify(f"'{level}' is not an ordering basis I know. "
                               "Choose low, expected or high demand estimate.", raw, source)
            policy[group] = quantile
        unknown_groups = sorted(set(policy_raw) - set(POLICY_GROUPS))
        if unknown_groups:
            warnings.append(f"Ignored unknown product groups in the policy change: {unknown_groups}.")
        if not policy:
            return clarify("Which ordering basis do you want (low, expected or high demand estimate), "
                           "and for perishable products, other products, or both?", raw, source)

    # ---- stock change ----
    stock = None
    stock_raw = raw.get("stock_change")
    if stock_raw is not None:
        result = validate_stock(stock_raw, orders)
        if isinstance(result, str):                     # a clarification question
            return clarify(result, raw, source, warnings)
        if isinstance(result, Choice):                  # "which item?" with a list to pick from
            return clarify(result.message, raw, source, warnings, choices=result.items)
        stock, stock_warnings = result
        warnings.extend(stock_warnings)

    scenario = Scenario(stock=stock, policy=policy)
    if scenario.is_empty():
        return clarify("What would you like to change? " + SUPPORTED_TEXT, raw, source, warnings)
    if stock is not None and stock_raw.get("ask_set_or_add"):
        # two valid readings (set N / add N): the user decides (Raghad, PR #52 review 2)
        n = f"{stock.amount:g}"
        what = describe(Scenario(stock=stock, policy={}), orders).replace("Set stock of ", "").replace(f" to {n}.", "")
        return clarify(f"Do you mean the stock of {what} becomes {n} (set to {n}), or {n} more than now "
                       f"(add {n})? Please ask again with 'set the stock to {n}' or 'add {n}'.", raw, source, warnings)
    return Interpretation("ok", scenario, "", source, warnings, raw=raw)


def validate_stock(stock_raw, orders):
    """Return (StockChange, warnings) or a clarification question (str)."""
    if not isinstance(stock_raw, dict):
        return "Which product's stock should change, and to what value?"

    action = str(stock_raw.get("action") or "").strip().lower()
    if action not in STOCK_ACTIONS:
        return "Should the stock be set to a value, increased, or decreased?"

    amount = as_number(stock_raw.get("amount"))
    if amount is None:
        return "What stock value should I use? Please give a number."
    if amount < 0:
        return "Stock cannot be negative. Please give a value of 0 or more."
    if amount > MAX_STOCK:
        return f"{amount:,.0f} is larger than the allowed limit of {MAX_STOCK:,}. Please check the value."

    target = str(stock_raw.get("target") or "").strip().lower()
    item_nbr = as_item(stock_raw.get("item_nbr"))
    family_raw = stock_raw.get("family")
    family = family_key(family_raw) if family_raw not in (None, "") else None
    if target not in STOCK_TARGETS:
        target = "item" if item_nbr is not None else ("family" if family else "")

    all_items = [int(i) for i in orders["item_nbr"]]
    families = orders.assign(_f=orders["family"].astype(str).map(family_key))
    warnings = []

    if target == "item":
        if item_nbr is None:
            return "Which product (item number) should I change?"
        if item_nbr not in all_items:
            return (f"Item {item_nbr} is not in the recommendations for this store and date. "
                    "Please check the item number.")
        items = [item_nbr]
        family = family_key(orders.loc[orders["item_nbr"] == item_nbr, "family"].iloc[0])
    elif target == "family":
        if not family:
            return "Which product group should I change?"
        rows = families[families["_f"] == family]
        if rows.empty:
            known = sorted(families["_f"].unique())
            return (f"There is no product group '{family}' for this store and date. "
                    f"Available groups: {', '.join(known)}.")
        items = sorted(int(i) for i in rows["item_nbr"])
        if len(items) > 1 and not (action == "set" and amount == 0):
            # one value must never be copied silently to several products
            return Choice(f"The group {family} has {len(items)} products here (items {items_text(items)}). "
                          "Which item do you mean? (Setting the whole group to zero stock is allowed.)", items)
    else:  # all
        if not (action == "set" and amount == 0):
            known = sorted(families["_f"].unique())
            return ("I could not tell which product you mean. Please name an item number or a product group "
                    f"(available here: {', '.join(known)}). Only 'zero stock for everything' can be applied "
                    "to all products at once.")
        items = sorted(all_items)

    # removing more than is in stock would make it negative: ask instead of clipping silently
    if action == "remove":
        current = stock_of(orders, items)
        if any(current[i] - amount < 0 for i in items):
            low = min(current[i] for i in items)
            return (f"The current stock is {low:g}, so removing {amount:g} would make it negative. "
                    "Please give a smaller amount or the new stock value.")

    stated = as_number(stock_raw.get("stated_current"))
    if stated is not None and len(items) == 1:
        actual = stock_of(orders, items)[items[0]]
        if abs(actual - stated) > 1e-9:
            warnings.append(f"You said the current stock is {stated:g}, but the saved recommendation uses "
                            f"{actual:g}. The comparison starts from the saved value ({actual:g}).")

    return StockChange(action, float(amount), tuple(items), target, family), warnings


def stock_of(orders, items):
    """{item_nbr: saved stock_on_hand} for the given items."""
    lookup = dict(zip(orders["item_nbr"].astype(int), orders["stock_on_hand"].astype(float)))
    return {int(i): lookup[int(i)] for i in items}


def describe(scenario, orders):
    """One plain sentence describing what will be simulated (shown as 'Understood as')."""
    parts = []
    s = scenario.stock
    if s is not None:
        if s.target == "all":
            who = "every product"
        elif len(s.items) == 1:
            who = f"item {s.items[0]} ({s.family})"
        else:
            who = f"all {len(s.items)} products in {s.family}"
        verb = {"set": f"set stock of {who} to {s.amount:g}",
                "add": f"add {s.amount:g} to the stock of {who}",
                "remove": f"remove {s.amount:g} from the stock of {who}"}[s.action]
        parts.append(verb)
    for group in POLICY_GROUPS:
        if group in scenario.policy:
            label = "perishable products" if group == "perishable" else "other (non-perishable) products"
            parts.append(f"order {label} against the {QUANTILE_NAME[scenario.policy[group]]} demand estimate")
    text = "; ".join(parts)
    return text[:1].upper() + text[1:] + "." if text else ""


def slice_summary(orders):
    """Facts about the slice the parsers may use: families and item numbers per family."""
    df = pd.DataFrame({"item_nbr": orders["item_nbr"].astype(int),
                       "family": orders["family"].astype(str).map(family_key)})
    return {fam: sorted(group["item_nbr"].tolist()) for fam, group in df.groupby("family")}
