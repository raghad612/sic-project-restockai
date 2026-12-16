"""Explanation of a simulation: what changed and why the order is different.

Python writes a fact template with placeholders such as {order_after}. When an LLM is configured,
it WRITES the explanation from that template; fill() then inserts the numbers. The LLM text is
accepted when:
- it keeps the key placeholders (item / original order / new order, or the summary counts),
  uses no placeholder that is not in the template, and writes no digits of its own;
- it uses no banned claim words (savings, waste, cost, guarantee, ...);
- for one product, its direction words agree with the real change (no "increase" for a drop);
- it is short (at most MAX_WORDS words).
Otherwise the template is used. This module is separate from T21 (src/explain.py).
"""
import re

from src.whatif.llm import LLMError
from src.whatif.schema import QUANTILE_NAME

FOOTER = ("Simulated with the demonstration ordering policy and the saved forecasts; "
          "this is not a measured result.")
UNIT_WORD = {"count": "units", "kg": "kg", "mixed": "units or kg"}
MAX_WORDS = 90
PLACEHOLDER_RE = re.compile(r"\{([a-z0-9_]+)\}")
BANNED = ["save", "saves", "saving", "savings", "waste", "profit", "loss", "guarantee", "guaranteed",
          "will sell", "certainly", "definitely", "accurate", "accuracy", "never sell",
          "revenue", "cost", "costs", "price", "promotion"]
REQUIRED_SINGLE = ["item", "order_before", "order_after"]
REQUIRED_SUMMARY = []          # several products: any MIN_SUMMARY_PLACEHOLDERS of the counts/totals
MIN_SUMMARY_PLACEHOLDERS = 2
# direction words about the ORDER only ("the order drops", "a higher order"), not about stock.
# Checked on the text with every placeholder replaced by "num": "{n_down} lower orders" is a COUNT
# ("num lower orders"), not a claim, so an adjective right after "num" is ignored
# (Groq, real data, Dec 16: "...with {n_up} higher and {n_down} lower orders" was wrongly rejected).
UP_WORDS = (r"\border\w*\s+(?:\w+\s+){0,3}?(?:increase\w*|rise\w*|rose|grow\w*|goes up|go up|climb\w*|jump\w*)\b"
            r"|(?<!num )\b(?:higher|larger|bigger|increased)\s+(?:suggested\s+)?order")
DOWN_WORDS = (r"\border\w*\s+(?:\w+\s+){0,3}?(?:decrease\w*|drop\w*|fall\w*|fell|shrink\w*|goes down|go down|"
              r"reduce\w*)\b|(?<!num )\b(?:lower|smaller|reduced|decreased)\s+(?:suggested\s+)?order")

REWORD_SYSTEM = """You explain a What-If result to a supermarket manager in clear, friendly English.
You get facts written with placeholders in curly braces, e.g. {order_after}.
Strict rules:
- Write 2 or 3 short sentences that explain what changed and why the suggested order is different.
- Copy placeholders exactly, with their curly braces. Always use {required}.
  You may use the other placeholders from the facts; never invent new ones.
- Never write digits or numbers yourself. Numbers only come from the placeholders.
- Do not add facts, causes, costs, savings or predictions that are not in the facts.
- {direction}
Return only the explanation text."""


def fmt(x):
    """Display only: 30 -> '30', 12.345 -> '12.3'."""
    text = f"{float(x):.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return "0" if text == "-0" else text


def fmt_signed(x):
    x = float(x)
    if abs(x) < 1e-9:
        return "no change"
    return ("+" if x > 0 else "-") + fmt(abs(x))


def basis(rule):
    """'perishable_q50' -> 'expected'."""
    return QUANTILE_NAME[str(rule).rpartition("_")[2]]


def single_item_template(row):
    """(template, values) for one product whose inputs changed."""
    values = {
        "item": str(int(row["item_nbr"])), "family": str(row["family"]),
        "q10": fmt(row["q10"]), "q50": fmt(row["q50"]), "q90": fmt(row["q90"]),
        "stock_before": fmt(row["stock_before"]), "stock_after": fmt(row["stock_after"]),
        "basis_before": basis(row["rule_before"]), "basis_after": basis(row["rule_after"]),
        "selected_after": fmt(row[str(row["rule_after"]).rpartition("_")[2]]),
        "order_before": fmt(row["order_before"]), "order_after": fmt(row["order_after"]),
        "delta": fmt_signed(row["delta"]), "unit": UNIT_WORD[row["unit"]],
    }
    parts = []
    if row["stock_before"] != row["stock_after"]:
        parts.append("Stock on hand for item {item} ({family}) goes from {stock_before} to {stock_after} {unit}.")
    if row["rule_before"] != row["rule_after"]:
        parts.append("The order for item {item} ({family}) is now based on the {basis_after} demand estimate "
                     "instead of the {basis_before} estimate.")
    parts.append("The demand forecast does not change: low {q10}, expected {q50}, high {q90}.")
    parts.append("The order covers the {basis_after} estimate ({selected_after}) minus the stock on hand, "
                 "never below zero" + (", rounded up to whole units." if row["unit"] == "count" else "."))
    if not row["order_changed"]:
        parts.append("So the suggested order stays at {order_after} {unit}.")
    elif row["order_after"] == 0:
        parts.append("Stock now covers that estimate, so the suggested order drops from {order_before} "
                     "to {order_after} {unit}.")
    else:
        parts.append("So the suggested order changes from {order_before} to {order_after} {unit} ({delta}).")
    return " ".join(parts), values


def summary_template(comparison, affected, tot):
    """(template, values) for a scenario that changes several products."""
    rows = comparison[comparison["item_nbr"].isin(affected)]
    values = {"n_changed": str(len(rows)), "n_total": str(len(comparison)),
              "n_order_changed": str(int(rows["order_changed"].sum())),
              "n_up": str(int((rows["delta"] > 1e-9).sum())), "n_down": str(int((rows["delta"] < -1e-9).sum()))}
    parts = ["The scenario changes the inputs of {n_changed} of {n_total} products; "
             "{n_order_changed} of them get a different suggested order ({n_up} higher, {n_down} lower)."]
    count_before, count_after = tot["count"]
    if count_before or count_after:
        values.update(count_before=fmt(count_before), count_after=fmt(count_after))
        parts.append("Total order for products counted in units: {count_before} to {count_after}.")
    kg_before, kg_after = tot["kg"]
    if kg_before or kg_after:
        values.update(kg_before=fmt(kg_before), kg_after=fmt(kg_after))
        parts.append("Total order for products sold by weight: {kg_before} to {kg_after} kg.")
    parts.append("The demand forecasts do not change; each order is the chosen demand estimate minus the "
                 "stock on hand, never below zero.")
    return " ".join(parts), values


def fill(template, values):
    return template.format(**values)


def validate_reword(text, template, required=None, direction=None, min_placeholders=0):
    """Problems with an LLM explanation (empty list = accepted).
    required: placeholders that must appear (default: all placeholders of the template).
    direction: "up", "down" or "same"; checked against direction words about the order.
    min_placeholders: at least this many different placeholders must appear."""
    problems = []
    if not isinstance(text, str) or not text.strip():
        return ["empty answer"]
    allowed = set(PLACEHOLDER_RE.findall(template))
    must = set(required) if required is not None else allowed
    found = set(PLACEHOLDER_RE.findall(text))
    missing = sorted(must - found)
    unknown = sorted(found - allowed)
    if missing:
        problems.append(f"missing placeholders: {missing}")
    if unknown:
        problems.append(f"unknown placeholders: {unknown}")
    if len(found & allowed) < min_placeholders:
        problems.append(f"uses fewer than {min_placeholders} of the given numbers")
    rest = PLACEHOLDER_RE.sub(" ", text)
    if "{" in rest or "}" in rest:
        problems.append("stray brace")
    if re.search(r"\d", rest):
        problems.append("contains its own digits")
    lower = rest.lower()
    hits = [w for w in BANNED if re.search(r"\b" + re.escape(w) + r"\b", lower)]
    if hits:
        problems.append(f"banned words: {hits}")
    if len(text.split()) > MAX_WORDS:
        problems.append(f"longer than {MAX_WORDS} words")
    counted = PLACEHOLDER_RE.sub("num", text).lower()     # "{n_down} lower orders" -> "num lower orders"
    if direction in ("down", "same") and re.search(UP_WORDS, counted):
        problems.append("says the order goes up, but it does not")
    if direction in ("up", "same") and re.search(DOWN_WORDS, counted):
        problems.append("says the order goes down, but it does not")
    return problems


def direction_of(row):
    if not row["order_changed"]:
        return "same"
    return "up" if row["delta"] > 0 else "down"


DIRECTION_TEXT = {
    "up": "The suggested order goes UP. Do not say it drops, decreases or gets lower.",
    "down": "The suggested order goes DOWN. Do not say it rises, increases or gets higher.",
    "same": "The suggested order does NOT change. Do not say it rises or drops.",
    # several products: "up" / "down" above also apply (every changed order goes that way)
    None: "Describe the totals exactly as given; do not say anything rises or drops beyond them.",
}


def explain(simulation, llm=None):
    """Return (text, source, note, rejected). source is 'template' or 'llm'. note says why the LLM
    text was not used; rejected is that LLM text (placeholders not filled), for the details view."""
    comparison = simulation.comparison
    affected = simulation.affected
    if not affected:
        return ("The saved recommendation already uses these values, so no input changes and every "
                "suggested order stays the same. " + FOOTER, "template", None, None)
    from src.whatif.engine import totals         # local import keeps this module light
    if len(affected) == 1:
        row = comparison[comparison["item_nbr"] == affected[0]].iloc[0]
        template, values = single_item_template(row)
        required, direction, minimum = REQUIRED_SINGLE, direction_of(row), 0
    else:
        template, values = summary_template(comparison, affected, totals(comparison, affected))
        n_up, n_down = int(values["n_up"]), int(values["n_down"])
        # all changed orders go one way -> the text may not claim the other way
        direction = "up" if n_up and not n_down else "down" if n_down and not n_up else \
            "same" if not n_up and not n_down else None
        required, minimum = REQUIRED_SUMMARY, MIN_SUMMARY_PLACEHOLDERS

    text, source, note, rejected = template, "template", None, None
    if llm is not None:
        must = (", ".join("{" + p + "}" for p in required) if required
                else f"at least {MIN_SUMMARY_PLACEHOLDERS} of the placeholders")
        system = REWORD_SYSTEM.replace("{required}", must) \
                              .replace("{direction}", DIRECTION_TEXT[direction])
        try:
            answer = llm.generate(system, "Facts:\n" + template).strip().strip('"')
            problems = validate_reword(answer, template, required, direction, minimum)
            if problems:
                note = "LLM wording rejected (" + "; ".join(problems) + "); template used."
                rejected = answer
            else:
                text, source = answer, "llm"
        except LLMError as exc:
            note = f"LLM unavailable ({exc}); template used."
        except Exception as exc:
            note = f"LLM failed ({type(exc).__name__}); template used."
    try:
        filled = fill(text, values)
    except (KeyError, IndexError, ValueError):
        filled, source = fill(template, values), "template"
    return filled + " " + FOOTER, source, note, rejected
