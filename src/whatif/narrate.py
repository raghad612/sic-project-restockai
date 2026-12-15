"""Explanation of a simulation: what changed and why the order is different.

Python writes a template with placeholders such as {order_after}; the numbers are inserted by
fill(). An optional LLM may only REWORD the template text: its answer must keep exactly the same
placeholders, contain no digits of its own and no banned claim words, else the template is used.
This module is separate from T21 (src/explain.py) and does not import it.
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
          "will sell", "certainly", "definitely", "accurate", "accuracy", "always", "never sell",
          "revenue", "cost", "costs", "price", "promotion"]

REWORD_SYSTEM = """You rewrite a short explanation for a supermarket manager in clear, friendly English.
Strict rules:
- Keep EVERY placeholder in curly braces exactly as written, e.g. {order_after}. Do not add new ones.
- Do not write any digits or numbers yourself. Numbers only come from the placeholders.
- Do not add facts, causes, costs, savings or predictions that are not in the text.
- At most 3 sentences. Return only the rewritten text."""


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


def validate_reword(text, template):
    """Problems with an LLM rewording (empty list = accepted)."""
    problems = []
    if not isinstance(text, str) or not text.strip():
        return ["empty answer"]
    wanted = sorted(PLACEHOLDER_RE.findall(template))
    found = sorted(PLACEHOLDER_RE.findall(text))
    if sorted(set(found)) != sorted(set(wanted)):
        problems.append(f"placeholders differ: expected {sorted(set(wanted))}, got {sorted(set(found))}")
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
    return problems


def explain(simulation, llm=None):
    """Return (text, source, note). source is 'template' or 'llm'. note says why the LLM was not used."""
    comparison = simulation.comparison
    affected = simulation.affected
    if not affected:
        return ("The saved recommendation already uses these values, so no input changes and every "
                "suggested order stays the same. " + FOOTER, "template", None)
    from src.whatif.engine import totals         # local import keeps this module light
    if len(affected) == 1:
        row = comparison[comparison["item_nbr"] == affected[0]].iloc[0]
        template, values = single_item_template(row)
    else:
        template, values = summary_template(comparison, affected, totals(comparison, affected))

    text, source, note = template, "template", None
    if llm is not None:
        try:
            answer = llm.generate(REWORD_SYSTEM, template).strip().strip('"')
            problems = validate_reword(answer, template)
            if problems:
                note = "LLM wording rejected (" + "; ".join(problems) + "); template used."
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
    return filled + " " + FOOTER, source, note
