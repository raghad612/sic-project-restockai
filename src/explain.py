"""T21 Stage 1: template explanations for the T19 orders table.

Python supplies every fact and number. A template (or, in Stage 2, an LLM rewording of it)
contains only placeholders such as {q50}; fill() inserts the numbers from the row.

DEMO: the order rule is a demonstration policy. q50 is the T10 LightGBM regression_l1
prediction used as a median approximation, not a calibrated median. stock_on_hand is DEMO
zero when stock_source is demo_zero.
Allowed facts only: q10, q50, q90, stock_on_hand, rule_used, order_qty, family, perishable.
"""
import re

import os

from src.decision import OUTPUT_COLUMNS

EXPLAINED_COLUMNS = OUTPUT_COLUMNS + ["explanation"]

# placeholders every explanation must contain (perishable and rule_used are expressed in words)
REQUIRED_PLACEHOLDERS = ["family", "q10", "q50", "q90", "stock_on_hand", "order_qty"]
NUMBER_PLACEHOLDERS = ["q10", "q50", "q90", "stock_on_hand", "order_qty"]

# one template per rule_used value produced by src/decision.py
TEMPLATES = {
    "nonperishable_q90": (
        "Demonstration policy: {family} is non-perishable, so the order follows the high "
        "estimate. Forecast range: low {q10}, middle {q50}, high {q90}. "
        "Stock on hand: {stock_on_hand}. Recommended order: {order_qty}."
    ),
    "perishable_q50": (
        "Demonstration policy: {family} is perishable, so the order follows the middle "
        "estimate, a median approximation, not a calibrated median. Forecast range: "
        "low {q10}, middle {q50}, high {q90}. Stock on hand: {stock_on_hand}. "
        "Recommended order: {order_qty}."
    ),
}


def build_template(row):
    """Return the template (with placeholders, no numbers) for this row's rule_used.
    Raises ValueError for an unknown rule instead of guessing."""
    rule = row["rule_used"]
    if rule not in TEMPLATES:
        raise ValueError(f"no template for rule_used={rule!r}; known: {sorted(TEMPLATES)}")
    return TEMPLATES[rule]


def format_number(x):
    """Display only: whole numbers without decimals (21), others with 1 decimal (11.9).
    The values in the table are never changed."""
    x = float(x)
    if x == int(x):
        return str(int(x))
    return f"{x:.1f}"


def fill(template, row):
    """Insert the row's family and numbers into the placeholders."""
    values = {"family": str(row["family"]).strip()}
    for name in NUMBER_PLACEHOLDERS:
        values[name] = format_number(row[name])
    return template.format(**values)


# ---------------------------------------------------------------------------
# validation (applied to text that still contains placeholders, before fill)
# ---------------------------------------------------------------------------

MAX_WORDS = 50
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")

# banned claim words from the issue, plus their obvious variants; no SHAP or driver text
BANNED_WORDS = [
    "unusually", "unusual", "critically", "critical",
    "save", "saves", "saved", "saving", "savings",
    "waste", "wasted", "wasting", "wasteful",
    "accurate", "accurately", "accuracy",
    "high demand", "shap", "driver", "drivers",
]

# DEMO wording and the rule, in words, that each rule_used must keep (lower case)
REQUIRED_PHRASES = {
    "nonperishable_q90": ["demonstration policy", "non-perishable", "high estimate"],
    "perishable_q50": ["demonstration policy", "perishable", "middle estimate",
                       "median approximation", "not a calibrated median"],
}
# phrases that would state the wrong rule for that row
FORBIDDEN_PHRASES = {
    "nonperishable_q90": ["middle estimate"],
    "perishable_q50": ["non-perishable", "high estimate"],
}


def validate(text, row):
    """Return a list of problems; an empty list means the text is accepted.
    text must still contain placeholders such as {q50} (no numbers filled in yet)."""
    problems = []
    rule = row["rule_used"]
    if rule not in REQUIRED_PHRASES:
        return [f"unknown rule_used={rule!r}"]

    # 1. placeholders: all required present, no unknown ones, no stray braces
    found = PLACEHOLDER_RE.findall(text)
    missing = [p for p in REQUIRED_PLACEHOLDERS if p not in found]
    if missing:
        problems.append(f"missing placeholders: {missing}")
    unknown = sorted(set(found) - set(REQUIRED_PLACEHOLDERS))
    if unknown:
        problems.append(f"unknown placeholders: {unknown}")
    without_placeholders = PLACEHOLDER_RE.sub(" ", text)
    if "{" in without_placeholders or "}" in without_placeholders:
        problems.append("stray brace")

    # 2. no digits of its own (all numbers must come from placeholders)
    if re.search(r"\d", without_placeholders):
        problems.append("contains its own digits")

    # 3. banned claim words (whole words, case-insensitive)
    lower = without_placeholders.lower()
    hits = [w for w in BANNED_WORDS if re.search(r"\b" + re.escape(w) + r"\b", lower)]
    if hits:
        problems.append(f"banned words: {hits}")

    # 5. DEMO wording kept and the rule stated correctly
    lost = [p for p in REQUIRED_PHRASES[rule] if p not in lower]
    if lost:
        problems.append(f"missing required phrases: {lost}")
    wrong = [p for p in FORBIDDEN_PHRASES[rule] if p in lower]
    if wrong:
        problems.append(f"wrong-rule phrases: {wrong}")

    # 4. word count after filling (family names can be several words); raw count if unfillable
    if not missing and not unknown and "stray brace" not in problems:
        n_words = len(fill(text, row).split())
    else:
        n_words = len(text.split())
    if n_words > MAX_WORDS:
        problems.append(f"too long: {n_words} words > {MAX_WORDS}")

    return problems



# ---------------------------------------------------------------------------
# building and saving the explained table
# ---------------------------------------------------------------------------

def choose_text(row, rewrite=None):
    """Return (filled explanation, source).
    source is "llm" only if the rewrite passes validate(); otherwise the template is used.
    The template itself is validated too, so a broken template can never be saved."""
    if rewrite is not None and validate(rewrite, row) == []:
        return fill(rewrite, row), "llm"
    template = build_template(row)
    problems = validate(template, row)
    if problems:
        raise ValueError(f"template failed validation: {problems}")
    return fill(template, row), "template"


def add_explanations(orders, rewrites=None):
    """Return a copy of the T19 orders table with one extra column, explanation.
    The 12 original columns are never modified.
    rewrites: optional {row index label: text with placeholders} from Stage 2."""
    if list(orders.columns) != OUTPUT_COLUMNS:
        raise ValueError(f"columns must be exactly {OUTPUT_COLUMNS}, got {list(orders.columns)}")
    if rewrites is None:
        rewrites = {}

    labels = list(orders.index)
    records = orders.to_dict("records")
    texts = []
    for i in range(len(records)):
        text, source = choose_text(records[i], rewrites.get(labels[i]))
        texts.append(text)

    out = orders.copy()
    out["explanation"] = texts
    return out


def save_explained(out, path, overwrite=False):
    """Save the explained table as parquet (same pattern as save_orders in src/decision.py).
    Raises ValueError if the columns are not exactly EXPLAINED_COLUMNS in the agreed order."""
    if list(out.columns) != EXPLAINED_COLUMNS:
        raise ValueError(f"columns must be exactly {EXPLAINED_COLUMNS}, got {list(out.columns)}")
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} already exists. Use overwrite=True to replace it.")
    out.to_parquet(path, index=False)
    