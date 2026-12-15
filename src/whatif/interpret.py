"""Question -> validated scenario. Uses the LLM when one is configured, else the rule parser.

The LLM only fills in the RAW scenario dictionary (schema.py). Its answer is then:
1. parsed as JSON (invalid JSON -> rule parser),
2. grounded: every number and item number it returns must appear in the question,
3. validated in Python against the saved orders (validate_raw).
"""
import json
import re

from src.whatif import rules
from src.whatif.llm import LLMError, extract_json
from src.whatif.schema import Interpretation, slice_summary, validate_raw

SYSTEM_PROMPT = """You convert a supermarket manager's What-If question into JSON. You never calculate orders.

Return ONLY one JSON object with exactly these keys:
{"intent": "whatif" | "unsupported" | "unclear",
 "stock_change": null or {"action": "set" | "add" | "remove", "amount": number,
                          "target": "item" | "family" | "all", "item_nbr": integer or null,
                          "family": string or null, "stated_current": number or null},
 "policy_change": null or {"perishable": "low" | "expected" | "high" | null,
                           "nonperishable": "low" | "expected" | "high" | null},
 "reason": string}

Rules:
- Supported: changing stock on hand, and changing the ordering basis (low / expected / high demand estimate)
  for perishable and/or non-perishable products.
- Prices, discounts, promotions, demand or forecast changes, weather, holidays: intent "unsupported".
- If the product, the value or the basis is not clear: intent "unclear" and say what is missing in "reason".
- "from 10 to 30" means action "set", amount 30, stated_current 10.
- "zero stock" / "no stock" for everything means target "all", action "set", amount 0.
- Use family names exactly as listed. Use an item_nbr only if the question contains that number.
- Never invent numbers. Every number you return must appear in the question (0 only for zero/no stock).
- If only the policy changes, stock_change is null. If only stock changes, policy_change is null."""

EXAMPLES = [
    ("What if I increase my current stock of eggs from 10 to 30 units?",
     {"intent": "whatif", "stock_change": {"action": "set", "amount": 30, "target": "family", "item_nbr": None,
                                           "family": "EGGS", "stated_current": 10},
      "policy_change": None, "reason": ""}),
    ("What if I start tomorrow with zero stock?",
     {"intent": "whatif", "stock_change": {"action": "set", "amount": 0, "target": "all", "item_nbr": None,
                                           "family": None, "stated_current": None},
      "policy_change": None, "reason": ""}),
    ("Use the high estimate for perishable products",
     {"intent": "whatif", "stock_change": None,
      "policy_change": {"perishable": "high", "nonperishable": None}, "reason": ""}),
    ("What if I change the inventory policy?",
     {"intent": "unclear", "stock_change": None, "policy_change": None,
      "reason": "Which ordering basis (low, expected or high) and for which products?"}),
    ("What if milk is 20% cheaper?",
     {"intent": "unsupported", "stock_change": None, "policy_change": None,
      "reason": "Price changes are not supported."}),
]


def build_user_prompt(question, orders):
    groups = slice_summary(orders)
    lines = [f"- {fam}: items {', '.join(str(i) for i in items[:15])}{' ...' if len(items) > 15 else ''}"
             for fam, items in groups.items()]
    shots = "\n".join(f"Q: {q}\nA: {json.dumps(a)}" for q, a in EXAMPLES)
    return ("Product groups (family) and item numbers available:\n" + "\n".join(lines) +
            f"\n\nExamples:\n{shots}\n\nQ: {question}\nA:")


def numbers_in(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def grounding_problems(raw, question):
    """Numbers or item numbers in the LLM answer that do not appear in the question."""
    problems = []
    stock = raw.get("stock_change") if isinstance(raw, dict) else None
    if not isinstance(stock, dict):
        return problems
    in_question = numbers_in(question)
    for key in ("amount", "stated_current", "item_nbr"):
        value = stock.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            x = float(value)
        except (TypeError, ValueError):
            problems.append(f"{key} is not a number: {value!r}")
            continue
        if key == "amount" and x == 0:
            continue                    # zero can be said in words ("no stock", "empty")
        if x not in in_question:
            problems.append(f"{key}={value} does not appear in the question")
    return problems


def interpret_with_rules(question, orders, llm_error=None):
    raw, notes = rules.parse(question, orders)
    result = validate_raw(raw, orders, source="rules")
    result.warnings = notes + result.warnings
    result.llm_error = llm_error
    return result


def interpret(question, orders, llm=None):
    """Return an Interpretation (status ok / clarify / unsupported). Never raises for user input."""
    question = str(question or "").strip()
    if not question:
        return Interpretation("clarify", message="Please type a What-If question.", source="rules")
    if len(question) > 500:
        return Interpretation("clarify", message="Please keep the question under 500 characters.",
                              source="rules")
    if llm is None:
        return interpret_with_rules(question, orders)

    try:
        text = llm.generate(SYSTEM_PROMPT, build_user_prompt(question, orders), json_mode=True)
        raw = extract_json(text)
    except LLMError as exc:
        return interpret_with_rules(question, orders, llm_error=str(exc))
    except Exception as exc:            # any backend crash must not stop the simulator
        return interpret_with_rules(question, orders, llm_error=f"{type(exc).__name__}: {exc}")

    problems = grounding_problems(raw, question)
    if problems:
        return interpret_with_rules(question, orders,
                                    llm_error="LLM answer rejected: " + "; ".join(problems))
    return validate_raw(raw, orders, source="llm")
