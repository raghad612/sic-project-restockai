"""Question -> validated scenario. Rules first; the LLM only when the rules cannot understand.

Order (decided after the Colab check on Dec 15: rules 16/16, Qwen2.5-1.5B alone 9/16):
1. The rule parser reads the question. If it finds a valid scenario (ok) or an unsupported
   request, that answer is final and the LLM is not called.
2. Otherwise (the rules would ask for clarification) and an LLM is configured, the LLM fills the
   RAW scenario dictionary (schema.py). Its answer is:
   a. parsed as JSON (invalid -> the rules' question stands),
   b. grounded in the question: every number, item number, ordering level and product group
      it returns must be named in the question,
   c. validated in Python against the saved orders (validate_raw).
   It is used only if it gives a valid scenario or a "which item?" list; otherwise the rules'
   clarification question stands (the LLM never turns a question into "unsupported").
"""
import json
import re

from src.whatif import rules
from src.whatif.rules import LEVEL_WORDS, words_to_digits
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
    """Numbers in the question, digits or words ('thirty' -> 30)."""
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", words_to_digits(text.lower()))}


GROUP_WORDS = {
    "perishable": r"\b(perishables?|fresh goods|fresh products|fresh food|fresh items|fresh)\b",
    "nonperishable": r"\b(non[\s-]?perishables?|other products|everything else|dry goods|shelf[\s-]stable)\b",
    "both": r"\b(all|every|everything|both|whole store|all products)\b",
}


def policy_grounding_problems(policy, question):
    """Each ordering level must be named in the question; a group may only change if the question
    names it (or names all products, or no group at all)."""
    problems = []
    if not isinstance(policy, dict):
        return problems
    text = " " + question.lower() + " "
    without_non = re.sub(GROUP_WORDS["nonperishable"], " ", text)
    names_per = re.search(GROUP_WORDS["perishable"], without_non) is not None
    names_non = re.search(GROUP_WORDS["nonperishable"], text) is not None
    names_all = re.search(GROUP_WORDS["both"], text) is not None
    for group in ("perishable", "nonperishable"):
        level = policy.get(group)
        if level is None:
            continue
        name = {"q10": "low", "q50": "expected", "q90": "high"}.get(str(level).lower(), str(level).lower())
        pattern = LEVEL_WORDS.get(name)
        if pattern is None or not re.search(pattern, text):
            problems.append(f"ordering level {level!r} for {group} is not named in the question")
        if names_all or not (names_per or names_non):
            continue
        if group == "perishable" and not names_per:
            problems.append("perishable products changed but the question names only other products")
        if group == "nonperishable" and not names_non:
            problems.append("non-perishable products changed but the question names only perishable products")
    return problems


def family_grounding_problems(stock, question, orders):
    """A product group returned by the LLM must be the one the question names (rules' matcher)."""
    family = stock.get("family")
    if family in (None, "") or orders is None:
        return []
    text = " " + words_to_digits(question.lower()) + " "
    named, _ = rules.find_family(text, orders["family"].astype(str).unique())
    if named is None or str(family).strip().upper() != named:
        return [f"product group {family!r} is not the one named in the question"]
    return []


def grounding_problems(raw, question, orders=None):
    """Values in the LLM answer that the question does not support."""
    problems = []
    if not isinstance(raw, dict):
        return problems
    problems += policy_grounding_problems(raw.get("policy_change"), question)
    stock = raw.get("stock_change")
    if not isinstance(stock, dict):
        return problems
    if stock.get("item_nbr") in (None, ""):
        problems += family_grounding_problems(stock, question, orders)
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

    # 1. rules first: a valid or an unsupported reading is final
    by_rules = interpret_with_rules(question, orders)
    if llm is None or by_rules.status in ("ok", "unsupported"):
        return by_rules

    # 2. the rules would ask a question: try the LLM
    try:
        text = llm.generate(SYSTEM_PROMPT, build_user_prompt(question, orders), json_mode=True)
        raw = extract_json(text)
    except LLMError as exc:
        by_rules.llm_error = str(exc)
        return by_rules
    except Exception as exc:            # any backend crash must not stop the simulator
        by_rules.llm_error = f"{type(exc).__name__}: {exc}"
        return by_rules

    problems = grounding_problems(raw, question, orders)
    if problems:
        by_rules.llm_error = "LLM answer rejected: " + "; ".join(problems)
        return by_rules
    by_llm = validate_raw(raw, orders, source="llm")
    if by_llm.status == "ok" or by_llm.choices:
        return by_llm
    return by_rules                     # the LLM found no usable scenario: keep the rules' question
