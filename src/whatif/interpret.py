"""Question -> validated scenario. The rules read first; the LLM helps only when they cannot.

Mode (environment variable RESTOCK_WHATIF_MODE):
- "rules_first" (default, Raghad's review on PR #52, Dec 16): the rule parser reads every question.
  A valid or an unsupported reading is final. Only when the rules would ask a clarification
  question is the LLM consulted; its reading is used if it passes
  (a) JSON parsing, (b) grounding: every number, item number, ordering level and product group it
  returns must be named in the question, and (c) validation against the saved orders.
- "llm_first" (optional): the LLM reads every question, with the same checks; the rules answer
  when its reading is not usable. A price, promotion or forecast question is never simulated.
In both modes, if the rules and the LLM read two valid but different scenarios, the app asks the
user which one is meant; it never picks one silently.
With no LLM configured (the default), the rules answer every question.

History: Colab Dec 15: Qwen2.5-1.5B LLM-first with numbers-only grounding 9/16 (invented a
policy); rules-first 22/22; Groq gpt-oss-20b LLM-first 22/22 with the LLM reading 12/22.
"""
import json
import os
import re

from src.whatif import rules
from src.whatif.rules import (LEVEL_WORDS, NONPERISHABLE_WORDS, PERISHABLE_WORDS, WHOLE_STORE_WORDS,
                              words_to_digits)
from src.whatif.llm import LLMError, extract_json
from src.whatif.schema import Interpretation, describe, slice_summary, validate_raw

MODE_ENV = "RESTOCK_WHATIF_MODE"
MODES = ("llm_first", "rules_first")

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
- If only the policy changes, stock_change is null. If only stock changes, policy_change is null.
- A policy change applies only to the group the question names; the other group stays null.
  Use both groups only if the question says all products / everything / the whole store / both groups.
  "all perishable products" means perishable only. If no group is named, intent "unclear".
- "I had 12" without "set to", "already", "only" or "more" can mean set 12 or add 12: intent "unclear".
- Use "unsupported" only for prices, promotions, forecast or demand changes and other topics listed above.
  A question about stock or the ordering basis that misses a detail is "unclear", not "unsupported"."""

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
    ("What if demand for bread doubles?",
     {"intent": "unsupported", "stock_change": None, "policy_change": None,
      "reason": "Changing the demand forecast is not supported."}),
    ("What if I had 5 more eggs",
     {"intent": "whatif", "stock_change": {"action": "add", "amount": 5, "target": "family", "item_nbr": None,
                                           "family": "EGGS", "stated_current": None},
      "policy_change": None, "reason": ""}),
    ("What if item 103665 already had 20 units available?",
     {"intent": "whatif", "stock_change": {"action": "set", "amount": 20, "target": "item", "item_nbr": 103665,
                                           "family": None, "stated_current": None},
      "policy_change": None, "reason": ""}),
    ("switch from expected to high for perishables",
     {"intent": "whatif", "stock_change": None,
      "policy_change": {"perishable": "high", "nonperishable": None}, "reason": ""}),
    ("hello",
     {"intent": "unclear", "stock_change": None, "policy_change": None,
      "reason": "Please ask about a stock or ordering-basis change."}),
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


def policy_grounding_problems(policy, question):
    """Each ordering level must be named in the question; a group may only change if the question
    names it (or names all products, or no group at all)."""
    problems = []
    if not isinstance(policy, dict):
        return problems
    text = " " + question.lower() + " "
    names_per = re.search(PERISHABLE_WORDS, re.sub(NONPERISHABLE_WORDS, " ", text)) is not None
    names_non = re.search(NONPERISHABLE_WORDS, text) is not None
    names_all = re.search(WHOLE_STORE_WORDS, text) is not None
    if not (names_per or names_non or names_all) and any(policy.get(g) for g in ("perishable", "nonperishable")):
        problems.append("the question names no product group for the ordering basis")
        return problems
    for group in ("perishable", "nonperishable"):
        level = policy.get(group)
        if level is None:
            continue
        name = {"q10": "low", "q50": "expected", "q90": "high"}.get(str(level).lower(), str(level).lower())
        pattern = LEVEL_WORDS.get(name)
        if pattern is None or not re.search(pattern, text):
            problems.append(f"ordering level {level!r} for {group} is not named in the question")
        if (names_per and names_non) or (names_all and not names_per and not names_non):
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
    named, _, candidates, _ = rules.find_family(text)
    if named is None and candidates:
        return [f"the question could mean several product groups ({', '.join(candidates)}); "
                "the LLM may not pick one"]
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


def current_mode():
    mode = os.environ.get(MODE_ENV, "rules_first").strip().lower()
    return mode if mode in MODES else "rules_first"


def read_with_llm(question, orders, llm):
    """(Interpretation, None) for a grounded and validated LLM reading, or (None, reason)."""
    try:
        text = llm.generate(SYSTEM_PROMPT, build_user_prompt(question, orders), json_mode=True)
        raw = extract_json(text)
    except LLMError as exc:
        return None, str(exc)
    except Exception as exc:            # any backend crash must not stop the simulator
        return None, f"{type(exc).__name__}: {exc}"
    problems = grounding_problems(raw, question, orders)
    if problems:
        return None, "LLM answer rejected: " + "; ".join(problems)
    return validate_raw(raw, orders, source="llm"), None


def interpret(question, orders, llm=None, mode=None):
    """Return an Interpretation (status ok / clarify / unsupported). Never raises for user input."""
    question = str(question or "").strip()
    if not question:
        return Interpretation("clarify", message="Please type a What-If question.", source="rules")
    if len(question) > 500:
        return Interpretation("clarify", message="Please keep the question under 500 characters.",
                              source="rules")

    by_rules = interpret_with_rules(question, orders)
    if llm is None:
        return by_rules
    stock_raw = (by_rules.raw or {}).get("stock_change") if isinstance(by_rules.raw, dict) else None
    if isinstance(stock_raw, dict) and stock_raw.get(rules.ASK_SET_OR_ADD):
        # set N or add N: the user decides, in every mode; the LLM is not asked to pick one
        # (Raghad, PR #52 review 2)
        return by_rules
    mode = mode if mode in MODES else current_mode()

    if mode == "rules_first" and by_rules.status in ("ok", "unsupported"):
        return by_rules

    by_llm, error = read_with_llm(question, orders, llm)
    if by_llm is None:
        by_rules.llm_error = error
        return by_rules

    usable = by_llm.status == "ok" or bool(by_llm.choices)
    if not usable:
        # the LLM said unclear / unsupported: the rules' answer stands (Run 1: "unsupported"
        # for valid questions). Both unsupported -> the rules' wording.
        by_rules.llm_error = f"LLM reading not usable (it answered '{by_llm.status}')"
        return by_rules
    if by_rules.status == "unsupported":
        # safety: a price / promotion / forecast question is never simulated
        by_rules.llm_error = "LLM reading not used: the question asks for something that cannot be simulated"
        return by_rules
    if by_llm.status == "ok" and by_rules.status == "ok" and by_rules.scenario != by_llm.scenario:
        # two valid readings that differ: ask, never pick one silently (Raghad, PR #52 review 2)
        return Interpretation(
            "clarify", None,
            "I can read this question in two ways: (1) " + describe(by_rules.scenario, orders).rstrip(".")
            + "; (2) " + describe(by_llm.scenario, orders).rstrip(".")
            + ". Please rephrase it, for example with 'set stock to' or 'add'.",
            "llm", list(by_rules.warnings), raw=by_llm.raw)
    return by_llm
