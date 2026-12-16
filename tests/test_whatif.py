"""Tests for the What-If simulator (src/whatif). Small artificial tables only: no Drive files,
no model, no network. The LLM is replaced by fake functions.
Run from the repo root: python -m pytest tests/test_whatif.py -q
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.decision import OUTPUT_COLUMNS, recommend_orders
from src.whatif import llm as llm_module
from src.whatif.engine import WhatIfError, run_scenario, saved_policy
from src.whatif.interpret import grounding_problems
from src.whatif.llm import CallableLLM, LLMError, extract_json
from src.whatif.narrate import validate_reword
from src.whatif.schema import Scenario, StockChange, validate_raw
from src.whatif.simulator import ask, make_sample_orders

POLICY = {"perishable": "q50", "nonperishable": "q90"}


@pytest.fixture(scope="module")
def all_orders():
    return make_sample_orders()


@pytest.fixture
def orders(all_orders):
    """One store and one date (17 products: EGGS has 1 item, every other family 2)."""
    first = all_orders["date"].min()
    return all_orders[(all_orders["date"] == first) & (all_orders["store_nbr"] == 11)].reset_index(drop=True)


def item_of(orders, family):
    return int(orders.loc[orders["family"].astype(str) == family, "item_nbr"].iloc[0])


def row(answer, item):
    c = answer.simulation.comparison
    return c[c["item_nbr"] == item].iloc[0]


def fake_llm(payload):
    """An LLM that always answers with this JSON (dict) or raw text (str)."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return CallableLLM(lambda system, user: text, name="fake")


def stock_raw(action, amount, target, item=None, family=None, stated=None):
    return {"intent": "whatif", "policy_change": None, "reason": "",
            "stock_change": {"action": action, "amount": amount, "target": target, "item_nbr": item,
                             "family": family, "stated_current": stated}}


# ---------------------------------------------------------------------------
# sample data
# ---------------------------------------------------------------------------

def test_sample_has_t19_schema(all_orders):
    assert list(all_orders.columns) == OUTPUT_COLUMNS
    assert (all_orders["stock_source"] == "demo_zero").all()


# ---------------------------------------------------------------------------
# the four example questions from the proposal (rules, no LLM)
# ---------------------------------------------------------------------------

def test_eggs_from_10_to_30(orders):
    eggs = item_of(orders, "EGGS")
    a = ask("What if I increase my current stock of eggs from 10 to 30 units?", orders)
    assert a.status == "ok"
    r = row(a, eggs)
    assert r["stock_before"] == 0 and r["stock_after"] == 30
    expected = max(0.0, np.ceil(r["q50"] - 30 - 1e-9))
    assert r["order_after"] == expected
    assert a.simulation.affected == [eggs]
    assert any("10" in n and "saved" in n for n in a.notes)        # stated 10 differs from saved 0


def test_zero_stock_everything(orders):
    a = ask("What if I start tomorrow with zero stock?", orders)
    assert a.status == "ok"
    assert set(a.interpretation.scenario.stock.items) == set(orders["item_nbr"].astype(int))
    assert not a.simulation.comparison["order_changed"].any()       # saved stock is already 0


def test_change_policy_without_detail_asks(orders):
    a = ask("What if I change the inventory policy?", orders)
    assert a.status == "clarify" and a.simulation is None


def test_units_available_without_product_asks(orders):
    a = ask("How would my recommended order change if I had 20 units available?", orders)
    assert a.status == "clarify"


# ---------------------------------------------------------------------------
# T19 is the only source of order quantities
# ---------------------------------------------------------------------------

def test_simulated_orders_equal_recommend_orders(orders):
    item = int(orders["item_nbr"].iloc[3])
    a = ask(f"What if item {item} already had 7 units in stock?", orders)
    assert a.status == "ok"
    forecasts = orders[[c for c in OUTPUT_COLUMNS[:8]]]
    stock = orders[["date", "store_nbr", "item_nbr"]].copy()
    stock["stock_on_hand"] = np.where(orders["item_nbr"] == item, 7.0, 0.0)
    direct = recommend_orders(forecasts, POLICY, stock=stock)
    got = a.simulation.comparison.set_index("item_nbr")["order_after"]
    want = direct.set_index("item_nbr")["order_qty"]
    pd.testing.assert_series_equal(got.sort_index(), want.sort_index(), check_names=False, check_index_type=False)


def test_forecasts_unchanged_and_input_not_modified(orders):
    before = orders.copy(deep=True)
    a = ask("Use the high demand estimate for perishable products", orders)
    assert a.status == "ok"
    pd.testing.assert_frame_equal(orders, before)
    c = a.simulation.comparison
    for q in ("q10", "q50", "q90"):
        np.testing.assert_array_equal(c[q].to_numpy(), orders.sort_values("item_nbr")[q].to_numpy(dtype=float))


def test_original_is_reproduced(orders):
    a = ask("Use the high demand estimate for perishable products", orders)
    c = a.simulation.comparison.set_index("item_nbr")["order_before"].sort_index()
    saved = orders.set_index("item_nbr")["order_qty"].sort_index()
    pd.testing.assert_series_equal(c, saved, check_names=False, check_index_type=False)


def test_only_intended_inputs_change(orders):
    eggs = item_of(orders, "EGGS")
    a = ask("What if I already had 12 eggs in stock?", orders)
    c = a.simulation.comparison
    others = c[c["item_nbr"] != eggs]
    assert (others["stock_before"] == others["stock_after"]).all()
    assert (others["rule_before"] == others["rule_after"]).all()
    assert (others["order_before"] == others["order_after"]).all()


def test_policy_change_only_touches_its_group(orders):
    a = ask("Use the high demand estimate for perishable products", orders)
    c = a.simulation.comparison
    assert (c.loc[c["perishable"], "rule_after"] == "perishable_q90").all()
    assert (c.loc[~c["perishable"], "rule_after"] == c.loc[~c["perishable"], "rule_before"]).all()
    assert (c["stock_before"] == c["stock_after"]).all()


def test_non_zero_saved_stock(orders):
    """Saved table with provided stock: original reproduced, 'add' starts from the saved stock."""
    eggs = item_of(orders, "EGGS")
    forecasts = orders[OUTPUT_COLUMNS[:8]]
    stock = orders[["date", "store_nbr", "item_nbr"]].copy()
    stock["stock_on_hand"] = 4.0
    saved = recommend_orders(forecasts, POLICY, stock=stock)
    a = ask("add 5 units of eggs", saved)
    assert a.status == "ok"
    r = row(a, eggs)
    assert r["stock_before"] == 4 and r["stock_after"] == 9


# ---------------------------------------------------------------------------
# validation and clarification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", ["What if milk is 20% cheaper?", "What if I run a promotion on bread?",
                                      "What if demand for bread doubles?", "Increase the forecast by 10"])
def test_unsupported(orders, question):
    assert ask(question, orders).status == "unsupported"


@pytest.mark.parametrize("question", ["", "hello", "What if I change the strategy?"])
def test_unclear(orders, question):
    assert ask(question, orders).status == "clarify"


def test_family_with_several_items_asks_which(orders):
    a = ask("What if I had 20 units of dairy?", orders)
    assert a.status == "clarify" and "Which item" in a.message


def test_family_zero_is_allowed(orders):
    a = ask("what if bread/bakery has zero stock", orders)
    assert a.status == "ok" and len(a.interpretation.scenario.stock.items) == 2


def test_unknown_item_asks(orders):
    assert ask("What if item 999999 had 5 units?", orders).status == "clarify"


def test_negative_result_asks(orders):
    assert ask("what if I lose 3 eggs", orders).status == "clarify"


@pytest.mark.parametrize("amount", [-1, float("nan"), float("inf"), "ten", True, 10 ** 9])
def test_invalid_amounts_rejected(orders, amount):
    raw = stock_raw("set", amount, "family", family="EGGS")
    assert validate_raw(raw, orders).status == "clarify"


@pytest.mark.parametrize("raw", [None, [], "text", {"intent": "maybe"},
                                 {"intent": "whatif", "stock_change": None, "policy_change": None},
                                 {"intent": "whatif", "policy_change": {"perishable": "q75"}},
                                 {"intent": "whatif", "stock_change": {"action": "double", "amount": 2}}])
def test_bad_parser_output_never_crashes(orders, raw):
    assert validate_raw(raw, orders).status == "clarify"


def test_policy_levels_accept_quantile_names(orders):
    raw = {"intent": "whatif", "stock_change": None, "policy_change": {"perishable": "q90", "nonperishable": "low"}}
    i = validate_raw(raw, orders)
    assert i.status == "ok" and i.scenario.policy == {"perishable": "q90", "nonperishable": "q10"}


# ---------------------------------------------------------------------------
# LLM handling: rules first, LLM only when the rules ask a question; fallback and grounding
# ---------------------------------------------------------------------------

UNCLEAR = "What if eggs were 8, not 9?"          # two numbers and no from/to: the rules ask


def counting_llm(payload):
    """Fake LLM that records how often it is called."""
    calls = []

    def fn(system, user):
        calls.append(user)
        return payload if isinstance(payload, str) else json.dumps(payload)
    return CallableLLM(fn, name="fake"), calls


def test_rules_first_mode_llm_not_called(orders, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "rules_first")
    llm, calls = counting_llm(stock_raw("set", 99, "family", family="EGGS"))
    a = ask("What if I already had 12 eggs in stock?", orders, llm)
    assert a.status == "ok" and a.interpretation.source == "rules"
    assert row(a, item_of(orders, "EGGS"))["stock_after"] == 12
    assert not any("Q:" in c for c in calls)       # understanding step never reached the LLM


def test_rules_first_mode_unsupported_is_final(orders, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "rules_first")
    llm, calls = counting_llm(stock_raw("set", 20, "family", family="DAIRY"))
    assert ask("What if milk is 20% cheaper?", orders, llm).status == "unsupported"
    assert calls == []


# ---- rules_first is the default (Raghad, PR #52 review 2); llm_first is optional ----

def test_default_mode_is_rules_first(orders, monkeypatch):
    monkeypatch.delenv("RESTOCK_WHATIF_MODE", raising=False)
    llm, calls = counting_llm(stock_raw("add", 12, "family", family="EGGS"))
    a = ask("What if I already had 12 eggs in stock?", orders, llm)
    # the rules read "set stock to 12" ("already"); the LLM is not asked to read the question
    assert a.status == "ok" and a.interpretation.source == "rules"
    assert a.interpretation.scenario.stock.action == "set"
    assert not any("Q:" in c for c in calls)


def test_llm_first_reads_every_question(orders, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "llm_first")
    llm, calls = counting_llm(stock_raw("set", 12, "family", family="EGGS"))
    a = ask("What if I already had 12 eggs in stock?", orders, llm)
    assert a.status == "ok" and a.interpretation.source == "llm"
    assert any("Q:" in c for c in calls)
    assert row(a, item_of(orders, "EGGS"))["stock_after"] == 12


def test_llm_first_disagreement_asks_the_user(orders, monkeypatch):
    # LLM: add 12; rules: set 12 -> two valid readings: ask, never pick one (Raghad, PR #52 review 2)
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "llm_first")
    a = ask("What if I already had 12 eggs in stock?", orders, fake_llm(stock_raw("add", 12, "family", family="EGGS")))
    assert a.status == "clarify" and a.simulation is None
    assert "two ways" in a.message and "Set stock" in a.message and "Add 12" in a.message


def test_llm_first_unsupported_topic_never_simulated(orders, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "llm_first")
    # even a grounded, valid LLM scenario is not run when the question is about prices
    a = ask("What if milk is 20% cheaper and I had 20 units of item 100100?", orders,
            fake_llm(stock_raw("set", 20, "item", item=100100)))
    assert a.status == "unsupported"


def test_llm_first_unsupported_for_valid_question_falls_back(orders, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "llm_first")
    # Colab Run 1: Qwen said "unsupported" for "What if I had 5 more eggs"
    payload = {"intent": "unsupported", "stock_change": None, "policy_change": None, "reason": "no stock"}
    a = ask("What if I had 5 more eggs", orders, fake_llm(payload))
    assert a.status == "ok" and a.interpretation.source == "rules"
    assert row(a, item_of(orders, "EGGS"))["stock_after"] == 5


@pytest.mark.parametrize("payload", [
    {"intent": "whatif", "stock_change": None,
     "policy_change": {"perishable": "expected", "nonperishable": "high"}, "reason": ""},
    {"intent": "whatif", "stock_change": {"action": "set", "amount": 20, "target": "all", "item_nbr": None,
                                          "family": None, "stated_current": None},
     "policy_change": None, "reason": ""},
    {"intent": "unsupported", "stock_change": None, "policy_change": None, "reason": "no"},
    "garbage",
])
@pytest.mark.parametrize("mode", ["rules_first", "llm_first"])
def test_bad_llm_changes_no_labelled_answer(payload, mode, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", mode)
    from src.whatif.check_llm import run_check
    result = run_check(llm=fake_llm(payload))
    assert result["match"].all(), result.loc[~result["match"], ["question", "got", "understood"]].to_string()


def test_llm_used_when_rules_ask(orders):
    assert ask(UNCLEAR, orders).status == "clarify"                 # rules alone
    a = ask(UNCLEAR, orders, fake_llm(stock_raw("set", 8, "family", family="EGGS")))
    assert a.status == "ok" and a.interpretation.source == "llm"
    assert row(a, item_of(orders, "EGGS"))["stock_after"] == 8


def test_llm_invented_number_rejected(orders):
    a = ask(UNCLEAR, orders, fake_llm(stock_raw("set", 40, "family", family="EGGS")))
    assert a.status == "clarify" and "does not appear" in a.interpretation.llm_error


def test_llm_garbage_keeps_rules_question(orders):
    a = ask(UNCLEAR, orders, fake_llm("Sure! The order would be 3."))
    assert a.status == "clarify" and a.interpretation.source == "rules" and a.interpretation.llm_error


def test_llm_exception_keeps_rules_question(orders):
    def broken(system, user):
        raise RuntimeError("GPU out of memory")
    a = ask(UNCLEAR, orders, CallableLLM(broken))
    assert a.status == "clarify" and "RuntimeError" in a.interpretation.llm_error


def test_llm_unsupported_does_not_replace_rules_question(orders):
    # Colab Dec 15: Qwen answered "unsupported" for "What if I had 20 units of dairy?"
    payload = {"intent": "unsupported", "stock_change": None, "policy_change": None, "reason": "?"}
    a = ask("What if I had 20 units of dairy?", orders, fake_llm(payload))
    assert a.status == "clarify" and a.interpretation.choices          # rules' "which item?" + picker


def test_llm_invented_policy_rejected(orders):
    # Colab Dec 15: Qwen ran expected/high for "What if I change the inventory policy?"
    payload = {"intent": "whatif", "stock_change": None,
               "policy_change": {"perishable": "expected", "nonperishable": "high"}, "reason": ""}
    a = ask("What if I change the inventory policy?", orders, fake_llm(payload))
    assert a.status == "clarify" and "names no product group" in a.interpretation.llm_error


def test_llm_extra_policy_group_rejected():
    # Colab Dec 15: Qwen changed both groups for "... for perishables"
    policy = {"perishable": "high", "nonperishable": "high"}
    assert grounding_problems({"policy_change": policy}, "use the high estimate for perishables")
    assert grounding_problems({"policy_change": policy}, "use the high estimate for all products") == []


def test_llm_wrong_family_rejected(orders):
    payload = stock_raw("set", 8, "family", family="DAIRY")
    a = ask(UNCLEAR, orders, fake_llm(payload))                       # question names eggs
    assert a.status == "clarify" and "not the one named" in a.interpretation.llm_error


def test_llm_cannot_supply_order_quantities(orders):
    payload = stock_raw("set", 8, "family", family="EGGS")
    payload["order_qty"] = 999
    payload["stock_change"]["order_qty"] = 999
    a = ask(UNCLEAR, orders, fake_llm(payload))
    assert a.status == "ok" and a.interpretation.source == "llm"
    assert 999 not in a.simulation.comparison["order_after"].tolist()


def test_number_words(orders):
    # Colab Dec 15: free-form question the old version could not answer
    a = ask("Suppose I already have thirty eggs on the shelf, what should I order?", orders)
    assert a.status == "ok" and row(a, item_of(orders, "EGGS"))["stock_after"] == 30
    assert grounding_problems(stock_raw("set", 30, "family", family="EGGS"), "thirty eggs") == []


def test_extract_json_handles_fences_and_text():
    assert extract_json('Here:\n```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_grounding_allows_zero_in_words():
    assert grounding_problems(stock_raw("set", 0, "all"), "what if I start with no stock") == []
    assert grounding_problems(stock_raw("set", 5, "all"), "what if I start with no stock")


def test_from_env_default_is_none(monkeypatch):
    monkeypatch.delenv(llm_module.BACKEND_ENV, raising=False)
    assert llm_module.from_env() is None
    monkeypatch.setenv(llm_module.BACKEND_ENV, "paid-api")
    with pytest.raises(LLMError):
        llm_module.from_env()


def test_ollama_unreachable_is_llm_error():
    with pytest.raises(LLMError):
        llm_module.OllamaLLM(host="http://127.0.0.1:9", timeout=2).generate("s", "u")


# ---------------------------------------------------------------------------
# explanation wording
# ---------------------------------------------------------------------------

def test_llm_rewording_with_placeholders_is_used(orders):
    calls = []

    def fn(system, user):
        calls.append(user)
        placeholders = sorted(set(__import__("re").findall(r"\{[a-z0-9_]+\}", user)))
        return "Short version: " + " ".join(placeholders) + "."
    a = ask("eggs to 30", orders, CallableLLM(fn))
    assert a.explanation_source == "llm"
    assert "{" not in a.explanation


def test_llm_rewording_with_numbers_is_rejected(orders):
    def fn(system, user):
        return "The order drops to 3 units."
    a = ask("eggs to 30", orders, CallableLLM(fn))
    assert a.explanation_source == "template"
    assert any("rejected" in n for n in a.notes)


def test_validate_reword_rules():
    template = "Order {order_after} for {item}."
    assert validate_reword("We suggest {order_after} for {item}.", template) == []
    assert validate_reword("We suggest {order_after}.", template)                 # missing placeholder
    assert validate_reword("We suggest {order_after} for {item}, 2 more.", template)   # own digits
    assert validate_reword("This saves money: {order_after} {item}.", template)   # banned word
    assert validate_reword("Order {order_after} for {item} and {price}.", template)   # unknown placeholder


def test_explanation_needs_only_key_placeholders(orders):
    # Colab Run 2: Qwen left out {selected_after}; that is now allowed
    def fn(system, user):
        if "Q:" in user:
            return json.dumps(stock_raw("set", 30, "family", family="EGGS"))
        return ("With {stock_after} {unit} already on the shelf, item {item} needs a smaller order: "
                "{order_after} instead of {order_before}.")
    a = ask("eggs to 30", orders, CallableLLM(fn))
    assert a.explanation_source == "llm" and "{" not in a.explanation


def test_explanation_wrong_direction_rejected(orders):
    def fn(system, user):
        if "Q:" in user:
            return json.dumps(stock_raw("set", 30, "family", family="EGGS"))
        return "For item {item} the order rises from {order_before} to {order_after}."
    a = ask("eggs to 30", orders, CallableLLM(fn))
    assert a.explanation_source == "template"
    assert any("goes up" in n for n in a.notes)
    assert a.rejected_explanation == "For item {item} the order rises from {order_before} to {order_after}."


# ---------------------------------------------------------------------------
# engine guards
# ---------------------------------------------------------------------------

def test_slice_with_two_stores_rejected(all_orders):
    with pytest.raises(WhatIfError):
        run_scenario(all_orders, Scenario(policy={"perishable": "q90"}))


def test_tampered_order_qty_detected(orders):
    tampered = orders.copy()
    tampered.loc[0, "order_qty"] += 5
    a = ask("Use the high demand estimate for perishable products", tampered)
    assert a.status == "error" and "reproduced" in a.message


def test_saved_policy_read_from_rule_used(orders):
    assert saved_policy(orders) == POLICY
    mixed = orders.copy()
    mixed.loc[mixed["perishable"] == 1, "rule_used"] = ["perishable_q50", "perishable_q90"] * 4 + ["perishable_q50"]
    with pytest.raises(WhatIfError):
        saved_policy(mixed)


def test_engine_rejects_negative_stock(orders):
    eggs = item_of(orders, "EGGS")
    change = StockChange("remove", 1.0, (eggs,), "item", "EGGS")
    with pytest.raises(WhatIfError):
        run_scenario(orders, Scenario(stock=change))


# ---------------------------------------------------------------------------
# "which item?" clarification answered by picking an item
# ---------------------------------------------------------------------------

def test_pick_item_after_clarification(orders):
    first = ask("What if I increase my stock of dairy from 2 to 20?", orders)
    assert first.status == "clarify" and len(first.interpretation.choices) == 2
    item = first.interpretation.choices[1]
    second = __import__("src.whatif.simulator", fromlist=["ask_for_item"]).ask_for_item(
        first.interpretation, item, orders)
    assert second.status == "ok" and second.simulation.affected == [item]
    assert row(second, item)["stock_after"] == 20
    assert any("2" in n and "saved" in n for n in second.notes)     # stated current value checked again


def test_pick_item_not_in_choices_is_refused(orders):
    from src.whatif.simulator import ask_for_item
    first = ask("What if I had 20 units of dairy?", orders)
    assert ask_for_item(first.interpretation, 123, orders).status == "clarify"


def test_unknown_product_lists_groups(orders):
    a = ask("What if I had 20 units of caviar?", orders)
    assert a.status == "clarify" and "EGGS" in a.message


def test_rules_pass_the_labelled_question_set():
    from src.whatif.check_llm import run_check
    result = run_check(llm=None)
    assert result["match"].all(), result.loc[~result["match"], ["question", "got", "understood"]].to_string()


def test_summary_explanation_any_two_counts(orders):
    # Colab Run 4: Qwen 3B left out {n_changed}; any two of the given numbers are enough now
    def fn(system, user):
        if "Q:" in user:
            return json.dumps({"intent": "whatif", "stock_change": None,
                               "policy_change": {"perishable": "high", "nonperishable": None}, "reason": ""})
        return "Ordering fresh products against the high estimate lifts the unit total from {count_before} to {count_after}."
    a = ask("Use the high demand estimate for perishable products", orders, CallableLLM(fn))
    assert a.explanation_source == "llm"


def test_summary_explanation_wrong_direction_rejected(orders):
    def fn(system, user):
        if "Q:" in user:
            return json.dumps({"intent": "whatif", "stock_change": None,
                               "policy_change": {"perishable": "high", "nonperishable": None}, "reason": ""})
        return "Each order drops: totals go from {count_before} to {count_after}."
    a = ask("Use the high demand estimate for perishable products", orders, CallableLLM(fn))
    assert a.explanation_source == "template"          # every changed order goes UP here


# ---------------------------------------------------------------------------
# product-group words (Raghad, PR #52): ambiguous words ask, never guess
# ---------------------------------------------------------------------------

def test_taxonomy_has_33_families_including_our_15():
    from src.whatif.rules import FAVORITA_FAMILIES
    ours = {"BEVERAGES", "BREAD/BAKERY", "CLEANING", "DAIRY", "DELI", "EGGS", "FROZEN FOODS", "GROCERY I",
            "HOME CARE", "LIQUOR,WINE,BEER", "MEATS", "PERSONAL CARE", "POULTRY", "PREPARED FOODS", "PRODUCE"}
    assert len(set(FAVORITA_FAMILIES)) == 33 and ours <= set(FAVORITA_FAMILIES)


@pytest.mark.parametrize("question, options", [
    ("What if I had 20 units of groceries?", ["GROCERY I", "GROCERY II"]),
    ("what if cleaner stock is 5", ["CLEANING", "HOME CARE"]),
    ("what if detergent stock is 5", ["CLEANING", "HOME CARE"]),
    ("What if I had 4 cheese", ["DAIRY", "DELI"]),
    ("what if I had 5 eggs and 5 milk", ["DAIRY", "EGGS"]),
])
def test_ambiguous_product_words_ask(orders, question, options):
    a = ask(question, orders)
    assert a.status == "clarify" and a.simulation is None
    assert all(o in a.message for o in options)


@pytest.mark.parametrize("question, family", [
    ("What if I had 30 units of grocery I?", "GROCERY I"),
    ("what if frozen foods has zero stock", "FROZEN FOODS"),
    ("what if bread/bakery has zero stock", "BREAD/BAKERY"),
    ("what if milk has zero stock", "DAIRY"),
])
def test_exact_or_single_meaning_words_are_used(orders, question, family):
    from src.whatif.rules import find_family
    named, _, candidates, _ = find_family(" " + question.lower() + " ")
    assert named == family and candidates == []


def test_family_not_in_store_is_named_not_swapped(orders):
    a = ask("what if I had 10 units of home care", orders)          # HOME CARE is not in this sample slice
    assert a.status == "clarify" and "no product group 'HOME CARE'" in a.message


def test_llm_cannot_resolve_an_ambiguous_word(orders):
    # the LLM picks GROCERY I for "groceries": rejected, the app asks instead
    a = ask("What if I had 20 units of groceries?", orders,
            fake_llm(stock_raw("set", 20, "family", family="GROCERY I")))
    assert a.status == "clarify" and "several product groups" in a.interpretation.llm_error


# ---------------------------------------------------------------------------
# hosted API (Groq / OpenAI-compatible): local stand-in server, no key, no internet
# ---------------------------------------------------------------------------

def start_stub_server(handler_fn):
    """A local HTTP server; handler_fn(body_dict) -> (status, response_dict). Returns (url, calls, stop)."""
    import http.server
    import threading
    calls = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append({"path": self.path, "auth": self.headers.get("Authorization"),
                          "agent": self.headers.get("User-Agent"), "body": body})
            status, reply = handler_fn(body)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}", calls, server.shutdown


def chat_reply(text):
    return {"choices": [{"message": {"content": text}}]}


def test_api_backend_reads_question_and_caches(orders, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "llm_first")
    from src.whatif.llm import OpenAICompatibleLLM
    reading = stock_raw("set", 12, "family", family="EGGS")

    def handler(body):
        user = body["messages"][1]["content"]
        return 200, chat_reply(json.dumps(reading) if "Q:" in user else
                               "Item {item}: order {order_before} becomes {order_after}.")
    url, calls, stop = start_stub_server(handler)
    try:
        llm = OpenAICompatibleLLM(url, "test-key", "test-model", name="stub")
        a = ask("What if I already had 12 eggs in stock?", orders, llm)
        assert a.status == "ok" and a.interpretation.source == "llm" and a.explanation_source == "llm"
        assert calls[0]["path"] == "/chat/completions" and calls[0]["auth"] == "Bearer test-key"
        # Colab Dec 15: Groq/Cloudflare refuses Python's default User-Agent (HTTP 403, error 1010)
        assert calls[0]["agent"] == "restockai-whatif/1.0"
        n = len(calls)
        ask("What if I already had 12 eggs in stock?", orders, llm)          # same question again
        assert len(calls) == n                                          # answered from the cache
        assert len(a.sent_to_llm) == 2                                  # reading + explanation
    finally:
        stop()


@pytest.mark.parametrize("status", [401, 429, 500])
def test_api_errors_fall_back_to_rules(orders, status, monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", "llm_first")
    from src.whatif import llm as llm_mod
    from src.whatif.llm import OpenAICompatibleLLM
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)        # 429 retries without waiting
    url, calls, stop = start_stub_server(lambda body: (status, {"error": "no"}))
    try:
        a = ask("What if I already had 12 eggs in stock?", orders, OpenAICompatibleLLM(url, "k", "m", name="stub"))
        assert a.status == "ok" and a.interpretation.source == "rules" and a.explanation_source == "template"
        assert f"HTTP {status}" in a.interpretation.llm_error
        assert '"error": "no"' in a.interpretation.llm_error          # provider's text is shown
    finally:
        stop()


def test_groq_without_key_is_an_llm_error(monkeypatch):
    monkeypatch.setenv("RESTOCK_WHATIF_LLM", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="no API key"):
        llm_module.from_env()


from src.whatif.interpret import EXAMPLES as _EXAMPLES, SYSTEM_PROMPT as _SYSTEM_PROMPT  # noqa: E402
from src.whatif.narrate import REWORD_SYSTEM as _REWORD_SYSTEM  # noqa: E402
SYSTEM_PROMPT_AND_EXAMPLES = _SYSTEM_PROMPT + json.dumps(_EXAMPLES) + _REWORD_SYSTEM


def test_only_question_and_names_are_sent(orders):
    """What leaves the machine: the question, product-group names and item numbers, prompt rules and
    the explanation template with placeholders. No forecasts, stock, orders or sales."""
    def fn(system, user):
        if "Q:" in user:
            return json.dumps(stock_raw("set", 30, "family", family="EGGS"))
        return "Item {item}: order {order_before} becomes {order_after}."
    a = ask("What if I already had 30 eggs?", orders, CallableLLM(fn))
    sent = " ".join(m["system"] + " " + m["user"] for m in a.sent_to_llm)
    import re
    without_placeholders = re.sub(r"\{[a-z0-9_]+\}", " ", sent)          # "{q50}" is a name, not a number
    numbers_sent = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", without_placeholders))
    # every number that was sent: item numbers of this slice, or numbers from the question and the
    # prompt's fixed examples. None of them is a forecast value (all sample forecasts have decimals).
    allowed = {str(i) for i in orders["item_nbr"]} | {"30"} | set(re.findall(r"\d+", SYSTEM_PROMPT_AND_EXAMPLES))
    assert numbers_sent <= allowed, sorted(numbers_sent - allowed)
    for column in ("q10", "q50", "q90"):
        for value in orders[column]:
            assert f"{value:.1f}" not in numbers_sent and f"{value:.2f}" not in numbers_sent
    assert "{order_after}" in sent and "{q50}" in sent              # placeholders, not values


def test_api_retries_after_429_then_succeeds(orders, monkeypatch):
    # Colab Dec 15: Groq's per-minute limit returned 429 during a fast run
    from src.whatif import llm as llm_mod
    from src.whatif.llm import OpenAICompatibleLLM
    waits = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: waits.append(s))
    state = {"n": 0}

    def handler(body):
        state["n"] += 1
        if state["n"] == 1:
            return 429, {"error": "rate limit"}
        return 200, chat_reply(json.dumps(stock_raw("set", 12, "family", family="EGGS")))
    url, calls, stop = start_stub_server(handler)
    try:
        llm = OpenAICompatibleLLM(url, "k", "m", name="stub")
        assert json.loads(llm.generate("s", "Q: x", json_mode=True))["intent"] == "whatif"
        assert len(calls) == 2 and waits == [llm_mod.RETRY_WAIT_DEFAULT]
    finally:
        stop()


def test_retry_wait_uses_retry_after_with_a_cap():
    from src.whatif.llm import RETRY_WAIT_DEFAULT, RETRY_WAIT_MAX, retry_wait
    assert retry_wait("2") == 2 and retry_wait("999") == RETRY_WAIT_MAX
    assert retry_wait(None) == RETRY_WAIT_DEFAULT and retry_wait("soon") == RETRY_WAIT_DEFAULT


def test_corrected_key_loads_a_new_connection(monkeypatch):
    # integration check with the T20 start page (Dec 16): a wrong key, then the right one,
    # must not keep the first connection in Streamlit's cache
    from src.whatif import page
    monkeypatch.setenv("RESTOCK_WHATIF_LLM", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_wrong")
    first = page.settings_fingerprint()
    llm_first, _ = page.load_llm("groq", "m", first)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_right")
    second = page.settings_fingerprint()
    llm_second, _ = page.load_llm("groq", "m", second)
    assert first != second and llm_second is not llm_first and llm_second.api_key == "gsk_right"
    assert "gsk_right" not in second                                   # only a hash, never the key


def test_counts_of_lower_orders_are_not_a_direction_claim():
    # Groq on the real table (Dec 16), all orders went UP; this text is correct and must pass
    from src.whatif.narrate import validate_reword
    template = "{n_changed} {n_total} {n_up} {n_down} {count_before} {count_after} {kg_before} {kg_after}"
    groq = ("The suggested order increased because {n_changed} of {n_total} products had a different "
            "recommendation, with {n_up} higher and {n_down} lower orders. This raised the total unit order "
            "from {count_before} to {count_after} and the weight order from {kg_before} to {kg_after} kg.")
    assert validate_reword(groq, template, [], "up", 2) == []
    # a real wrong-direction claim is still caught
    assert validate_reword("This gives a lower order: {count_before} to {count_after}.", template, [], "up", 2)
    assert validate_reword("Each order drops: {count_before} to {count_after}.", template, [], "up", 2)


# ---------------------------------------------------------------------------
# policy scope (Raghad, PR #52 review 2): "all"/"every" alone does not mean both groups
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question, policy", [
    ("Use the high estimate for all perishable products", {"perishable": "q90"}),
    ("Use the high estimate for every perishable item", {"perishable": "q90"}),
    ("Use the low estimate for all non-perishable products", {"nonperishable": "q10"}),
    ("Use the expected estimate for everything else", {"nonperishable": "q50"}),
    ("Use the high estimate for all products", {"perishable": "q90", "nonperishable": "q90"}),
    ("Use the high estimate for the whole store", {"perishable": "q90", "nonperishable": "q90"}),
    ("Use the high estimate for perishable and non-perishable products", {"perishable": "q90", "nonperishable": "q90"}),
])
def test_policy_scope(orders, question, policy):
    a = ask(question, orders)
    assert a.status == "ok" and a.interpretation.scenario.policy == policy


def test_policy_without_a_group_asks(orders):
    a = ask("Use the high estimate", orders)
    assert a.status == "clarify" and "For which products" in a.message


def test_llm_cannot_widen_policy_scope():
    from src.whatif.interpret import grounding_problems
    both = {"policy_change": {"perishable": "high", "nonperishable": "high"}}
    assert grounding_problems(both, "use the high estimate for all perishable products")
    assert grounding_problems(both, "use the high estimate")               # no group named
    assert grounding_problems(both, "use the high estimate for all products") == []


def test_external_service_is_disclosed_on_the_page(monkeypatch):
    import os
    from unittest import mock
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from src.whatif.llm import CallableLLM
    with mock.patch("src.whatif.llm.from_env", return_value=CallableLLM(lambda s, u: "{}", name="groq:test")):
        demo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "whatif", "demo_app.py")
        at = AppTest.from_file(demo, default_timeout=60).run()
    assert any("external service" in c.value for c in at.caption)


# ---------------------------------------------------------------------------
# set N or add N (Raghad, PR #52 review 2): "What if I had 12 eggs in stock?" must ask, in the
# default rules_first mode, with and without an LLM, and never run a scenario
# ---------------------------------------------------------------------------

def test_had_12_eggs_asks_set_or_add_without_llm(orders, monkeypatch):
    monkeypatch.delenv("RESTOCK_WHATIF_MODE", raising=False)          # default: rules_first
    a = ask("What if I had 12 eggs in stock?", orders)                 # no LLM
    assert a.status == "clarify" and a.simulation is None and a.interpretation.scenario is None
    assert "set to 12" in a.message and "add 12" in a.message


@pytest.mark.parametrize("mode", ["rules_first", "llm_first"])
@pytest.mark.parametrize("reading", ["set", "add"])
def test_had_12_eggs_llm_cannot_pick_set_or_add(orders, monkeypatch, mode, reading):
    monkeypatch.setenv("RESTOCK_WHATIF_MODE", mode)
    llm, calls = counting_llm(stock_raw(reading, 12, "family", family="EGGS"))
    a = ask("What if I had 12 eggs in stock?", orders, llm)
    assert a.status == "clarify" and a.simulation is None
    assert "set to 12" in a.message and "add 12" in a.message
    assert not any("Q:" in c for c in calls)                          # the LLM is not asked to choose


@pytest.mark.parametrize("question, action, amount", [
    ("Set the stock of eggs to 12", "set", 12),
    ("What if I increase my current stock of eggs from 10 to 12 units?", "set", 12),
    ("What if I already had 12 eggs in stock?", "set", 12),
    ("What if I only have 12 eggs left?", "set", 12),
    ("Add 12 eggs", "add", 12),
    ("What if I had 12 more eggs?", "add", 12),
    ("What if eggs had zero stock?", "set", 0),
])
def test_clear_stock_wording_is_not_asked(orders, question, action, amount):
    a = ask(question, orders)
    assert a.status == "ok", a.message
    assert a.interpretation.scenario.stock.action == action
    assert a.interpretation.scenario.stock.amount == amount


def test_set_or_add_is_asked_after_the_item_is_picked(orders):
    from src.whatif.simulator import ask_for_item
    group = orders.groupby("family", observed=True)["item_nbr"].nunique()
    family = group[group > 1].index[0]
    word = {"GROCERY I": "grocery i", "BREAD/BAKERY": "bread/bakery"}.get(family, family.lower())
    first = ask(f"What if I had 12 units of {word}?", orders)
    assert first.status == "clarify" and first.interpretation.choices      # which item?
    second = ask_for_item(first.interpretation, first.interpretation.choices[0], orders)
    assert second.status == "clarify" and "add 12" in second.message and second.simulation is None
