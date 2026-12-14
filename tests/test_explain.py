"""T21 tests for src/explain.py (issue #50, Stage 1).

Small hand-made tables only: no Drive files, no model.
Run from the repo root: python -m pytest tests/ -q
"""
import numpy as np
import pandas as pd
import pytest

from src.decision import OUTPUT_COLUMNS, recommend_orders, save_orders
from src.explain import (
    EXPLAINED_COLUMNS,
    REQUIRED_PLACEHOLDERS,
    TEMPLATES,
    add_explanations,
    build_template,
    choose_text,
    fill,
    save_explained,
    validate,
)

POLICY = {"perishable": "q50", "nonperishable": "q90"}   # DEMO policy from T19


def make_orders():
    """Three rows through the real T19 decision layer (demo_zero stock), sorted by key:
      2017-03-06 / 1 / 10  BREAD/BAKERY  perishable  q50 2.2   count -> order 3.0
      2017-03-06 / 2 / 11  PRODUCE       perishable  q50 1.25  kg    -> order 1.25
      2017-03-07 / 1 / 10  GROCERY I     non-perish  q90 3.2   count -> order 4.0
    """
    forecast = pd.DataFrame({
        "date": pd.to_datetime(["2017-03-07", "2017-03-06", "2017-03-06"]),
        "store_nbr": np.array([1, 2, 1], dtype="int8"),
        "item_nbr": np.array([10, 11, 10], dtype="int32"),
        "family": pd.Categorical(["GROCERY I", "PRODUCE", "BREAD/BAKERY"]),
        "perishable": np.array([0, 1, 1], dtype="int8"),
        "q10": [1.0, 0.5, 1.0],
        "q50": [2.0, 1.25, 2.2],
        "q90": [3.2, 2.0, 3.0],
    })
    return recommend_orders(forecast, POLICY, stock_mode="demo_zero")


# expected text for the 3 rows above, in key order (display: 1 decimal, whole numbers plain)
EXPECTED = [
    "Demonstration policy: BREAD/BAKERY is perishable, so the order follows the middle "
    "estimate, a median approximation, not a calibrated median. Forecast range: low 1, "
    "middle 2.2, high 3. Stock on hand: 0. Recommended order: 3.",
    "Demonstration policy: PRODUCE is perishable, so the order follows the middle "
    "estimate, a median approximation, not a calibrated median. Forecast range: low 0.5, "
    "middle 1.2, high 2. Stock on hand: 0. Recommended order: 1.2.",
    "Demonstration policy: GROCERY I is non-perishable, so the order follows the high "
    "estimate. Forecast range: low 1, middle 2, high 3.2. Stock on hand: 0. "
    "Recommended order: 4.",
]

# a correct rewording: same facts, every placeholder kept, DEMO wording kept, no digits
VALID_REWRITE = (
    "Under the demonstration policy, {family} is non-perishable and the order follows "
    "the high estimate. The forecast spans low {q10}, middle {q50} and high {q90}. "
    "Stock on hand is {stock_on_hand}; the recommended order is {order_qty}."
)


@pytest.fixture
def orders():
    return make_orders()


def row_for(orders, rule):
    return orders[orders["rule_used"] == rule].iloc[0]


# ---------------------------------------------------------------------------
# templates and fill
# ---------------------------------------------------------------------------

def test_fixed_rows_expected_text(orders):
    out = add_explanations(orders)
    assert out["explanation"].tolist() == EXPECTED


@pytest.mark.parametrize("rule", sorted(TEMPLATES))
def test_templates_pass_validation(orders, rule):
    row = row_for(orders, rule)
    assert validate(build_template(row), row) == []


def test_unknown_rule_raises(orders):
    row = orders.iloc[0].copy()
    row["rule_used"] = "perishable_q90"
    with pytest.raises(ValueError, match="no template"):
        build_template(row)
    assert validate(TEMPLATES["perishable_q50"], row) == ["unknown rule_used='perishable_q90'"]


# ---------------------------------------------------------------------------
# validate: each acceptance rule fails on its own
# ---------------------------------------------------------------------------

def test_invented_number_fails(orders):
    row = row_for(orders, "nonperishable_q90")
    text = build_template(row) + " About 5 more."
    assert "contains its own digits" in validate(text, row)


@pytest.mark.parametrize("word", ["unusually", "critically", "save", "waste", "accurate",
                                  "high demand"])
def test_banned_word_fails(orders, word):
    row = row_for(orders, "nonperishable_q90")
    text = build_template(row) + f" This is {word}."
    assert any(p.startswith("banned words") for p in validate(text, row))


@pytest.mark.parametrize("name", REQUIRED_PLACEHOLDERS)
def test_missing_placeholder_fails(orders, name):
    row = row_for(orders, "nonperishable_q90")
    text = build_template(row).replace("{" + name + "}", "it")
    assert any(p.startswith("missing placeholders") for p in validate(text, row))


def test_unknown_placeholder_fails(orders):
    row = row_for(orders, "nonperishable_q90")
    text = build_template(row) + " Price {price}."
    assert any(p.startswith("unknown placeholders") for p in validate(text, row))


def test_too_long_fails(orders):
    row = row_for(orders, "nonperishable_q90")
    text = build_template(row) + " note" * 30
    assert any(p.startswith("too long") for p in validate(text, row))


def test_wrong_rule_wording_fails(orders):
    row = row_for(orders, "perishable_q50")
    text = TEMPLATES["nonperishable_q90"]          # says non-perishable / high estimate
    assert any(p.startswith("wrong-rule phrases") for p in validate(text, row))


# ---------------------------------------------------------------------------
# choose_text: LLM rewrite used only when valid
# ---------------------------------------------------------------------------

def test_valid_rewrite_is_used(orders):
    row = row_for(orders, "nonperishable_q90")
    text, source = choose_text(row, VALID_REWRITE)
    assert source == "llm"
    assert text == fill(VALID_REWRITE, row)


def test_invalid_rewrite_falls_back_to_template(orders):
    row = row_for(orders, "nonperishable_q90")
    text, source = choose_text(row, VALID_REWRITE + " It will save money.")
    assert source == "template"
    assert text == fill(build_template(row), row)


def test_rewrites_only_change_their_row(orders):
    label = orders.index[orders["rule_used"] == "nonperishable_q90"][0]
    out = add_explanations(orders, rewrites={label: VALID_REWRITE})
    plain = add_explanations(orders)
    assert out.loc[label, "explanation"] != plain.loc[label, "explanation"]
    others = out.index != label
    assert (out.loc[others, "explanation"] == plain.loc[others, "explanation"]).all()


# ---------------------------------------------------------------------------
# the table: original columns unchanged, table without the column still works
# ---------------------------------------------------------------------------

def test_original_12_columns_unchanged(orders):
    before = orders.copy(deep=True)
    out = add_explanations(orders)
    assert list(out.columns) == EXPLAINED_COLUMNS
    pd.testing.assert_frame_equal(out[OUTPUT_COLUMNS], before)
    pd.testing.assert_frame_equal(orders, before)          # input not modified


def test_table_without_explanation_column_still_works(orders, tmp_path):
    assert "explanation" not in orders.columns
    path = tmp_path / "orders.parquet"
    save_orders(orders, path)                              # T19 output saves as before
    back = pd.read_parquet(path)
    assert list(back.columns) == OUTPUT_COLUMNS
    out = add_explanations(back)
    assert list(out.columns) == EXPLAINED_COLUMNS


def test_add_explanations_rejects_wrong_columns(orders):
    with pytest.raises(ValueError, match="columns must be exactly"):
        add_explanations(orders.drop(columns="order_qty"))
    with pytest.raises(ValueError, match="columns must be exactly"):
        add_explanations(add_explanations(orders))         # already explained


def test_save_explained_roundtrip_and_no_overwrite(orders, tmp_path):
    path = tmp_path / "explained.parquet"
    out = add_explanations(orders)
    save_explained(out, path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), out)
    with pytest.raises(FileExistsError):
        save_explained(out, path)
    with pytest.raises(ValueError, match="columns must be exactly"):
        save_explained(out.drop(columns="explanation"), tmp_path / "other.parquet")
        