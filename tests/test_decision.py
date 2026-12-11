"""T19 tests for src/decision.py (issue #44, Stage A.2).

Small hand-made tables only: no Drive files, no model.
Run from the repo root: python -m pytest tests/ -q
"""
import numpy as np
import pandas as pd
import pytest

from src.decision import (
    FORECAST_COLUMNS,
    KEYS,
    OUTPUT_COLUMNS,
    QUANTILES,
    recommend_orders,
    resolve_stock,
    save_orders,
    validate_forecasts,
)

POLICY = {"perishable": "q50", "nonperishable": "q90"}   # DEMO policy from the issue


def make_forecast():
    """Four rows, deliberately NOT sorted by key, with the real T11 dtypes.
    Expected DEMO orders with zero stock (after sorting by key):
      2017-03-06 / 1 / 10  BREAD/BAKERY  perishable  q50 2.2  count -> 3.0
      2017-03-06 / 1 / 12  FROZEN FOODS  perishable  q50 2.4  mixed -> 2.4
      2017-03-06 / 2 / 11  PRODUCE       perishable  q50 1.25 kg    -> 1.25
      2017-03-07 / 1 / 10  GROCERY I     non-perish  q90 3.2  count -> 4.0
    """
    return pd.DataFrame({
        "date": pd.to_datetime(["2017-03-07", "2017-03-06", "2017-03-06", "2017-03-06"]),
        "store_nbr": np.array([1, 2, 1, 1], dtype="int8"),
        "item_nbr": np.array([10, 11, 12, 10], dtype="int32"),
        "family": pd.Categorical(["GROCERY I", "PRODUCE", "FROZEN FOODS", "BREAD/BAKERY"]),
        "perishable": np.array([0, 1, 1, 1], dtype="int8"),
        "q10": [1.0, 0.5, 1.0, 1.0],
        "q50": [2.0, 1.25, 2.4, 2.2],
        "q90": [3.2, 2.0, 4.0, 3.0],
    })


def make_stock(forecast, values):
    """Stock table with one row per forecast key, in the forecast's row order."""
    stock = forecast[KEYS].copy()
    stock["stock_on_hand"] = np.asarray(values, dtype="float64")
    return stock


def sorted_by_key(df):
    return df.sort_values(KEYS, kind="mergesort").reset_index(drop=True)


@pytest.fixture
def forecast():
    return make_forecast()


# ---------------------------------------------------------------------------
# validate_forecasts
# ---------------------------------------------------------------------------

def test_valid_forecast_passes(forecast):
    assert validate_forecasts(forecast, POLICY) is None


def test_boolean_perishable_is_accepted(forecast):
    as_bool = forecast.assign(perishable=forecast["perishable"].astype(bool))
    validate_forecasts(as_bool, POLICY)
    pd.testing.assert_series_equal(
        recommend_orders(as_bool, POLICY, stock_mode="demo_zero")["order_qty"],
        recommend_orders(forecast, POLICY, stock_mode="demo_zero")["order_qty"],
    )


@pytest.mark.parametrize("column", FORECAST_COLUMNS)
def test_missing_required_column_raises(forecast, column):
    with pytest.raises(ValueError, match="missing required forecast columns"):
        validate_forecasts(forecast.drop(columns=column), POLICY)


def test_empty_forecast_raises(forecast):
    # Raghad, Dec 11: empty forecast input raises a clear error
    with pytest.raises(ValueError, match="empty"):
        recommend_orders(forecast.iloc[0:0], POLICY, stock_mode="demo_zero")


def test_duplicate_forecast_key_raises(forecast):
    duplicated = pd.concat([forecast, forecast.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate forecast keys"):
        validate_forecasts(duplicated, POLICY)


@pytest.mark.parametrize("column, value, message", [
    ("q10", 2.5, r"q10 > q50"),      # row 0: q50 = 2.0
    ("q50", 3.5, r"q50 > q90"),      # row 0: q90 = 3.2
])
def test_crossing_quantiles_raise(forecast, column, value, message):
    forecast.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_forecasts(forecast, POLICY)


@pytest.mark.parametrize("column", QUANTILES)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_quantile_raises(forecast, column, value):
    forecast.loc[0, column] = value
    with pytest.raises(ValueError, match="null, NaN or infinite"):
        validate_forecasts(forecast, POLICY)


def test_null_quantile_in_nullable_column_raises(forecast):
    nullable = forecast.assign(q10=pd.array([pd.NA, 0.5, 1.0, 1.0], dtype="Float64"))
    with pytest.raises(ValueError, match="null, NaN or infinite"):
        validate_forecasts(nullable, POLICY)


@pytest.mark.parametrize("column", QUANTILES)
def test_negative_quantile_raises(forecast, column):
    # only this column negative: the per-column negative check runs before the order check
    forecast.loc[0, column] = -1.0
    with pytest.raises(ValueError, match=f"{column} has negative values"):
        validate_forecasts(forecast, POLICY)


@pytest.mark.parametrize("values, message", [
    (np.array([0, 2, 1, 1], dtype="int8"), "other than 0/1"),
    (pd.array([0, pd.NA, 1, 1], dtype="Int8"), "null"),
    (np.array([0.0, 1.0, 1.0, 1.0]), "boolean or integer"),
    (np.array(["no", "yes", "yes", "yes"], dtype=object), "boolean or integer"),
])
def test_invalid_perishable_raises(forecast, values, message):
    with pytest.raises(ValueError, match=message):
        validate_forecasts(forecast.assign(perishable=values), POLICY)


@pytest.mark.parametrize("bad_family", [None, "", "   "])
def test_null_or_empty_family_raises(forecast, bad_family):
    # Raghad, Dec 11: no complete family list exists, so null and empty names are rejected
    families = ["GROCERY I", "PRODUCE", "FROZEN FOODS", bad_family]
    bad = forecast.assign(family=pd.Categorical(families))
    with pytest.raises(ValueError, match="null or empty family"):
        validate_forecasts(bad, POLICY)


@pytest.mark.parametrize("policy, message", [
    ({"perishable": "q50"}, "policy must be a dict"),
    ({"perishable": "q50", "nonperishable": "q90", "extra": "q10"}, "policy must be a dict"),
    ("q50", "policy must be a dict"),
    ({"perishable": "q50", "nonperishable": "q95"}, "policy refers to columns"),
    ({"perishable": "family", "nonperishable": "q90"}, "policy refers to columns"),
])
def test_invalid_policy_raises(forecast, policy, message):
    with pytest.raises(ValueError, match=message):
        validate_forecasts(forecast, policy)


# ---------------------------------------------------------------------------
# resolve_stock
# ---------------------------------------------------------------------------

def test_no_stock_and_no_stock_mode_raises(forecast):
    with pytest.raises(ValueError, match="no stock table given"):
        recommend_orders(forecast, POLICY)


def test_unknown_stock_mode_without_table_raises(forecast):
    with pytest.raises(ValueError):
        recommend_orders(forecast, POLICY, stock_mode="zero")


def test_demo_zero_assigns_zero_stock(forecast):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    assert (out["stock_on_hand"] == 0.0).all()
    assert out["stock_on_hand"].dtype == "float64"
    assert (out["stock_source"] == "demo_zero").all()


def test_provided_stock_is_matched_by_key(forecast):
    stock = make_stock(forecast, [0.5, 1.0, 1.5, 2.0])
    shuffled = stock.iloc[[2, 0, 3, 1]].reset_index(drop=True)   # different row order
    out = resolve_stock(forecast, shuffled, None)
    pd.testing.assert_series_equal(out["stock_on_hand"], stock["stock_on_hand"],
                                   check_exact=True)
    assert (out["stock_source"] == "provided").all()
    # same rows, same order, forecast columns untouched
    pd.testing.assert_frame_equal(out[FORECAST_COLUMNS], forecast, check_exact=True)


def test_stock_larger_than_forecast_gives_zero_order(forecast):
    stock = make_stock(forecast, [100.0] * 4)
    out = recommend_orders(forecast, POLICY, stock=stock)
    assert (out["order_qty"] == 0.0).all()


def test_partial_stock_is_subtracted_before_rounding(forecast):
    # GROCERY I (count, q90 3.2) with stock 1.5 -> 1.7 -> 2; PRODUCE (kg, q50 1.25) stock 0.5 -> 0.75
    stock = make_stock(forecast, [1.5, 0.5, 0.0, 0.0])
    out = recommend_orders(forecast, POLICY, stock=stock)
    by_family = dict(zip(out["family"].astype(str), out["order_qty"]))
    assert by_family["GROCERY I"] == 2.0
    assert by_family["PRODUCE"] == 0.75


def test_missing_stock_key_raises(forecast):
    stock = make_stock(forecast, [1.0] * 4).iloc[1:]
    with pytest.raises(ValueError, match="no stock row"):
        recommend_orders(forecast, POLICY, stock=stock)


def test_duplicate_stock_key_raises(forecast):
    stock = make_stock(forecast, [1.0] * 4)
    stock = pd.concat([stock, stock.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate stock keys"):
        recommend_orders(forecast, POLICY, stock=stock)


def test_extra_stock_rows_are_ignored_but_duplicates_still_raise(forecast):
    # Raghad, Dec 11
    stock = make_stock(forecast, [1.0] * 4)
    extra = pd.DataFrame({"date": pd.to_datetime(["2017-03-08"]), "store_nbr": [9],
                          "item_nbr": [99], "stock_on_hand": [5.0]})
    with_extra = pd.concat([stock, extra], ignore_index=True)
    pd.testing.assert_frame_equal(
        recommend_orders(forecast, POLICY, stock=with_extra),
        recommend_orders(forecast, POLICY, stock=stock),
        check_exact=True,
    )
    duplicated = pd.concat([with_extra, with_extra.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate stock keys"):
        recommend_orders(forecast, POLICY, stock=duplicated)


@pytest.mark.parametrize("bad_value, message", [
    (-1.0, "negative"),
    (np.nan, "null, NaN or infinite"),
    (np.inf, "null, NaN or infinite"),
    (None, "null, NaN or infinite"),
])
def test_invalid_stock_value_raises(forecast, bad_value, message):
    stock = make_stock(forecast, [1.0] * 4)
    stock.loc[0, "stock_on_hand"] = bad_value
    with pytest.raises(ValueError, match=message):
        recommend_orders(forecast, POLICY, stock=stock)


def test_stock_table_without_stock_column_raises(forecast):
    with pytest.raises(ValueError, match="missing columns"):
        recommend_orders(forecast, POLICY, stock=forecast[KEYS].copy())


def test_scalar_stock_is_not_broadcast(forecast):
    with pytest.raises(ValueError, match="DataFrame"):
        recommend_orders(forecast, POLICY, stock=5.0)


def test_stock_table_with_demo_zero_raises(forecast):
    stock = make_stock(forecast, [1.0] * 4)
    with pytest.raises(ValueError):
        recommend_orders(forecast, POLICY, stock=stock, stock_mode="demo_zero")


# ---------------------------------------------------------------------------
# recommend_orders: policy and DEMO rounding
# ---------------------------------------------------------------------------

def test_demo_policy_and_rounding_on_example(forecast):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    assert out["rule_used"].tolist() == [
        "perishable_q50", "perishable_q50", "perishable_q50", "nonperishable_q90"]
    #                BREAD/BAKERY count, FROZEN FOODS mixed, PRODUCE kg, GROCERY I count
    assert out["order_qty"].tolist() == [3.0, 2.4, 1.25, 4.0]


def test_perishable_rows_use_perishable_column(forecast):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    perishable = out[out["perishable"] == 1]
    kg_or_mixed = perishable["family"].astype(str).isin(["PRODUCE", "FROZEN FOODS"])
    # not rounded, so order_qty equals the policy column exactly
    assert (perishable.loc[kg_or_mixed, "order_qty"] == perishable.loc[kg_or_mixed, "q50"]).all()
    assert (perishable["rule_used"] == "perishable_q50").all()


def test_nonperishable_rows_use_nonperishable_column():
    # kg non-perishable row so the q90 value is not rounded
    forecast = make_forecast().assign(perishable=np.array([0, 0, 0, 0], dtype="int8"))
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    produce = out[out["family"].astype(str) == "PRODUCE"]
    assert produce["order_qty"].tolist() == [2.0]          # q90 of PRODUCE
    assert (out["rule_used"] == "nonperishable_q90").all()


def test_policy_argument_is_used_not_hard_coded(forecast):
    policy = {"perishable": "q10", "nonperishable": "q50"}
    out = recommend_orders(forecast, policy, stock_mode="demo_zero")
    assert out["rule_used"].tolist() == [
        "perishable_q10", "perishable_q10", "perishable_q10", "nonperishable_q50"]
    # BREAD/BAKERY q10 1.0, FROZEN FOODS q10 1.0, PRODUCE q10 0.5, GROCERY I q50 2.0
    assert out["order_qty"].tolist() == [1.0, 1.0, 0.5, 2.0]


@pytest.mark.parametrize("q90, expected", [
    (3.0, 3.0),
    (3.0000000001, 3.0),     # float noise must not become 4
    (3.000001, 4.0),         # a real fraction still rounds up
    (0.2, 1.0),
    (0.0, 0.0),
])
def test_count_family_rounds_up(forecast, q90, expected):
    # row 0 is GROCERY I, count, non-perishable -> uses q90
    forecast.loc[0, ["q10", "q50", "q90"]] = [0.0, 0.0, q90]
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    grocery = out[out["family"].astype(str) == "GROCERY I"]
    assert grocery["order_qty"].tolist() == [expected]


def test_count_family_orders_are_whole_numbers(forecast):
    out = recommend_orders(forecast, POLICY, stock=make_stock(forecast, [0.3, 0.1, 0.2, 0.7]))
    count = out[out["family"].astype(str).isin(["GROCERY I", "BREAD/BAKERY"])]
    assert (count["order_qty"] == np.floor(count["order_qty"])).all()


def test_kg_and_mixed_families_are_not_rounded(forecast):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    by_family = dict(zip(out["family"].astype(str), out["order_qty"]))
    assert by_family["PRODUCE"] == 1.25        # kg
    assert by_family["FROZEN FOODS"] == 2.4    # mixed


def test_zero_orders_are_positive_zero(forecast):
    # Raghad, Dec 11: never -0.0, for count, kg and mixed rows
    out = recommend_orders(forecast, POLICY, stock=make_stock(forecast, [100.0] * 4))
    assert (out["order_qty"] == 0.0).all()
    assert not np.signbit(out["order_qty"].to_numpy()).any()

    zero = forecast.assign(q10=0.0, q50=0.0, q90=0.0)
    out = recommend_orders(zero, POLICY, stock_mode="demo_zero")
    assert not np.signbit(out["order_qty"].to_numpy()).any()


def test_family_normalized_only_for_unit_lookup(forecast):
    # Raghad, Dec 11: strip + uppercase for the unit lookup, output family unchanged
    raw = [" grocery i ", "produce ", "FROZEN FOODS", "bread/bakery"]
    messy = forecast.assign(family=pd.Categorical(raw))
    out = recommend_orders(messy, POLICY, stock_mode="demo_zero")
    # same rounding as the clean names: count rounded up, kg not rounded
    assert out["order_qty"].tolist() == [3.0, 2.4, 1.25, 4.0]
    # family values copied unchanged
    assert sorted(out["family"].astype(str)) == sorted(raw)
    assert out["family"].dtype == messy["family"].dtype


# ---------------------------------------------------------------------------
# recommend_orders: output integrity
# ---------------------------------------------------------------------------

def test_output_columns_and_sort_order(forecast):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    assert list(out.columns) == OUTPUT_COLUMNS
    assert len(out) == len(forecast)
    pd.testing.assert_frame_equal(out[KEYS], sorted_by_key(forecast)[KEYS])
    assert set(out["stock_source"]) <= {"demo_zero", "provided"}
    assert set(out["rule_used"]) <= {"perishable_q50", "nonperishable_q90"}


def test_order_qty_is_finite_and_non_negative(forecast):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    assert out["order_qty"].dtype == "float64"
    assert np.isfinite(out["order_qty"].to_numpy()).all()
    assert (out["order_qty"] >= 0).all()


@pytest.mark.parametrize("use_stock", [False, True])
def test_forecast_values_and_dtypes_unchanged(forecast, use_stock):
    # issue hard rule + Raghad, Dec 11: q10/q50/q90 (and every forecast column) copied unchanged
    if use_stock:
        stock = make_stock(forecast, [0.5, 1.0, 1.5, 2.0])
        # different integer key dtypes in the stock table must not change forecast dtypes
        stock = stock.astype({"store_nbr": "int64", "item_nbr": "int64"})
        out = recommend_orders(forecast, POLICY, stock=stock)
    else:
        out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    pd.testing.assert_frame_equal(out[FORECAST_COLUMNS], sorted_by_key(forecast),
                                  check_exact=True)


def test_quantiles_match_input_by_key(forecast):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    joined = out.merge(forecast, on=KEYS, suffixes=("_out", "_in"), validate="one_to_one")
    for q in QUANTILES:
        assert (joined[f"{q}_out"].to_numpy() == joined[f"{q}_in"].to_numpy()).all()


def test_two_runs_are_identical(forecast):
    first = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    second = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    pd.testing.assert_frame_equal(first, second, check_exact=True)


@pytest.mark.parametrize("use_stock", [False, True])
def test_inputs_are_not_modified(forecast, use_stock):
    before = forecast.copy(deep=True)
    if use_stock:
        stock = make_stock(forecast, [0.5, 1.0, 1.5, 2.0]).iloc[[3, 1, 0, 2]]
        stock_before = stock.copy(deep=True)
        recommend_orders(forecast, POLICY, stock=stock)
        pd.testing.assert_frame_equal(stock, stock_before, check_exact=True)
    else:
        recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    pd.testing.assert_frame_equal(forecast, before, check_exact=True)


# ---------------------------------------------------------------------------
# save_orders
# ---------------------------------------------------------------------------

def test_saved_parquet_matches_in_memory_output(forecast, tmp_path):
    # Raghad, Dec 11: reloaded parquet matches the in-memory output, including dtypes
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    path = tmp_path / "orders_v1.parquet"
    save_orders(out, path)
    reloaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(reloaded, out, check_exact=True)


def test_save_refuses_to_overwrite_without_flag(forecast, tmp_path):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    path = tmp_path / "orders_v1.parquet"
    save_orders(out, path)

    changed = out.assign(order_qty=out["order_qty"] + 1.0)
    with pytest.raises(FileExistsError):
        save_orders(changed, path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), out, check_exact=True)  # untouched

    save_orders(changed, path, overwrite=True)
    pd.testing.assert_frame_equal(pd.read_parquet(path), changed, check_exact=True)


def test_save_rejects_wrong_columns(forecast, tmp_path):
    out = recommend_orders(forecast, POLICY, stock_mode="demo_zero")
    path = tmp_path / "orders_v1.parquet"
    with pytest.raises(ValueError, match="columns must be exactly"):
        save_orders(out.drop(columns="order_qty"), path)
    assert not path.exists()
