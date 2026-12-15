"""T20 acceptance checks (issue #45) on the STUB table. Run: python -m pytest tests/test_app.py -q"""
import numpy as np
import pandas as pd
import pytest

from app import logic
from src.decision import OUTPUT_COLUMNS, recommend_orders


@pytest.fixture(scope="module")
def stub():
    return logic.make_stub()


def test_stub_schema_and_size(stub):
    assert list(stub.columns) == OUTPUT_COLUMNS            # the 12 T19 columns
    assert 150 <= len(stub) <= 300
    assert (stub["stock_source"] == "demo_zero").all()


def test_1_tomorrows_orders_exact_rows(stub):
    dates, stores = logic.load_choices(None)
    d, s = dates[1], stores[2]
    got = logic.load_orders(None, d, s)
    want = stub[(pd.to_datetime(stub["date"]) == d) & (stub["store_nbr"] == s)].reset_index(drop=True)
    assert len(got) > 0
    pd.testing.assert_frame_equal(got, want)
    assert (got["store_nbr"] == s).all() and (pd.to_datetime(got["date"]) == d).all()


def test_2_whatif_matches_recommend_orders_and_stock_changes_order(stub):
    d, s = logic.load_choices(None)[0][0], logic.load_choices(None)[1][0]
    fc = logic.forecasts_of(logic.load_orders(None, d, s))
    zero, err = logic.run_whatif(fc, logic.DEFAULT_POLICY, [0.0] * len(fc))
    assert err is None
    stock = [3.0 * (i % 4) for i in range(len(fc))]       # different stock per item
    res, err = logic.run_whatif(fc, logic.DEFAULT_POLICY, stock)
    assert err is None
    ref = recommend_orders(fc, logic.DEFAULT_POLICY,
                           stock=fc[["date", "store_nbr", "item_nbr"]].assign(stock_on_hand=np.array(stock, float)),
                           stock_mode=None)
    pd.testing.assert_frame_equal(res, ref)               # same inputs, same output
    assert (res["order_qty"] <= zero["order_qty"] + 1e-9).all()
    assert (res["order_qty"] < zero["order_qty"]).any()    # stock lowered some orders
    # per-row stock: items with different stock are not all reduced by the same amount
    assert res["stock_on_hand"].nunique() > 1
    # a policy change changes orders: q90 for everything is never below q50 for everything
    hi, _ = logic.run_whatif(fc, {"perishable": "q90", "nonperishable": "q90"}, [0.0] * len(fc))
    lo, _ = logic.run_whatif(fc, {"perishable": "q10", "nonperishable": "q10"}, [0.0] * len(fc))
    assert (hi["order_qty"] >= lo["order_qty"]).all() and (hi["order_qty"] > lo["order_qty"]).any()


def test_3_forecast_integrity(stub):
    d, s = logic.load_choices(None)[0][2], logic.load_choices(None)[1][1]
    fc = logic.forecasts_of(logic.load_orders(None, d, s))
    res, err = logic.run_whatif(fc, logic.DEFAULT_POLICY, [1.0] * len(fc))
    assert err is None
    src = stub[(pd.to_datetime(stub["date"]) == d) & (stub["store_nbr"] == s)].reset_index(drop=True)
    for c in ["q10", "q50", "q90"]:
        assert (res[c].to_numpy() == src[c].to_numpy()).all()     # exactly identical, no tolerance
        assert (fc[c].to_numpy() == src[c].to_numpy()).all()


def test_4_works_without_explanation_column(stub):
    assert not logic.has_explanation(stub)
    d, s = logic.load_choices(None)[0][0], logic.load_choices(None)[1][0]
    assert not logic.has_explanation(logic.load_orders(None, d, s))
    with_expl = stub.assign(explanation="x")
    assert logic.has_explanation(with_expl)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), "abc", None])
def test_5_invalid_stock_gives_message_not_crash(bad):
    d, s = logic.load_choices(None)[0][0], logic.load_choices(None)[1][0]
    fc = logic.forecasts_of(logic.load_orders(None, d, s))
    values = [0.0] * len(fc); values[0] = bad
    res, err = logic.run_whatif(fc, logic.DEFAULT_POLICY, values)
    assert res is None and isinstance(err, str) and err


def test_5b_bad_policy_and_wrong_length():
    d, s = logic.load_choices(None)[0][0], logic.load_choices(None)[1][0]
    fc = logic.forecasts_of(logic.load_orders(None, d, s))
    res, err = logic.run_whatif(fc, {"perishable": "q99", "nonperishable": "q90"}, [0.0] * len(fc))
    assert res is None and "policy" in err
    res, err = logic.run_whatif(fc, logic.DEFAULT_POLICY, [0.0])
    assert res is None and "one stock value per item" in err


def test_parquet_path_filters_rows(tmp_path, stub):
    p = tmp_path / "orders.parquet"
    stub.to_parquet(p, index=False)
    dates, stores = logic.load_choices(str(p))
    got = logic.load_orders(str(p), dates[0], stores[0])
    want = stub[(pd.to_datetime(stub["date"]) == dates[0]) & (stub["store_nbr"] == stores[0])]
    assert len(got) == len(want) > 0
    assert (got["q50"].to_numpy() == want["q50"].to_numpy()).all()


# ---------------- redesign: presentation, scenario state, design tokens ----------------
from app import present, scenario, theme


def _row(**kw):
    base = dict(family="GROCERY I", q10=8.3, q50=19.95, q90=44.76, stock_on_hand=0.0, stock_source="demo_zero",
                rule_used="nonperishable_q90", order_qty=45.0, perishable=0, item_nbr=1)
    base.update(kw)
    return pd.Series(base)


def test_formatting_is_display_only_and_readable():
    assert present.fmt_num(12.0) == "12" and present.fmt_num(12.345) == "12.3" and present.fmt_num(0.0) == "0"
    assert present.fmt_signed(-5) == "−5" and present.fmt_signed(12) == "+12" and present.fmt_signed(0) == "0"
    assert present.fmt_date("2017-07-31") == "Monday, 31 July 2017"
    assert present.pretty_family("LIQUOR,WINE,BEER") == "Liquor, wine, beer"
    assert present.pretty_family("BREAD/BAKERY") == "Bread / bakery"
    assert present.pretty_family("GROCERY I") == "Grocery I"


def test_explanation_uses_real_values_and_rounding_rules():
    assert present.explain(_row(stock_on_hand=10, stock_source="provided", rule_used="perishable_q50", perishable=1,
                                q50=25.0, order_qty=15.0, family="DAIRY")) == (
        "Based on the expected demand estimate of 25 units and 10 units in stock, the suggested order is 15 units.")
    kg = present.explain(_row(family="PRODUCE", q90=12.34, order_qty=12.34))
    assert "12.3 kg" in kg and "rounded" not in kg                      # weight items are not rounded
    cnt = present.explain(_row(q90=44.76, order_qty=45.0))
    assert "rounded up to whole units" in cnt and "assumed in stock" in cnt
    none = present.explain(_row(stock_on_hand=50, stock_source="provided", order_qty=0.0))
    assert "no order is suggested" in none and "already covers" in none


def test_summary_filters_and_sort_never_change_values(stub):
    d, s = logic.load_choices(None)[0][0], logic.load_choices(None)[1][0]
    o = logic.load_orders(None, d, s)
    before = o.copy()
    sm = present.summarize(o)
    assert sm["total"] == len(o) and sm["to_order"] + sm["no_order"] == sm["total"]
    assert len(present.filter_orders(o, "order")) == sm["to_order"]
    assert present.filter_orders(o, "perishable_order")["perishable"].astype(bool).all()
    one = present.filter_orders(o, search=str(o["item_nbr"].iloc[0]))
    assert (one["item_nbr"] == o["item_nbr"].iloc[0]).all() and len(one) >= 1
    assert present.filter_orders(o, search="dairy")["family"].astype(str).eq("DAIRY").all()
    assert len(present.filter_orders(o, groups=["DAIRY"], kind="Other")) == 0     # dairy is perishable
    top = present.sort_orders(o, "order")["order_qty"].to_numpy()
    assert (top[:-1] >= top[1:]).all()
    pd.testing.assert_frame_equal(o, before)                                      # nothing was modified


def test_scenario_edits_are_keyed_by_item_not_row_position():
    baseline = {101: 0.0, 102: 0.0, 103: 0.0}
    # the grid currently shows [103, 101] (filtered/sorted); row 0 is item 103
    edits, problems = scenario.fold_edits({}, baseline, [103, 101], {0: {"stock_on_hand": 7}})
    assert edits == {103: 7.0} and not problems
    # editing back to the baseline removes the edit
    edits, _ = scenario.fold_edits(edits, baseline, [101, 103], {1: {"stock_on_hand": 0}})
    assert edits == {}
    assert scenario.stock_values(baseline, {102: 5.0}, [101, 102, 103]) == [0.0, 5.0, 0.0]


@pytest.mark.parametrize("bad", [None, float("nan"), -3, "abc", float("inf")])
def test_scenario_rejects_invalid_stock_and_keeps_previous_value(bad):
    edits, problems = scenario.fold_edits({101: 4.0}, {101: 0.0}, [101], {0: {"stock_on_hand": bad}})
    assert edits == {101: 4.0} and len(problems) == 1 and "0 or more" in problems[0]


def test_scenarios_are_isolated_by_store_and_date():
    store = {}
    a = scenario.get_scenario(store, scenario.scope_key(11, "2017-07-31"))
    a["stock"][1] = 5.0
    b = scenario.get_scenario(store, scenario.scope_key(24, "2017-07-31"))
    c = scenario.get_scenario(store, scenario.scope_key(11, "2017-07-30"))
    assert b["stock"] == {} and c["stock"] == {} and b["policy"] == logic.DEFAULT_POLICY


def test_comparison_status_and_totals(stub):
    d, s = logic.load_choices(None)[0][0], logic.load_choices(None)[1][0]
    o = logic.load_orders(None, d, s)
    fc = logic.forecasts_of(o)
    res, err = logic.run_whatif(fc, logic.DEFAULT_POLICY, [0.0] * len(fc))
    cmp0 = scenario.compare_orders(o, res)
    assert (cmp0["status"] == "same").all() and (cmp0["delta"] == 0).all()   # stock 0 + default policy = saved table
    res2, _ = logic.run_whatif(fc, {"perishable": "q10", "nonperishable": "q10"}, [0.0] * len(fc))
    cmp2 = scenario.compare_orders(o, res2)
    assert set(cmp2["status"]) <= {"down", "same"} and (cmp2["status"] == "down").any()
    assert np.allclose(cmp2["delta"], cmp2["new_order"] - cmp2["original_order"])


def test_design_tokens_meet_wcag_aa():
    for fg, bg in theme.CONTRAST_PAIRS:
        assert theme.contrast(theme.color(fg), theme.color(bg)) >= 4.5, (fg, bg)


# ---------------- review fixes: validation, saved policy, totals, tables, callbacks, theme, app smoke ----------------
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_missing_columns_are_reported_clearly(tmp_path):
    p = tmp_path / "bad.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2017-07-24"]), "store_nbr": [1]}).to_parquet(p)
    with pytest.raises(ValueError, match="missing columns"):
        logic.load_choices(str(p))
    with pytest.raises(ValueError, match="missing columns"):
        logic.load_orders(str(p), "2017-07-24", 1)
    with pytest.raises(OSError):
        logic.load_choices(str(tmp_path / "nope.parquet"))


def test_saved_policy_is_read_from_the_saved_rows(stub):
    assert logic.saved_policy(stub) == logic.DEFAULT_POLICY
    fc = logic.forecasts_of(stub[stub["store_nbr"] == 11])
    other, err = logic.run_whatif(fc, {"perishable": "q90", "nonperishable": "q10"}, [0.0] * len(fc))
    assert err is None and logic.saved_policy(other) == {"perishable": "q90", "nonperishable": "q10"}
    mixed = stub.copy()
    mixed.loc[mixed.index[0], "rule_used"] = "nonperishable_q10" if mixed["perishable"].iloc[0] == 0 else "perishable_q10"
    assert logic.saved_policy(mixed) is None


def test_new_scenario_starts_from_the_saved_policy():
    sc = scenario.get_scenario({}, "k", {"perishable": "q90", "nonperishable": "q10"})
    assert sc["policy"] == sc["base_policy"] == {"perishable": "q90", "nonperishable": "q10"}
    sc["policy"]["perishable"] = "q10"
    assert sc["base_policy"]["perishable"] == "q90"          # the original is not changed by edits


def test_totals_never_mix_units_and_count_mixed_items():
    frame = pd.DataFrame({"unit": ["count", "kg", "mixed", "count"], "original_order": [10, 2.5, 7, 5],
                          "new_order": [8, 2.0, 9, 5]})
    t = scenario.scenario_totals(frame)
    assert t["count"] == (15.0, 13.0) and t["kg"] == (2.5, 2.0) and t["mixed"] == 1


def test_display_tables_do_not_change_source_values(stub):
    d, s = logic.load_choices(None)[0][0], logic.load_choices(None)[1][0]
    o = logic.load_orders(None, d, s)
    before = o.copy()
    table = present.orders_table(o)
    assert list(table.columns) == ["item", "group", "order", "unit", "q50", "q10", "q90", "stock", "basis"]
    pd.testing.assert_frame_equal(o, before)
    fc = logic.forecasts_of(o)
    res, _ = logic.run_whatif(fc, logic.DEFAULT_POLICY, [0.0] * len(fc))
    full = res.merge(scenario.compare_orders(o, res), on="item_nbr").assign(unit=lambda df: df["family"].map(present.unit_of))
    grid = present.whatif_table(full)
    assert len(grid) == len(full) and set(grid["status"]) == {"No change"}
    assert (res["order_qty"].to_numpy() == full["order_qty"].to_numpy()).all()   # the unrounded values stay in `full`


def test_sort_group_item_orders_by_group_then_item(stub):
    out = present.sort_orders(stub, "group_item")
    key = list(zip(out["family"].astype(str), out["item_nbr"]))
    assert key == sorted(key)


class _FakeStreamlit:
    def __init__(self):
        self.session_state = {}


def test_edit_callback_folds_edits_and_remounts_on_rejection(monkeypatch):
    from app.views import whatif
    fake = _FakeStreamlit()
    monkeypatch.setattr(whatif, "st", fake)
    scopes = fake.session_state.setdefault("scenarios", {})
    sc = scenario.get_scenario(scopes, "s")
    baseline = {1: 0.0, 2: 0.0}
    fake.session_state["k"] = {"edited_rows": {1: {"stock_on_hand": 4}}}
    whatif._on_edit("s", "k", [2, 1], baseline)               # row 1 is item 1 in this grid order
    assert sc["stock"] == {1: 4.0} and sc["nonce"] == 0
    fake.session_state["k"] = {"edited_rows": {0: {"stock_on_hand": -2}}}
    whatif._on_edit("s", "k", [2, 1], baseline)
    assert sc["stock"] == {1: 4.0} and sc["nonce"] == 1 and fake.session_state["whatif_problems"]
    whatif._reset_item("s", 1)
    assert sc["stock"] == {} and sc["nonce"] == 2
    sc["stock"][2] = 1.0
    sc["policy"]["perishable"] = "q10"
    whatif._reset_all("s")
    assert sc["stock"] == {} and sc["policy"] == sc["base_policy"]
    assert fake.session_state["pol_perishable_s"] == sc["base_policy"]["perishable"]


def test_config_toml_matches_design_tokens():
    tomllib = pytest.importorskip("tomllib")
    cfg = tomllib.loads((Path(APP_FILE).parent.parent / ".streamlit" / "config.toml").read_text(encoding="utf8"))["theme"]
    T = theme.TOKENS
    assert cfg["primaryColor"] == T["brand"] and cfg["textColor"] == T["text"]
    assert cfg["backgroundColor"] == T["surface"] and cfg["secondaryBackgroundColor"] == T["muted"]
    assert cfg["borderColor"] == T["border"] and cfg["linkColor"] == T["brand"]
    assert (cfg["redColor"], cfg["greenColor"], cfg["orangeColor"], cfg["blueColor"]) == (
        T["danger"][0], T["success"][0], T["warning"][0], T["info"][0])


def test_stylesheet_has_tokens_status_colours_and_no_unfilled_marker():
    css = theme.stylesheet()
    assert "/*STATUS*/" not in css and "--rs-brand:#0B1F3A" in css and ".rs-danger{" in css


def _run_app(monkeypatch, path):
    monkeypatch.setenv("RESTOCK_SKIP_SETUP", "1")    # these checks test the pages, not the start page
    if path is None:
        monkeypatch.delenv("RESTOCK_ORDERS_PATH", raising=False)
    else:
        monkeypatch.setenv("RESTOCK_ORDERS_PATH", str(path))
    return AppTest.from_file(APP_FILE, default_timeout=60).run()


def test_app_renders_sample_data_without_errors(monkeypatch):
    at = _run_app(monkeypatch, None)
    assert not at.exception
    assert any("STUB sample data" in h.value for h in at.get("html"))


def test_app_shows_a_message_for_a_missing_file(monkeypatch, tmp_path):
    at = _run_app(monkeypatch, tmp_path / "missing.parquet")
    assert not at.exception
    assert any("could not be used" in h.value for h in at.get("html"))


def test_app_shows_a_message_for_a_table_with_missing_columns(monkeypatch, tmp_path):
    p = tmp_path / "bad.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2017-07-24"]), "store_nbr": [1], "x": [1]}).to_parquet(p)
    at = _run_app(monkeypatch, p)
    assert not at.exception
    assert any("missing columns" in h.value for h in at.get("html"))


def test_app_reloads_a_replaced_file(monkeypatch, tmp_path, stub):
    p = tmp_path / "orders.parquet"
    stub[stub["store_nbr"] == 11].to_parquet(p, index=False)
    at = _run_app(monkeypatch, p)
    assert [o for o in at.selectbox(key="store").options] == ["Store 11"]
    stub.to_parquet(p, index=False)
    os.utime(p, (os.path.getmtime(p) + 10, os.path.getmtime(p) + 10))
    at = _run_app(monkeypatch, p)
    assert len(at.selectbox(key="store").options) == 4


def test_app_does_not_warn_about_widget_defaults(monkeypatch, caplog):
    with caplog.at_level("WARNING"):
        at = _run_app(monkeypatch, None)
    assert not at.exception
    assert not [r for r in caplog.records if "default value but also had its value set" in r.getMessage()]


# ---------- start page (setup) ----------

def _start(monkeypatch, path=None):
    monkeypatch.delenv("RESTOCK_SKIP_SETUP", raising=False)
    monkeypatch.delenv("RESTOCK_WHATIF_PAGE", raising=False)
    if path is None:
        monkeypatch.delenv("RESTOCK_ORDERS_PATH", raising=False)
    else:
        monkeypatch.setenv("RESTOCK_ORDERS_PATH", str(path))
    return AppTest.from_file(APP_FILE, default_timeout=60).run()


def test_start_page_is_shown_first(monkeypatch):
    at = _start(monkeypatch)
    assert not at.exception
    assert any("rs-hero" in h.value for h in at.get("html"))
    assert "store" not in [w.key for w in at.selectbox]      # the app pages are not open yet


def test_start_page_opens_sample_data(monkeypatch):
    at = _start(monkeypatch)
    at.radio(key="setup_data").set_value("STUB sample data (artificial)").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("STUB sample data" in h.value for h in at.get("html"))
    assert len(at.selectbox(key="store").options) == 4


def test_start_page_strips_quotes_and_opens_saved_table(monkeypatch, tmp_path, stub):
    p = tmp_path / "orders.parquet"
    stub.to_parquet(p, index=False)
    at = _start(monkeypatch)
    at.radio(key="setup_data").set_value("Saved forecast table").run()
    at.text_input(key="setup_path").input(f'"{p}"').run()
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["config"]["path"] == str(p)
    assert len(at.selectbox(key="store").options) == 4


def test_start_page_rejects_a_missing_file(monkeypatch, tmp_path):
    at = _start(monkeypatch)
    at.radio(key="setup_data").set_value("Saved forecast table").run()
    at.text_input(key="setup_path").input(str(tmp_path / "missing.parquet")).run()
    at.button[0].click().run()
    assert not at.exception
    assert "config" not in at.session_state
    assert any("No file was found" in h.value for h in at.get("html"))


def test_start_page_uses_the_environment_path_as_default(monkeypatch, tmp_path, stub):
    p = tmp_path / "orders.parquet"
    stub.to_parquet(p, index=False)
    at = _start(monkeypatch, p)
    assert at.text_input(key="setup_path").value == str(p)


# ---------- table pagination (display only) ----------

def test_page_slice_pages_rows_and_resets_when_filters_change(monkeypatch):
    from types import SimpleNamespace
    from app import ui
    fake = SimpleNamespace(session_state={})
    monkeypatch.setattr(ui, "st", fake)
    frame = pd.DataFrame({"item_nbr": range(60)})
    rows, info = ui.page_slice(frame, "t", "sig1")
    assert list(rows["item_nbr"]) == list(range(25)) and info["pages"] == 3 and info["page"] == 1
    fake.session_state["t_page"] = 3
    rows, info = ui.page_slice(frame, "t", "sig1")
    assert list(rows["item_nbr"]) == list(range(50, 60))
    fake.session_state["t_page"] = 9                      # out of range is clamped to the last page
    assert ui.page_slice(frame, "t", "sig1")[1]["page"] == 3
    rows, info = ui.page_slice(frame, "t", "sig2")        # new filters: back to page 1
    assert info["page"] == 1 and list(rows["item_nbr"]) == list(range(25))
    fake.session_state["t_size"] = 10
    assert ui.page_slice(frame, "t", "sig2")[1]["pages"] == 6
    pd.testing.assert_frame_equal(frame, pd.DataFrame({"item_nbr": range(60)}))   # source never changed


def test_orders_table_pages_through_all_rows(monkeypatch, tmp_path):
    big = logic.make_stub(n_stores=1, n_items=60, n_days=1)
    p = tmp_path / "big.parquet"
    big.to_parquet(p, index=False)
    at = _run_app(monkeypatch, p)
    assert not at.exception
    assert len(at.dataframe[0].value) == 25
    first = set(at.dataframe[0].value["item"])
    at.button(key="orders_pg_next").click().run()
    assert not at.exception
    second = set(at.dataframe[0].value["item"])
    assert len(second) == 25 and not first & second
    at.button(key="orders_pg_next").click().run()
    assert len(at.dataframe[0].value) == 10                 # 60 rows: 25 + 25 + 10
    assert at.button(key="orders_pg_next").disabled


def test_browsed_file_is_saved_outside_the_repo_and_usable(stub, tmp_path, monkeypatch):
    import io
    import tempfile
    from types import SimpleNamespace
    from app.views import setup
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    buf = io.BytesIO()
    stub.to_parquet(buf, index=False)
    up = SimpleNamespace(name="orders v1 (copy).parquet", getvalue=buf.getvalue)
    path = setup.save_upload(up)
    assert path.startswith(str(tmp_path)) and path.endswith(".parquet") and " " not in os.path.basename(path)
    assert setup.save_upload(up) == path                       # same file, same path
    assert setup.check_table(path) is None
    pd.testing.assert_frame_equal(pd.read_parquet(path), stub)



def test_demo_assumptions_and_stub_label_are_visible_on_the_page(monkeypatch):
    at = _run_app(monkeypatch, None)
    text = " ".join(h.value for h in at.get("html"))
    assert "Demo mode" in text and "demonstration ordering policy" in text
    assert "median approximation, not a calibrated median" in text and "No savings or waste" in text
    assert "STUB" in text
