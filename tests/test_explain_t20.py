"""T21 x T20: the explained table (12 T19 columns + explanation) loads in the T20 app.

Skipped until T20 (`app/`) is on the branch. Run: python -m pytest tests/test_explain_t20.py -q
"""
import pandas as pd
import pytest

logic = pytest.importorskip("app.logic")

from src.decision import OUTPUT_COLUMNS  # noqa: E402
from src.explain import EXPLAINED_COLUMNS, TEMPLATES, add_explanations, save_explained  # noqa: E402


@pytest.fixture(scope="module")
def stub():
    return logic.make_stub()


def test_explained_table_loads_in_t20(stub, tmp_path):
    explained = add_explanations(stub)
    path = tmp_path / "orders_v1_explained.parquet"
    save_explained(explained, path)

    dates, stores = logic.load_choices(str(path))
    d, s = dates[0], stores[0]
    got = logic.load_orders(str(path), d, s)
    want = stub[(pd.to_datetime(stub["date"]) == d) & (stub["store_nbr"] == s)].reset_index(drop=True)

    assert list(got.columns) == EXPLAINED_COLUMNS
    assert logic.has_explanation(got)
    # the 12 T19 columns are exactly what T19 produced: no value or type changes
    pd.testing.assert_frame_equal(got[OUTPUT_COLUMNS], want)
    assert got["explanation"].str.startswith("Demonstration policy:").all()


def test_t20_still_works_with_plain_orders(stub, tmp_path):
    path = tmp_path / "orders_v1.parquet"
    stub.to_parquet(path, index=False)
    dates, stores = logic.load_choices(str(path))
    got = logic.load_orders(str(path), dates[0], stores[0])
    assert not logic.has_explanation(got)


def test_accepted_rewrite_reaches_t20_and_others_keep_the_template(stub, tmp_path):
    label = stub.index[0]
    rule = stub.loc[label, "rule_used"]
    rewrite = TEMPLATES[rule].replace("Recommended order:", "Suggested order:")
    explained = add_explanations(stub, rewrites={label: rewrite, stub.index[1]: "Order {order_qty} now."})
    path = tmp_path / "explained.parquet"
    save_explained(explained, path)

    row = stub.loc[label]
    got = logic.load_orders(str(path), row["date"], row["store_nbr"])
    text = got.loc[got["item_nbr"] == row["item_nbr"], "explanation"].iloc[0]
    assert "Suggested order:" in text                      # accepted rewrite shown

    other = stub.loc[stub.index[1]]
    got2 = logic.load_orders(str(path), other["date"], other["store_nbr"])
    text2 = got2.loc[got2["item_nbr"] == other["item_nbr"], "explanation"].iloc[0]
    assert "Recommended order:" in text2                   # invalid rewrite -> template
