"""Standalone demo of the What-If simulator (does not need or touch the T20 app).

Run from the repo root:
    streamlit run src/whatif/demo_app.py

Data: set RESTOCK_ORDERS_PATH to the saved orders_v1.parquet to use real T19 output.
Without it, clearly labelled SAMPLE data (artificial, not model output) is used.
LLM:  set RESTOCK_WHATIF_LLM=ollama (or transformers) to use a free local model; default: rules only.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import streamlit as st

from src.whatif.page import render
from src.whatif.simulator import make_sample_orders

PATH = os.environ.get("RESTOCK_ORDERS_PATH", "").strip() or None

st.set_page_config(page_title="ReStock AI What-If", layout="wide")


@st.cache_data(show_spinner=False)
def choices(path):
    df = make_sample_orders() if path is None else pd.read_parquet(path, columns=["date", "store_nbr"])
    dates = sorted(pd.to_datetime(df["date"]).unique())
    stores = sorted(int(s) for s in df["store_nbr"].unique())
    return [pd.Timestamp(d) for d in dates], stores


@st.cache_data(show_spinner="Loading orders...")
def load(path, date, store):
    if path is None:
        df = make_sample_orders()
        out = df[(pd.to_datetime(df["date"]) == date) & (df["store_nbr"] == store)]
    else:
        out = pd.read_parquet(path, filters=[("date", "==", pd.Timestamp(date)), ("store_nbr", "==", int(store))])
    return out.reset_index(drop=True)


st.title("ReStock AI: What-If Scenario Simulator")
if PATH is None:
    st.warning("**Sample data.** These numbers are artificial and are not model results.")
try:
    dates, stores = choices(PATH)
except (OSError, ValueError) as exc:
    st.error(f"The orders table could not be read: {exc}")
    st.stop()
c1, c2 = st.columns(2)
store = c1.selectbox("Store", stores)
date = c2.selectbox("Order date", dates, index=len(dates) - 1, format_func=lambda d: f"{d:%a %d %b %Y}")
orders = load(PATH, date, store)
if orders.empty:
    st.info("No recommendations for this store and date.")
    st.stop()
with st.expander(f"Saved recommendations ({len(orders)} products)"):
    st.dataframe(orders, hide_index=True)
render(orders)
