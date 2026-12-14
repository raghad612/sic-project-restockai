"""ReStock AI demo app (T20): application shell, shared store/date context and navigation.

Run from the repo root:  streamlit run app/streamlit_app.py
Real table: set RESTOCK_ORDERS_PATH to orders_v1.parquet. Without it the app shows clearly labelled SAMPLE data.
The app reads saved outputs only. It trains no model and makes no new predictions.
Pages live in app/views/, design tokens in app/theme.py, display logic in app/present.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # so `import app` / `import src` work

import streamlit as st

from app import logic, present, ui
from app.context import PageContext
from app.views import orders as orders_view
from app.views import whatif as whatif_view

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")     # official brand files, copied from branding/final (see branding/README.md)
st.set_page_config(page_title="ReStock AI", page_icon=os.path.join(ASSETS, "favicon.png"), layout="wide",
                   initial_sidebar_state="collapsed")

LOGO_HEIGHT = 26    # px, in the top navigation bar
PATH = logic.orders_source()


def file_stamp(path):
    """Modification time of the saved table. It is part of the cache key, so replacing the file
    under the same path is picked up without restarting the app."""
    return os.path.getmtime(path) if path and os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def cached_choices(path, stamp):
    return logic.load_choices(path)


@st.cache_data(show_spinner="Loading recommendations...")
def cached_orders(path, stamp, date, store):
    return logic.load_orders(path, date, store)


def load_or_stop(loader, *args):
    """Run a loader. A missing or invalid saved table is shown as a message and stops the page.
    The app never falls back to sample data for a configured path."""
    try:
        return loader(*args)
    except (OSError, ValueError) as exc:
        ui.notice("danger", f"<b>The saved forecast table could not be used.</b> {ui.esc(exc)} "
                            f"Check the path in {logic.ORDERS_PATH_ENV}.")
        st.stop()


METHOD = """
**What you are looking at**

- **Low, Expected and High** are the lower end, the middle and the upper end of the demand we expect for a product on the
  order date. Actual sales can fall outside this range.
- **Suggested order** = the demand estimate you order against, minus the stock on hand, never below zero.
  Items counted in units are rounded up to whole units; items sold by weight are not.
- **Ordering basis** is the demand estimate used. Perishable products use the *Expected* estimate to limit waste.
  Other products use the *Higher* estimate to limit shortages.

**Limits of this demonstration**

- The ordering policy is a demonstration policy. It has not been optimized or validated.
- *Expected* is an approximate median, not a calibrated one.
- Stock on hand is not measured yet and is assumed to be 0 unless you change it in the What-if planner.
- No savings, waste reduction or stockout reduction is measured or claimed.
"""


def context_bar():
    dates, stores = load_or_stop(cached_choices, PATH, file_stamp(PATH))
    if not dates:
        ui.notice("danger", "<b>No forecasts to show.</b> The saved forecast table has no rows.")
        st.stop()
    col_store, col_date, col_chips, col_help = st.columns([1.0, 2.3, 3.4, 1.5], vertical_alignment="bottom")
    store = col_store.selectbox("Store", stores, key="store", format_func=lambda s: f"Store {s}")
    date = col_date.selectbox("Order date", dates, key="date", index=len(dates) - 1, format_func=present.fmt_date)
    sample = PATH is None
    chips = [ui.chip("warning", "Demo mode", "flask"),
             ui.chip("warning" if sample else "info", "Sample data (artificial)" if sample else "Saved forecasts",
                     "alert" if sample else "database")]
    col_chips.html(f'<div class="rs-chips">{"".join(chips)}</div>')
    with col_help.popover("How recommendations work", icon=":material/help:", width="stretch"):
        st.markdown(METHOD)
        with st.expander("Technical details"):
            st.markdown(f"- Data: `{'built-in sample table' if sample else os.path.basename(PATH)}`\n"
                        "- Order quantities come from the project decision layer (src/decision.py); forecasts are never changed here.")
    return store, date, sample


def main():
    ui.inject_css()
    st.logo(os.path.join(ASSETS, "logo.svg"), size=LOGO_HEIGHT)
    # The page functions read `ctx`, which is assigned below before nav.run() calls them
    # (a closure looks the name up when it is called, not when it is defined).
    nav = st.navigation([
        st.Page(lambda: orders_view.render(ctx), title="Recommended orders", icon=":material/inventory_2:",
                url_path="orders", default=True),
        st.Page(lambda: whatif_view.render(ctx), title="What-if planner", icon=":material/tune:",
                url_path="what-if"),
    ], position="top")
    orders_view.keep_filters()      # filters of both pages survive a visit to the other page
    whatif_view.keep_filters()
    store, date, sample = context_bar()
    if sample:
        ui.notice("warning", "<b>Sample data.</b> These numbers are artificial and generated by code for demonstration. "
                             "They are not model results and must not be quoted as results. Set RESTOCK_ORDERS_PATH to "
                             "use the saved forecast table.")
    orders = load_or_stop(cached_orders, PATH, file_stamp(PATH), date, store)
    if orders.empty:
        ui.empty_state("No recommendations for this store and date", "Choose another store or order date.")
        st.stop()
    ctx = PageContext(store=store, date=date, sample=sample, orders=orders)
    nav.run()


main()
