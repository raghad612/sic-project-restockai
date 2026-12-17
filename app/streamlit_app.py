"""ReStock AI demo app (T20): application shell, shared store/date context and navigation.

Run from the repo root:  streamlit run app/streamlit_app.py
A start page asks for the saved table (or SAMPLE data) and the optional Ask What-If settings.
RESTOCK_ORDERS_PATH and the RESTOCK_WHATIF_* variables, if set, fill its defaults; RESTOCK_SKIP_SETUP=1 skips it.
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
from app.views import setup as setup_view



def load_ask_whatif(enabled):
    """The optional Ask What-If page module (src/whatif), or None if it is off, missing or broken."""
    if not enabled:
        return None
    try:
        from src.whatif import page
        return page
    except Exception:
        return None


def render_ask_whatif(ctx):
    try:
        load_ask_whatif(True).render(ctx.orders)
    except Exception as exc:
        st.error(f"The Ask What-If assistant is unavailable: {exc}. The other pages are not affected.")

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")     # official brand files, copied from branding/final (see branding/README.md)
st.set_page_config(page_title="ReStock AI", page_icon=os.path.join(ASSETS, "favicon_navy.png"), layout="wide",
                   initial_sidebar_state="collapsed")

LOGO_HEIGHT = 26    # px, in the top navigation bar
SKIP_SETUP_ENV = "RESTOCK_SKIP_SETUP"   # 1 = no start page, read settings from the environment (tests)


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
                            "Check the path under \"Change data or settings\".")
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


def context_bar(PATH):
    dates, stores = load_or_stop(cached_choices, PATH, file_stamp(PATH))
    if not dates:
        ui.notice("danger", "<b>No forecasts to show.</b> The saved forecast table has no rows.")
        st.stop()
    toolbar = st.container(key="rs_toolbar")          # styled as a card (theme.css)
    col_store, col_date, col_chips, col_help = toolbar.columns([1.0, 2.2, 3.0, 1.9], vertical_alignment="bottom")
    store = col_store.selectbox("Store", stores, key="store", format_func=lambda s: f"Store {s}")
    date = col_date.selectbox("Order date", dates, key="date", index=len(dates) - 1, format_func=present.fmt_date)
    sample = PATH is None
    chips = [ui.chip("warning", "Demo mode", "flask"),
             ui.chip("warning" if sample else "info", "STUB sample data" if sample else "Saved forecasts",
                     "alert" if sample else "database")]
    col_chips.html(f'<div class="rs-chips">{"".join(chips)}</div>')
    with col_help.popover("How recommendations work", icon=":material/help:", width="stretch"):
        st.markdown(METHOD)
        with st.expander("Technical details"):
            st.markdown(f"- Data: `{'built-in sample table' if sample else os.path.basename(PATH)}`\n"
                        "- Order quantities come from the project decision layer (src/decision.py); forecasts are never changed here.")
        if st.button("Change data or settings", icon=":material/settings:", key="change_settings", width="stretch"):
            st.session_state.pop("config", None)
            st.rerun()
    return store, date, sample


def main():
    ui.inject_css()
    st.logo(os.path.join(ASSETS, "logo_navy.svg"), size=LOGO_HEIGHT)
    if "config" not in st.session_state:
        if os.environ.get(SKIP_SETUP_ENV, "").strip() == "1":
            st.session_state["config"] = setup_view.config_from_env()
        else:
            setup_view.render()      # start page; it reruns into the app once the user presses Open
            st.stop()
    config = st.session_state["config"]
    PATH = config["path"]
    ask_whatif = load_ask_whatif(config["ask_whatif"])
    # The page functions read `ctx`, which is assigned below before nav.run() calls them
    # (a closure looks the name up when it is called, not when it is defined).
    pages = [
        st.Page(lambda: orders_view.render(ctx), title="Recommended orders", icon=":material/inventory_2:",
                url_path="orders", default=True),
        st.Page(lambda: whatif_view.render(ctx), title="What-if planner", icon=":material/tune:",
                url_path="what-if"),
    ]
    if ask_whatif is not None:
        pages.append(st.Page(lambda: render_ask_whatif(ctx), title="Ask What-If", icon=":material/chat:",
                             url_path="ask-what-if"))
    nav = st.navigation(pages, position="top")
    orders_view.keep_filters()      # filters of both pages survive a visit to the other page
    whatif_view.keep_filters()
    store, date, sample = context_bar(PATH)
    # Issue #45 hard rule: the DEMO assumptions stay visible at the top of every page.
    ui.notice("warning", "<b>Demo mode.</b> Orders follow a demonstration ordering policy (not optimized or validated). "
                         "The Expected estimate (q50) is a median approximation, not a calibrated median. "
                         "No savings or waste results are measured or claimed.", "flask")
    if sample:
        ui.notice("warning", "<b>STUB sample data.</b> These numbers are artificial and generated by code for demonstration. "
                             "They are not model results and must not be quoted as results. Use \"Change data or settings\" "
                             "under How recommendations work to open the saved forecast table.")
    orders = load_or_stop(cached_orders, PATH, file_stamp(PATH), date, store)
    if orders.empty:
        ui.empty_state("No recommendations for this store and date", "Choose another store or order date.")
        st.stop()
    ctx = PageContext(store=store, date=date, sample=sample, orders=orders)
    nav.run()


main()
