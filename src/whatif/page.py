"""Streamlit panel for the natural-language What-If simulator.

render(orders) draws the whole feature for the saved orders of one store and date. It only
reads `orders` and keeps its own state under keys starting with "askwi_", so it cannot change
any other page's state. Used by src/whatif/demo_app.py, and can be added to the T20 app as an
extra page (see notes/whatif.md).
"""
import json

import pandas as pd
import streamlit as st

from src.whatif import llm as llm_module
from src.whatif.narrate import fmt, fmt_signed
from src.whatif.schema import QUANTILE_NAME
from src.whatif.simulator import ask, ask_for_item

EXAMPLES = [
    "What if I increase my current stock of eggs from 10 to 30 units?",
    "What if I start tomorrow with zero stock?",
    "Use the high demand estimate for perishable products",
    "What if I change the inventory policy?",
]
UNIT_WORD = {"count": "units", "kg": "kg", "mixed": "units/kg"}


@st.cache_resource(show_spinner="Loading the language model...")
def load_llm(backend, model, settings_id):
    """The configured LLM, loaded once per backend, model and key. Returns (llm or None, error text or None).
    settings_id is a fingerprint of the key and address, so a corrected key loads a new connection
    (the key itself is not used as a cache argument)."""
    try:
        return llm_module.from_env(), None
    except llm_module.LLMError as exc:
        return None, str(exc)
    except Exception as exc:                      # a broken install must not stop the page
        return None, f"{type(exc).__name__}: {exc}"


def apply_streamlit_secrets():
    """Copy the What-If settings from Streamlit secrets (.streamlit/secrets.toml locally, or the
    app's Secrets on Streamlit Community Cloud) into the environment, unless already set.
    The API key is never written to the repository or shown on the page."""
    import os
    try:
        secrets = st.secrets
        for key in llm_module.SECRET_KEYS:
            if key in secrets and not os.environ.get(key):
                os.environ[key] = str(secrets[key])
    except Exception:           # no secrets file: nothing to copy
        pass


def settings_fingerprint():
    """Short hash of the key and address settings: changes when the user corrects a key."""
    import hashlib
    import os
    parts = [os.environ.get(name, "") for name in ("GROQ_API_KEY", "RESTOCK_WHATIF_API_KEY",
                                                   "RESTOCK_WHATIF_BASE_URL", "RESTOCK_WHATIF_4BIT")]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def current_llm():
    import os
    apply_streamlit_secrets()
    backend = os.environ.get(llm_module.BACKEND_ENV, "none")
    model = os.environ.get(llm_module.MODEL_ENV, "")
    return load_llm(backend, model, settings_fingerprint())


def basis_text(rule):
    return QUANTILE_NAME[str(rule).rpartition("_")[2]].capitalize()


def comparison_table(frame):
    """Display table (display only; values come from the simulation)."""
    return pd.DataFrame({
        "Item": frame["item_nbr"].astype(str),
        "Product group": frame["family"],
        "Unit": frame["unit"].map(UNIT_WORD),
        "Expected demand": frame["q50"].map(fmt),
        "Stock before → after": [f"{fmt(a)} → {fmt(b)}" for a, b in zip(frame["stock_before"], frame["stock_after"])],
        "Basis before → after": [f"{basis_text(a)} → {basis_text(b)}"
                                 for a, b in zip(frame["rule_before"], frame["rule_after"])],
        "Original order": frame["order_before"].map(fmt),
        "Simulated order": frame["order_after"].map(fmt),
        "Difference": frame["delta"].map(fmt_signed),
    })


def item_picker(answer, orders, llm, key):
    """For a 'which item?' question: pick from the listed items instead of retyping."""
    choices = answer.interpretation.choices if answer.interpretation else []
    if not choices:
        return
    lookup = orders.set_index(orders["item_nbr"].astype(int))
    def label(item):
        r = lookup.loc[item]
        return (f"Item {item} · expected demand {fmt(r['q50'])} · current order {fmt(r['order_qty'])}")
    col_pick, col_go = st.columns([4, 1], vertical_alignment="bottom")
    item = col_pick.selectbox("Pick the item", choices, format_func=label, key=f"{key}_pick")
    if col_go.button("Simulate for this item", key=f"{key}_pick_go", width="stretch"):
        st.session_state[f"{key}_answer"] = ask_for_item(answer.interpretation, item, orders, llm)
        st.rerun()


def show_answer(answer, llm_name, orders=None, llm=None, key="askwi"):
    if answer.status == "clarify":
        st.info("**I need a bit more detail.** " + answer.message, icon=":material/help:")
        if orders is not None:
            item_picker(answer, orders, llm, key)
    elif answer.status == "unsupported":
        st.warning("**This scenario is not supported.** " + answer.message, icon=":material/block:")
    elif answer.status == "error":
        st.error("**The scenario could not be calculated.** " + answer.message, icon=":material/error:")
    for note in answer.notes:
        st.caption(":material/info: " + note)
    if answer.status != "ok":
        return

    source = answer.interpretation.source
    if source == "llm":
        reader = f"language model ({llm_name}), checked against the question and the data"
    elif llm_name != "none":
        reader = "built-in rules (the language model's reading could not be used)"
    else:
        reader = "built-in rules"
    st.markdown(f"**Understood as:** {answer.understood}  \n"
                f"<small>Read by: {reader}. "
                "Order quantities are always calculated by the decision layer (T19).</small>",
                unsafe_allow_html=True)

    sim = answer.simulation
    affected = sim.comparison[sim.comparison["item_nbr"].isin(sim.affected)]
    if len(affected) == 1:
        row = affected.iloc[0]
        unit = UNIT_WORD[row["unit"]]
        c1, c2, c3 = st.columns(3)
        c1.metric("Original order", f"{fmt(row['order_before'])} {unit}")
        c2.metric("Simulated order", f"{fmt(row['order_after'])} {unit}",
                  delta=None if not row["order_changed"] else f"{fmt_signed(row['delta'])} {unit}",
                  delta_color="off")
        c3.metric("Stock on hand", f"{fmt(row['stock_after'])} {unit}",
                  delta=None if row["stock_before"] == row["stock_after"] else f"was {fmt(row['stock_before'])}",
                  delta_color="off")
    elif len(affected) > 1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Products changed", f"{len(affected)} of {len(sim.comparison)}")
        c2.metric("Orders higher", int((affected["delta"] > 1e-9).sum()))
        c3.metric("Orders lower", int((affected["delta"] < -1e-9).sum()))

    label = "Explanation (written by the language model; numbers inserted and checked by Python)" \
        if answer.explanation_source == "llm" else "Explanation"
    st.markdown(f"**{label}**  \n{answer.explanation}")

    if len(affected):
        st.markdown("**Original vs simulated** (only products whose stock or ordering basis changed)")
        st.dataframe(comparison_table(affected), hide_index=True, width="stretch")
    with st.expander("Technical details"):
        st.markdown(f"- Policy before: `{sim.base_policy}`  \n- Policy in the scenario: `{sim.new_policy}`  \n"
                    "- The original was recomputed with `recommend_orders` and matches the saved orders.  \n"
                    "- q10, q50 and q90 were checked to be identical before and after.")
        st.markdown("**Scenario as read** (" + ("language model" if source == "llm" else "built-in rules") + "):")
        st.code(json.dumps(answer.interpretation.raw, indent=2, default=str), language="json")
        if answer.sent_to_llm:
            st.markdown(f"**Sent to the language model for this answer** ({len(answer.sent_to_llm)} request(s); "
                        "no forecasts, sales, stock or order numbers):")
            for i, item in enumerate(answer.sent_to_llm, 1):
                st.code(f"[{i}] SYSTEM:\n{item['system']}\n\nUSER:\n{item['user']}", language="text")
        if answer.rejected_explanation:
            st.markdown("**Explanation written by the language model but rejected by the checks** "
                        "(placeholders such as {order_after} are where Python inserts the numbers):")
            st.code(answer.rejected_explanation, language="text")


def render(orders, title="Ask a What-If question", key="askwi"):
    """Draw the panel for one store and date. `orders`: saved T19 rows of that store and date."""
    llm, llm_error = current_llm()
    llm_name = getattr(llm, "name", "none")

    st.subheader(title)
    st.caption("Ask in plain English how a different stock or ordering basis would change the recommended orders. "
               "Forecasts stay fixed. Results are simulated with the demonstration policy.")
    if llm is None:
        st.caption(":material/smart_toy: Language model: off, using the built-in rules."
                   + (f" ({llm_error})" if llm_error else ""))
    else:
        st.caption(f":material/smart_toy: Language model: {llm_name}")
        if llm_name.startswith(("groq:", "api:")):
            # external service: say what leaves the machine (Raghad, PR #52 review 2)
            st.caption(":material/cloud_upload: This uses an external service. Your question, and the product-group "
                       "names and item numbers of this store and date, are sent to it; no forecasts, stock, orders "
                       "or sales. Every request is shown under Technical details. Choose 'No language model' on the "
                       "start page to keep everything on this computer.")

    question_key = f"{key}_question"
    st.session_state.setdefault(question_key, "")

    def use_example(text):
        st.session_state[question_key] = text

    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        col.button(example, key=f"{key}_ex_{EXAMPLES.index(example)}", on_click=use_example, args=(example,),
                   width="stretch")

    with st.form(f"{key}_form", border=False):
        question = st.text_input("Your question", key=question_key, max_chars=500,
                                 placeholder="e.g. What if I set the stock of item 103665 to 20?")
        submitted = st.form_submit_button("Simulate", icon=":material/play_arrow:", type="primary")

    if submitted and question.strip():
        with st.spinner("Simulating..."):
            st.session_state[f"{key}_answer"] = ask(question, orders, llm)
    answer = st.session_state.get(f"{key}_answer")
    if answer is not None:
        show_answer(answer, llm_name, orders, llm, key)
