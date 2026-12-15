"""Start page: the user chooses the data and the optional Ask What-If assistant, then opens the app.

It replaces typing `set RESTOCK_...=...` in the terminal before `streamlit run`. Values already set in the
environment (or in Streamlit secrets) are used as defaults, so the old way still works.
The API key is never shown, never saved to a file and never written to the repository.
"""
import hashlib
import os
import re
import tempfile

import streamlit as st

from app import logic, ui

PAGE_ENV = "RESTOCK_WHATIF_PAGE"
BACKEND_ENV = "RESTOCK_WHATIF_LLM"
MODEL_ENV = "RESTOCK_WHATIF_MODEL"
KEY_ENV = "GROQ_API_KEY"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"

BACKENDS = {
    "groq": "Groq (online, free API key)",
    "none": "No language model (built-in rules only)",
    "ollama": "Ollama (local model on this computer)",
}
DATA_CHOICES = ["Saved forecast table", "STUB sample data (artificial)"]


def clean_path(text):
    """Remove spaces and quotes around a pasted path ("C:\\...\\file.parquet" -> C:\\...\\file.parquet)."""
    return (text or "").strip().strip('"').strip("'").strip()


def save_upload(uploaded):
    """Write a browsed (uploaded) .parquet file to the computer's temporary folder, outside the Git repository,
    and return its path. The name includes a hash of the content, so a different file gets a different path
    (and the app's cache never mixes two files)."""
    data = uploaded.getvalue()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(uploaded.name))[0])[:60] or "orders"
    path = os.path.join(tempfile.gettempdir(), f"restockai_{stem}_{hashlib.sha1(data).hexdigest()[:12]}.parquet")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data)
    return path


def whatif_installed():
    """True if the optional Ask What-If module (src/whatif) can be imported."""
    try:
        from src.whatif import page  # noqa: F401
        return True
    except Exception:
        return False


def config_from_env():
    """The old behaviour: read everything from environment variables (used when the start page is skipped)."""
    return {"path": logic.orders_source(),
            "ask_whatif": os.environ.get(PAGE_ENV, "").strip() == "1"}


def check_table(path):
    """Return an error text if the table cannot be used, otherwise None (reads only date and store)."""
    if not path:
        return "Browse to the saved forecast table (or type its path), or choose sample data."
    if not os.path.isfile(path):
        return f"No file was found at {path}."
    if not path.lower().endswith(".parquet"):
        return "The saved forecast table must be a .parquet file."
    try:
        dates, _ = logic.load_choices(path)
    except (OSError, ValueError) as exc:
        return f"The file could not be used: {exc}"
    if not dates:
        return "The saved forecast table has no rows."
    return None


def step(number, title, description):
    st.html(f'<div class="rs-step"><span class="num">{number}</span><div><div class="t">{ui.esc(title)}</div>'
            f'<div class="d">{ui.esc(description)}</div></div></div>')


def render():
    """Draw the start page. When the user presses the button and everything is valid, the settings are saved
    in st.session_state["config"] and the app reruns into the normal pages."""
    st.html('<div class="rs-hero">'
            '<span class="kicker">Demand forecasting &middot; Smart ordering</span>'
            '<h1>Order with confidence.<br><em>ReStock AI</em></h1>'
            '<p>Expected demand for every product, a suggested order for tomorrow, and a planner to test '
            'how stock and ordering strategy change the result.</p>'
            '<div class="feats">'
            f'<span class="feat">{ui.icon("package", 20)}Recommended orders<small>Demand range and suggested quantity per product</small></span>'
            f'<span class="feat">{ui.icon("sliders", 20)}What-if planner<small>Change stock or strategy, see orders recompute</small></span>'
            + (f'<span class="feat">{ui.icon("message", 20)}Ask What-If<small>Ask scenario questions in plain English</small></span>'
               if whatif_installed() else '')
            + '</div></div>')
    ui.notice("warning", "<b>Demo mode.</b> Orders follow a demonstration ordering policy (not optimized or validated). "
                         "The Expected estimate (q50) is a median approximation, not a calibrated median. "
                         "No savings or waste results are measured or claimed.", "flask")

    left, right = st.columns(2, gap="large")
    with left.container(key="rs_card_data"):
        step(1, "Forecast data", "Choose the saved forecast table or the built-in sample.")
        env_path = logic.orders_source()
        choice = st.radio("Data source", DATA_CHOICES, index=0 if env_path else 1, horizontal=True, key="setup_data")
        path = None
        uploaded = None
        if choice == DATA_CHOICES[0]:
            uploaded = st.file_uploader(
                "Saved forecast table (.parquet)", type=["parquet"], key="setup_upload",
                help="Browse to orders_v1.parquet or orders_v1_explained.parquet. "
                     "A copy is kept in your computer's temporary folder, never in the Git repository.")
            if uploaded is None:
                path = clean_path(st.text_input(
                    "Or type the path", value=env_path or "", key="setup_path",
                    placeholder=r"C:\Users\you\Downloads\orders_v1.parquet"))
        else:
            st.caption("STUB sample data is artificial and generated by code. It must not be quoted as results.")

    ask_whatif, backend, model, key = False, "none", "", ""
    with right.container(key="rs_card_ai"):
        step(2, "Ask What-If assistant", "Optional: ask scenario questions in plain English.")
        if not whatif_installed():
            st.caption("Not available in this version. The Ask What-If page appears here once its module "
                       "(src/whatif, PR #52) is part of the project.")
        else:
            ask_whatif = st.toggle("Show the Ask What-If page", key="setup_ask",
                                   value=os.environ.get(PAGE_ENV, "").strip() == "1")
            if ask_whatif:
                env_backend = os.environ.get(BACKEND_ENV, "groq").strip().lower()
                options = list(BACKENDS)
                backend = st.selectbox("Language model", options, format_func=BACKENDS.get, key="setup_backend",
                                       index=options.index(env_backend) if env_backend in options else 0)
                if backend == "groq":
                    model = st.text_input("Groq model", key="setup_model",
                                          value=os.environ.get(MODEL_ENV, "") or DEFAULT_GROQ_MODEL).strip()
                    has_key = bool(os.environ.get(KEY_ENV, "").strip())
                    key = st.text_input(
                        "Groq API key", type="password", key="setup_key",
                        placeholder="A key is already set. Leave empty to keep it." if has_key else "gsk_...",
                        help="Create a free key at console.groq.com. It is kept in memory only while the app runs.").strip()
                elif backend == "ollama":
                    model = st.text_input("Ollama model", key="setup_model",
                                          value=os.environ.get(MODEL_ENV, "") or "qwen2.5:3b-instruct").strip()
                st.caption("The language model only reads the question and words the explanation. "
                           "Every order quantity is calculated by the project's decision layer.")

    pressed = st.button("Open ReStock AI", type="primary", icon=":material/arrow_forward:")
    st.html('<div class="rs-foot">Demonstration build &middot; reads saved forecast outputs only &middot; trains no model</div>')
    if not pressed:
        return

    errors = []
    if choice == DATA_CHOICES[0]:
        if uploaded is not None:
            try:
                path = save_upload(uploaded)
            except OSError as exc:
                path = None
                errors.append(f"The browsed file could not be saved: {exc}")
        problem = check_table(path) if not errors else None
        if problem:
            errors.append(problem)
    if ask_whatif and backend == "groq" and not (key or os.environ.get(KEY_ENV, "").strip()):
        errors.append("Enter a Groq API key, or choose 'No language model'.")
    if errors:
        for text in errors:
            ui.notice("danger", ui.esc(text))
        return

    # src/whatif reads its settings from the environment, so they are set here for this running app.
    if ask_whatif:
        os.environ[BACKEND_ENV] = backend
        if model:
            os.environ[MODEL_ENV] = model
        if key:
            os.environ[KEY_ENV] = key
    st.session_state["config"] = {"path": path if choice == DATA_CHOICES[0] else None, "ask_whatif": ask_whatif}
    st.rerun()
