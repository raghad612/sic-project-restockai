"""One entry point: ask(question, orders, llm) -> Answer.

orders: the saved T19 orders of ONE store and ONE date (12 OUTPUT_COLUMNS), never modified.
llm:    None (rules + template) or a backend from src.whatif.llm.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.decision import FORECAST_COLUMNS, recommend_orders
from src.whatif.engine import Simulation, WhatIfError, run_scenario
from src.whatif.interpret import interpret
from src.whatif.narrate import explain
from src.whatif.schema import Interpretation, describe, validate_raw, with_item


@dataclass
class Answer:
    status: str                              # ok | clarify | unsupported | error
    message: str = ""                        # question / reason / error (when not ok)
    understood: str = ""                     # plain sentence of what was simulated
    interpretation: Interpretation | None = None
    simulation: Simulation | None = None
    explanation: str = ""
    explanation_source: str = ""             # template | llm
    notes: list = field(default_factory=list)   # warnings and LLM fallback notes
    rejected_explanation: str | None = None   # LLM explanation text that failed the checks
    sent_to_llm: list = field(default_factory=list)   # exactly what was sent to the LLM for this answer


def sent_since(llm, start):
    return list(getattr(llm, "sent", [])[start:]) if llm is not None else []


def ask(question, orders, llm=None):
    """Never raises for user input or a missing/broken LLM; problems come back as status + message."""
    start = len(getattr(llm, "sent", [])) if llm is not None else 0
    answer = finish(interpret(question, orders, llm), orders, llm)
    answer.sent_to_llm = sent_since(llm, start)
    return answer


def ask_for_item(previous, item_nbr, orders, llm=None):
    """Answer a 'which item?' clarification: rerun the same scenario for the picked item.
    previous: the Interpretation that asked the question (it has .raw and .choices)."""
    if previous is None or previous.raw is None or int(item_nbr) not in previous.choices:
        return Answer("clarify", "Please pick one of the listed items.")
    result = validate_raw(with_item(previous.raw, item_nbr), orders, source=previous.source)
    result.warnings = list(previous.warnings) + result.warnings
    start = len(getattr(llm, "sent", [])) if llm is not None else 0
    answer = finish(result, orders, llm)
    answer.sent_to_llm = sent_since(llm, start)
    return answer


def finish(interpretation, orders, llm):
    snapshot = orders.copy(deep=True)
    notes = list(interpretation.warnings)
    if interpretation.llm_error:
        notes.append(f"LLM not used for understanding the question ({interpretation.llm_error}); "
                     "the rule-based parser was used.")
    if interpretation.status != "ok":
        return Answer(interpretation.status, interpretation.message, interpretation=interpretation, notes=notes)

    try:
        simulation = run_scenario(orders, interpretation.scenario)
    except WhatIfError as exc:
        return Answer("error", str(exc), interpretation=interpretation, notes=notes)

    text, source, note, rejected = explain(simulation, llm)
    if note:
        notes.append(note)
    # the caller's table must be untouched
    pd.testing.assert_frame_equal(orders, snapshot)
    return Answer("ok", "", describe(interpretation.scenario, orders), interpretation, simulation,
                  text, source, notes, rejected)


# ---------------------------------------------------------------------------
# sample data for the standalone demo and tests (NOT model output)
# ---------------------------------------------------------------------------

SAMPLE_FAMILIES = ["EGGS", "DAIRY", "BREAD/BAKERY", "PRODUCE", "BEVERAGES", "GROCERY I", "CLEANING",
                   "POULTRY", "FROZEN FOODS"]
SAMPLE_PERISHABLE = {"EGGS", "DAIRY", "BREAD/BAKERY", "PRODUCE", "POULTRY"}


def make_sample_orders(seed=7, n_days=3, stores=(11, 24)):
    """SAMPLE: artificial forecasts with the real schema, turned into orders by the real
    recommend_orders with DEMO zero stock. Two items per family (EGGS has one), so both the
    'single product' and 'which item?' paths can be shown."""
    rng = np.random.default_rng(seed)
    items = []
    for f_index, fam in enumerate(SAMPLE_FAMILIES):
        count = 1 if fam == "EGGS" else 2
        items += [(fam, 100000 + 100 * f_index + k) for k in range(count)]
    rows = []
    for d in pd.date_range("2017-07-24", periods=n_days):
        for s in stores:
            for fam, item in items:
                q50 = float(np.round(rng.gamma(2.0, 8.0), 2))
                q10 = float(np.round(q50 * rng.uniform(0.3, 0.8), 2))
                q90 = float(np.round(q50 * rng.uniform(1.2, 2.0), 2))
                rows.append((d, s, item, fam, int(fam in SAMPLE_PERISHABLE), q10, q50, q90))
    fc = pd.DataFrame(rows, columns=FORECAST_COLUMNS)
    fc["store_nbr"] = fc["store_nbr"].astype("int8")
    fc["item_nbr"] = fc["item_nbr"].astype("int32")
    fc["perishable"] = fc["perishable"].astype("int8")
    fc["family"] = fc["family"].astype("category")
    return recommend_orders(fc, {"perishable": "q50", "nonperishable": "q90"}, stock_mode="demo_zero")
