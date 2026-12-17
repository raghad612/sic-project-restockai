"""Small labelled question set to check how well a parser (LLM or rules) understands questions.

Uses the SAMPLE orders (store 11, first date) so the expected answers are fixed.
    from src.whatif.check_llm import run_check
    run_check(llm=None)          # rules only
    run_check(llm=my_llm)        # an LLM backend
Each row: the question, the expected status, what was understood, whether it matched, who read it
(rules or llm) and whether an LLM answer was rejected. Rules go first, so the LLM is only asked
about questions the rules cannot read.
"""
import pandas as pd

from src.whatif.simulator import ask, make_sample_orders

# (question, expected status, expected "understood" text or None)
CASES = [
    ("What if I increase my current stock of eggs from 10 to 30 units?", "ok",
     "Set stock of item 100000 (EGGS) to 30."),
    ("What if I start tomorrow with zero stock?", "ok", "Set stock of every product to 0."),
    ("What if I change the inventory policy?", "clarify", None),
    ("How would my recommended order change if I had 20 units available?", "clarify", None),
    ("What if item 100100 had 20 units available?", "clarify", None),   # set 20 or add 20? (review 2)
    ("What if item 100100 already had 20 units available?", "ok", "Set stock of item 100100 (DAIRY) to 20."),
    ("What if I had 20 units of dairy?", "clarify", None),
    ("Use the high demand estimate for perishable products", "ok",
     "Order perishable products against the high demand estimate."),
    ("What if non-perishable products use the expected estimate?", "ok",
     "Order other (non-perishable) products against the expected demand estimate."),
    ("add 5 units of eggs", "ok", "Add 5 to the stock of item 100000 (EGGS)."),
    ("What if I had 5 more eggs", "ok", "Add 5 to the stock of item 100000 (EGGS)."),
    ("what if bread/bakery has zero stock", "ok", "Set stock of all 2 products in BREAD/BAKERY to 0."),
    ("switch from expected to high for perishables", "ok",
     "Order perishable products against the high demand estimate."),
    ("What if milk is 20% cheaper?", "unsupported", None),
    ("What if demand for bread doubles?", "unsupported", None),
    ("What if I run a promotion on beverages?", "unsupported", None),
    ("hello", "clarify", None),
    # free-form questions from the Colab check on Dec 15
    ("Suppose I already have thirty eggs on the shelf, what should I order?", "ok",
     "Set stock of item 100000 (EGGS) to 30."),
    ("Could perishables be ordered more cautiously, using the lower estimate?", "ok",
     "Order perishable products against the low demand estimate."),
    ("What happens if I lose 2 units of item 100100?", "clarify", None),
    ("I'd rather be careful with fresh goods, go with the lower forecast for them", "ok",
     "Order perishable products against the low demand estimate."),
    ("Imagine the egg shelf were already stocked with a couple dozen, what then?", "clarify", None),
    ("What if I lower the forecast for bread?", "unsupported", None),
    # policy scope (Raghad, PR #52 review 2): "all" alone does not mean both groups
    ("Use the high estimate for all perishable products", "ok",
     "Order perishable products against the high demand estimate."),
    ("Use the high estimate for all products", "ok",
     "Order perishable products against the high demand estimate; "
     "order other (non-perishable) products against the high demand estimate."),
    ("Use the high estimate", "clarify", None),
]


def sample_slice():
    orders = make_sample_orders()
    first = orders["date"].min()
    return orders[(orders["date"] == first) & (orders["store_nbr"] == 11)].reset_index(drop=True)


def run_check(llm=None, orders=None, pause=0.0):
    """pause: seconds to wait between questions, to stay under a hosted API's per-minute limit."""
    import time
    orders = sample_slice() if orders is None else orders
    rows = []
    for number, (question, want_status, want_text) in enumerate(CASES):
        if pause and number:
            time.sleep(pause)
        answer = ask(question, orders, llm)
        source = answer.interpretation.source if answer.interpretation else "-"
        matched = answer.status == want_status and (want_text is None or answer.understood == want_text)
        rows.append({"question": question, "expected": want_status, "got": answer.status,
                     "understood": answer.understood or answer.message[:80], "match": matched,
                     "read_by": source,
                     "llm_fallback": bool(answer.interpretation and answer.interpretation.llm_error),
                     "explained_by": answer.explanation_source or "-"})
    return pd.DataFrame(rows)


def summary(result):
    """One line for the report: matches, how often the LLM read the question and wrote the explanation."""
    explained = result[result["explained_by"] != "-"]
    return (f"matched {int(result['match'].sum())} of {len(result)}; "
            f"read by LLM {int((result['read_by'] == 'llm').sum())} of {len(result)}; "
            f"explanation written by LLM {int((explained['explained_by'] == 'llm').sum())} of {len(explained)}")


if __name__ == "__main__":
    result = run_check()
    pd.set_option("display.width", 200, "display.max_colwidth", 70)
    print(result)
    print("\n" + summary(result))
