# What-If Scenario Simulator (Level 1, inventory only): draft for review

Branch `nour/whatif-llm`, made from `main` at f9d6137. **Not merged.** Not reviewed by the team yet.

## What it does
A manager types a question ("What if I increase my current stock of eggs from 10 to 30 units?"). The system:
1. **Understands** it: built-in rules read it first; only if they cannot, an optional free open-weight LLM fills the same fixed JSON schema.
2. **Validates** it in Python: product, item, numbers, policy values; asks for clarification or rejects.
3. **Recalculates** with T19 `recommend_orders` (the only source of order quantities).
4. **Compares** original vs simulated recommendation per product.
5. **Explains** what changed: Python template; optional LLM rewording with checked placeholders.

Supported: stock on hand (set / add / remove) for one item, one product group (several items only when set to zero) or all products (zero only); ordering basis (low / expected / high = q10 / q50 / q90) for perishable and/or non-perishable products.
Rejected: prices, discounts, promotions, demand or forecast changes, weather, holidays, retraining.

## Isolation (nothing existing is changed)
- **New files only.** No existing file edited: `src/decision.py`, `src/config.py`, `requirements.txt`, `PROGRESS.md`, `DATA.md`, T20 `app/` and T21 `src/explain.py` are untouched.
- **No T21 dependency.** The simulator has its own explanation module (`src/whatif/narrate.py`), its own LLM code and its own tests. It does not import `src/explain.py`, and T21 does not import it.
- **Read-only use of project code:** `src.decision.recommend_orders` and the column lists, plus `src.evaluate.unit_type`.
- **No writes:** no Drive, model, parquet or config files are written; the orders table passed in is never modified (checked on every call).
- **Failure-safe:** a missing or broken LLM falls back to the rules and template; a bad saved table gives a message, not a crash. The T20 hookup is off by default (see below).
- `python -m pytest tests/ -q`: 142 passed on this branch (79 existing T19 + 63 new), also on Colab. Also run on a copy of `zahraa/t20-app` with these files added: T20 tests, T19 tests and the new tests all pass together.

## Files
| File | Purpose |
|---|---|
| `src/whatif/schema.py` | JSON schema, `validate_raw()` (all checks), plain-English description |
| `src/whatif/rules.py` | Rule-based parser (fallback, and default with no LLM) |
| `src/whatif/llm.py` | Free backends: Ollama (local) or Hugging Face transformers (Colab); JSON extraction |
| `src/whatif/interpret.py` | Rules first, LLM only when the rules ask; prompt, grounding checks |
| `src/whatif/engine.py` | Runs original + simulated through `recommend_orders`, safety checks, comparison |
| `src/whatif/narrate.py` | Template explanation, optional LLM rewording + validator |
| `src/whatif/simulator.py` | `ask()`, `ask_for_item()`, SAMPLE data |
| `src/whatif/page.py` | Streamlit panel `render(orders)` |
| `src/whatif/demo_app.py` | Standalone demo app (no T20 needed) |
| `src/whatif/check_llm.py` | 22 labelled questions to compare rules vs an LLM |
| `tests/test_whatif.py` | 63 tests, no network, fake LLMs (incl. the Colab failure cases) |
| `notebooks/11_whatif_llm_nour.ipynb` | Colab check with Qwen2.5-1.5B-Instruct (outputs cleared, no writes) |
| `requirements-whatif.txt` | Extra packages for this feature only |
| `notes/whatif_t20_integration.patch` | Optional T20 hookup, NOT applied |

## How to run
- Tests: `python -m pytest tests/test_whatif.py -q`
- Demo, rules only: `streamlit run src/whatif/demo_app.py` (SAMPLE data, clearly labelled)
- Demo on real output: set `RESTOCK_ORDERS_PATH` to the local `orders_v1.parquet` first.
- With an LLM (free):
  - Ollama: install Ollama, run `ollama pull qwen2.5:1.5b-instruct`, then set `RESTOCK_WHATIF_LLM=ollama`.
  - Colab: run notebook 11 (`RESTOCK_WHATIF_LLM=transformers`).
  - Change the model with `RESTOCK_WHATIF_MODEL`.

## Safety rules (from the proposal) and how they are enforced
- **LLM never calculates orders:** it only returns the JSON fields; extra keys such as `order_qty` are ignored. Every quantity comes from `recommend_orders` (test: `test_llm_cannot_supply_order_quantities`).
- **Rules first:** the LLM is asked only when the rules would ask a clarification question, and its answer is used only if it gives a valid scenario or a "which item?" list. It can never override a rules answer or turn a question into "unsupported".
- **Grounding:** every number (digits or words), item number, ordering level and product group in the LLM answer must be named in the question (0 allowed for "no stock"); a group may only change if the question names it or all products. Otherwise the LLM answer is rejected.
- **Validation:** finite, ≥ 0 and ≤ 100,000; the item must exist for this store/date; the group must exist; one value is never copied to several items (asks "which item?" and offers a picker); a remove that would make stock negative is not clipped but asked about; the stated current stock is compared with the saved stock and a note is shown.
- **Forecasts unchanged:** q10/q50/q90 checked identical in the saved, original and simulated tables.
- **Reproducible original:** the original is recomputed with `recommend_orders` and must equal the saved `order_qty`, otherwise the comparison is refused.
- **Explanation:** the LLM may only reword; the same placeholders, no own digits, banned claim words (savings, waste, cost, profit, guarantee...) and a length limit are checked, otherwise the template is used. Every explanation ends with "Simulated ... not a measured result".

## Optional T20 hookup (for Fatima and Zahraa to decide)
`notes/whatif_t20_integration.patch` adds a third page "Ask What-If" to `app/streamlit_app.py` (22 lines). It is shown only when `RESTOCK_WHATIF_PAGE=1`; if `src/whatif` is missing or fails to import, the page is hidden; if it fails while running, an error box is shown and the other pages keep working. Tested on a copy of `zahraa/t20-app`: app starts with the flag on and off, the page renders and simulates, all tests pass. Apply only after T20 is merged: `git apply notes/whatif_t20_integration.patch`.

## Limitations
- DEMO policy, DEMO zero stock and DEMO rounding from T19 apply to every simulated result.
- No real stock data: with zero saved stock, "zero stock" scenarios change nothing (the app says so).
- The data has item numbers and product groups, not product names: "eggs" maps to the group EGGS; with several EGGS items the user picks the item.
- The rule parser understands common phrasings only; unusual wording becomes a clarification question.
- The real LLM was not run in the build environment (no model download there): LLM handling is tested with fake LLMs; notebook 11 runs the real model on Colab.
- A 1.5B model misreads many questions (see Results). With rules first and grounding, a fake LLM that always invents a scenario changes none of the 22 labelled answers, but an unusual question that only the LLM reads could still be misread, so the "Understood as" line is always shown.

## Results (Colab, Dec 15, Tesla T4, Qwen/Qwen2.5-1.5B-Instruct)
**Run 1 (commit 8b70dac: LLM first, numbers-only grounding).**
- Rules alone: 16 of 16 labelled questions matched (SAMPLE data).
- LLM first: 9 of 16 matched (LLM answer used 14 times, rejected twice).
- Worst miss: "What if I change the inventory policy?" → the LLM invented a policy (expected / high) and it was simulated instead of asking.
- Other misses:
  - "switch … for perishables" also changed non-perishable products;
  - "unsupported" was returned for valid or unclear questions ("5 more eggs", "20 units of dairy", "hello");
  - "demand for bread doubles" was asked about instead of rejected.
- "thirty eggs" was rejected by the grounding check (the number was written as a word).
- One LLM rewording was rejected for a banned word ("always") and the template was used, as designed.

**Change (commit 2):** rules first, LLM only when the rules ask; ordering levels and product groups grounded as well as numbers; number words read ("thirty" → 30, "a dozen" → 12, vague amounts like "a couple dozen" are asked about); "fresh goods" read as perishable; "the lower forecast" read as an ordering level (only "lower the forecast" is a forecast change). Six free-form questions added to the labelled set.
- Rules alone: 22 of 22.
- A fake LLM that always answers with an invented policy, an invented stock change, "unsupported" or garbage: 22 of 22, LLM answer used 0 times.
- Run 2 on Colab (Dec 15, T4, same model): rules 22 of 22; with LLM 22 of 22. LLM consulted only where the rules asked a question; its answer was used 0 times and rejected 2 times (invented stated_current=10, not in the question). Explanation rewording was rejected each time (missing placeholder {selected_after}, banned word "always"); the template was used.

**Run 3: real T19 output (Colab, Dec 15, rules only, read-only).** `orders_v1.parquet`: 374,738 rows, 12 stores, 148 dates.
- All 1,776 store/date slices reproduce the saved `order_qty` exactly through the simulator (failed: 0, 74 s).
- Store 11, 2017-07-31 (201 products, 14 groups): "eggs from 10 to 30" asks which of the 3 EGGS items (208384, 557256, 1167614); "item 208384 had 30 units" → order drops to 0 (expected 3.9); high estimate for perishables changes 74 products (count 596 → 1,189 units, kg 1,507.5 → 2,434.2); expected estimate for non-perishables changes 127 products (count 7,250 → 3,802 units); "milk 20% cheaper" → unsupported.