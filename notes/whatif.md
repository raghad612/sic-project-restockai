# What-If Scenario Simulator (Level 1, inventory only): draft for review

Branch `nour/whatif-llm`, made from `main` at f9d6137. **Not merged.** Not reviewed by the team yet.

## What it does
A manager types a question ("What if I increase my current stock of eggs from 10 to 30 units?"). The system:
1. **Understands** it: a free open-weight LLM (or, with no LLM, built-in rules) fills a fixed JSON schema.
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
- `python -m pytest tests/ -q`: 135 passed on this branch (79 existing T19 + 56 new). Also run on a copy of `zahraa/t20-app` with these files added: T20 tests, T19 tests and the new tests all pass together.

## Files
| File | Purpose |
|---|---|
| `src/whatif/schema.py` | JSON schema, `validate_raw()` (all checks), plain-English description |
| `src/whatif/rules.py` | Rule-based parser (fallback, and default with no LLM) |
| `src/whatif/llm.py` | Free backends: Ollama (local) or Hugging Face transformers (Colab); JSON extraction |
| `src/whatif/interpret.py` | Prompt, few-shot examples, grounding check, LLM → rules fallback |
| `src/whatif/engine.py` | Runs original + simulated through `recommend_orders`, safety checks, comparison |
| `src/whatif/narrate.py` | Template explanation, optional LLM rewording + validator |
| `src/whatif/simulator.py` | `ask()`, `ask_for_item()`, SAMPLE data |
| `src/whatif/page.py` | Streamlit panel `render(orders)` |
| `src/whatif/demo_app.py` | Standalone demo app (no T20 needed) |
| `src/whatif/check_llm.py` | 16 labelled questions to compare rules vs an LLM |
| `tests/test_whatif.py` | 56 tests, no network, fake LLMs |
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
- **Grounding:** every number and item number in the LLM answer must appear in the question (0 allowed for "no stock"). Otherwise the LLM answer is rejected and the rules answer.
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
- A 1.5B model can misread questions; grounding + validation + fallback limit the damage, but wrong-but-valid readings are possible, so the "Understood as" line is always shown.

## Results (fill in after notebook 11)
- Rules: 16 of 16 labelled questions matched (SAMPLE data).
- LLM (model, GPU): _ of 16 matched; LLM answer used _ times; fallback _ times.
