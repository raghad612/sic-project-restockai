# What-If Scenario Simulator (Level 1, inventory only): draft for review

Branch `nour/whatif-llm`, made from `main` at f9d6137. PR #52, Issue #55 (T22: What-If safeguards and final integration). **Not merged.** Reviewed by Raghad twice (Dec 15, Dec 16); both reviews are addressed below.

**Default configuration (Raghad, review 2):** rules only, no language model, no external API. The rules read every question and the template writes every explanation, on real data or STUB. A language model is optional: it is consulted only when the rules cannot read a question, and for the wording of the explanation. Groq is an optional external service; when it is used, the page says what is sent.

## What it does
A manager types a question ("What if I increase my current stock of eggs from 10 to 30 units?"). The system:
1. **Understands** it: the built-in rules read the question first. Only when they cannot (they would ask a clarification question) and an LLM is configured, the LLM fills a fixed JSON schema (GenAI). If the two give different valid readings, the app asks the user.
2. **Validates** it in Python: product, item, numbers, policy values; asks for clarification or rejects.
3. **Recalculates** with T19 `recommend_orders` (the only source of order quantities).
4. **Compares** original vs simulated recommendation per product.
5. **Explains** what changed: with an LLM configured, the LLM writes the explanation from a fact template (GenAI); Python inserts every number and checks the text. Without an LLM, or if the text fails a check: the template.

Supported: stock on hand (set / add / remove) for one item, one product group (several items only when set to zero) or all products (zero only); ordering basis (low / expected / high = q10 / q50 / q90) for perishable products, other (non-perishable) products, or both. "All" or "every" alone does not mean both groups: "the high estimate for all perishable products" changes perishables only; both groups need "all products", "every product", "everything", "the whole store", "both groups" or both group names. "Use the high estimate" with no group asks which products.
Rejected: prices, discounts, promotions, demand or forecast changes, weather, holidays, retraining.

## Isolation (nothing existing is changed)
- **New files only**, plus the required entry at the top of `PROGRESS.md` and one line in `.gitignore` (`.streamlit/secrets.toml`, so an API key can never be committed). Untouched: `src/decision.py`, `src/config.py`, `requirements.txt`, `DATA.md` (no shared data file created), `README.md`, `CONTRIBUTING.md`, T20 `app/` and T21 `src/explain.py`.
- **No T21 dependency.** The simulator has its own explanation module (`src/whatif/narrate.py`), its own LLM code and its own tests. It does not import `src/explain.py`, and T21 does not import it.
- **Read-only use of project code:** `src.decision.recommend_orders` and the column lists, plus `src.evaluate.unit_type`.
- **No writes:** no Drive, model, parquet or config files are written; the orders table passed in is never modified (checked on every call).
- **Failure-safe:** a missing, unreachable or broken LLM falls back to the rules and template with a note on screen (tested with no Ollama server and with transformers not installed); a bad saved table gives a message, not a crash. The T20 page is hidden unless the start-page toggle is on (see "T20 integration").
- `python -m pytest tests/ -q`: **204 passed on this branch** (79 existing T19 + 125 new). The branch includes `main` up to 060d4fc (PROGRESS.md merged, both entries kept). Integration test (throwaway branch, not pushed: this branch + `t20` a6a0d82 + `t21`): 247 passed on Dec 16 before review 2, **277 passed after review 2** (incl. the set-or-add follow-up); conflicts only in PROGRESS.md / DATA.md (keep both).

## Files
| File | Purpose |
|---|---|
| `src/whatif/schema.py` | JSON schema, `validate_raw()` (all checks), plain-English description |
| `src/whatif/rules.py` | Rule-based parser (safety net); the 33 Favorita families and the everyday-word list |
| `src/whatif/llm.py` | Free backends: Groq / OpenAI-compatible API (optional), Ollama, transformers (Colab, optional 4-bit); records what is sent; JSON extraction |
| `src/whatif/interpret.py` | Rules-first reading (default), LLM only when the rules cannot; optional LLM-first mode; prompt, grounding checks |
| `src/whatif/engine.py` | Runs original + simulated through `recommend_orders`, safety checks, comparison |
| `src/whatif/narrate.py` | LLM-written explanation from a fact template + validator; template fallback |
| `src/whatif/simulator.py` | `ask()`, `ask_for_item()`, SAMPLE data |
| `src/whatif/page.py` | Streamlit panel `render(orders)`; shows the external-service notice when Groq is used |
| `src/whatif/demo_app.py` | Standalone demo app (no T20 needed) |
| `src/whatif/check_llm.py` | 26 labelled questions to compare rules vs an LLM (22 until review 2) |
| `tests/test_whatif.py` | 125 tests, no network, fake LLMs (incl. the Colab failure cases, both modes, policy scope) |
| `notebooks/12_whatif_llm_nour.ipynb` | Colab: rules vs LLM-first, family-list check, real data, the app with the LLM via a public link, Groq vs rules (outputs cleared, no writes). Renamed from 11 (notebook 11 is T14). |
| `requirements-whatif.txt` | Extra packages for this feature only |

## How to run
- Tests: `python -m pytest tests/test_whatif.py -q`
- Demo, rules only: `streamlit run src/whatif/demo_app.py` (SAMPLE data, clearly labelled)
- Demo on real output: set `RESTOCK_ORDERS_PATH` to the local `orders_v1.parquet` first.
- With an LLM (free):
  - Colab (recommended, T4 GPU): notebook 12. Section 7 starts the app with the LLM and prints a temporary public link for the demo.
  - Ollama on a laptop: install Ollama, run `ollama pull qwen2.5:3b-instruct`, then set `RESTOCK_WHATIF_LLM=ollama`.
  - Settings: `RESTOCK_WHATIF_MODEL` (default `Qwen/Qwen2.5-3B-Instruct`), `RESTOCK_WHATIF_4BIT=1` (e.g. for the 7B model), `RESTOCK_WHATIF_MODE=rules_first` (default) or `llm_first` (the LLM reads every question; for comparison runs).
- Groq (optional external service, free tier; not part of the default demo). It sends the question and the product-group names and item numbers of the selected store/date to Groq; the page says so while Groq is on. In the app's Streamlit secrets (`.streamlit/secrets.toml` locally, which Git ignores, or the Secrets box on Streamlit Community Cloud):
  ```toml
  RESTOCK_WHATIF_LLM = "groq"
  GROQ_API_KEY = "gsk_..."              # never in the repository
  RESTOCK_WHATIF_MODEL = "openai/gpt-oss-20b"   # check the free models in the Groq console
  ```
  If the key is missing or wrong, the free limit is reached (HTTP 429) or the API is down, the app answers with the rules and says why. Identical requests are cached, so repeating a question while recording does not spend requests. Notebook 12 section 8 runs the 22-question check with Groq (about 30-40 requests) and prints what is sent.
- Without any LLM (no GPU, no key; the default) the rules answer every question and the template writes every explanation: GenAI is then off, and the page says so.

## Safety rules (from the proposal) and how they are enforced
- **LLM never calculates orders:** it only returns the JSON fields; extra keys such as `order_qty` are ignored. Every quantity comes from `recommend_orders` (test: `test_llm_cannot_supply_order_quantities`).
- **Rules first (default, Raghad review 2):** the rules read every question; a valid or unsupported reading is final. The LLM is asked only when the rules would ask a clarification question, and its reading is used only if it passes grounding and validation. **Two different valid readings are never resolved silently.** (a) Set or add: "What if I had 12 eggs in stock?" can mean "the stock is 12" or "12 more". The rules mark such wording and, after the product checks (and after the "which item?" pick), ask "Do you mean the stock becomes 12 (set to 12), or 12 more than now (add 12)?". This holds with and without an LLM and in both modes; the LLM is never asked to choose. Clear wording is not asked: "set the stock to 12", "from 10 to 12", "already had 12", "only have 12 left", "add 12", "12 more", zero stock. Tests: `test_had_12_eggs_asks_set_or_add_without_llm`, `test_had_12_eggs_llm_cannot_pick_set_or_add` (rules_first and llm_first, LLM answering set or add), `test_clear_stock_wording_is_not_asked`, `test_set_or_add_is_asked_after_the_item_is_picked`. (b) If the rules and the LLM read two different valid scenarios, the app shows both and asks (test `test_llm_first_disagreement_asks_the_user`). A price, promotion or forecast question is never simulated. `RESTOCK_WHATIF_MODE=llm_first` lets the LLM read every question (used for the Colab/Groq comparison runs) with the same checks and the same "ask on disagreement" rule.
- **Grounding:** every number (digits or words), item number, ordering level and product group in the LLM answer must be named in the question (0 allowed for "no stock"); a group may only change if the question names it, or names the whole store ("all products", "everything", ...); "all perishable products" allows perishables only, and a question that names no group allows none. Otherwise the LLM answer is rejected.
- **Product-group words (Raghad, PR #52):** words are matched against all 33 Favorita families, not only the ones in the current slice. A word that fits one family is used ("milk" → DAIRY, shown as a note); a word that fits several asks which one and never picks: "grocery" (GROCERY I / II), "cleaner", "detergent" (CLEANING / HOME CARE), "soap" (+ PERSONAL CARE), "cheese" (DAIRY / DELI), "drink" (BEVERAGES / LIQUOR,WINE,BEER), "shampoo" (PERSONAL CARE / BEAUTY). Naming two groups also asks. A family that exists in Favorita but not in this store/date is named in the answer, never swapped for another. The LLM may not resolve an ambiguous word either (its reading is rejected and the app asks).
- **What is sent to an LLM provider (shown on the page while Groq is on):** for reading a question, the prompt rules and fixed examples, the question, and the product-group names with their item numbers for this store/date; for the explanation, the fact template with placeholders (e.g. `{order_after}`) and the instructions. No forecasts, sales, stock or order quantities are sent (test `test_only_question_and_names_are_sent`). Technical details on the page shows every request in full.
- **Validation:** finite, ≥ 0 and ≤ 100,000; the item must exist for this store/date; the group must exist; one value is never copied to several items (asks "which item?" and offers a picker); a remove that would make stock negative is not clipped but asked about; the stated current stock is compared with the saved stock and a note is shown.
- **Forecasts unchanged:** q10/q50/q90 checked identical in the saved, original and simulated tables.
- **Reproducible original:** the original is recomputed with `recommend_orders` and must equal the saved `order_qty`, otherwise the comparison is refused.
- **Explanation:** the LLM writes it from the fact template. Required: the key placeholders (item, original order, new order; for several products any 2 of the given counts), no unknown placeholders, no own digits, no banned claim words (savings, waste, cost, profit, guarantee...), direction words about the order that match the real change (no "the order rises" for a drop), at most 90 words. Otherwise the template is used. Every explanation ends with "Simulated ... not a measured result".

## T20 integration (Zahraa's hookup, `zahraa/t20-app`)
The earlier patch file (`notes/whatif_t20_integration.patch`) is removed: T20 now has its own hookup, tested on Dec 16.
- The T20 start page has an "Ask What-If" toggle. When it is on, `app/streamlit_app.py` shows a third page "Ask What-If", which loads `src.whatif.page.render` with the selected store/date of the real orders table. If `src/whatif` is missing or fails to import, the page is hidden; if it fails while running, an error box is shown and the other pages keep working.
- On the same start page the user picks the language model: none (rules only), Groq (key field, kept only in the running session, never saved) or Ollama. **Recommended default for the demo: none (rules only).** At commit a6a0d82 the backend list preselects Groq when the toggle is on; suggested change for Zahraa: preselect "none".
- The What-If page reads the saved orders only; it writes nothing and does not change the Recommended Orders page.
- T21 in the app: on the Recommended Orders page, T20 writes its own fixed sentence from the T19 values (`app/present.py` `explain()`), and, when the loaded table has the optional T21 `explanation` column (`orders_v1_explained.parquet`), shows it as "Saved note". The T21 text is read from the file, not generated at runtime; there is no live LLM rewording there (Raghad review 2: only 2 of 20 LLM rewrites passed the manual review). The What-If page has its own explanation code (`src/whatif/narrate.py`) and does not import `src/explain.py`.

## Limitations
- DEMO policy, DEMO zero stock and DEMO rounding from T19 apply to every simulated result.
- No real stock data: with zero saved stock, "zero stock" scenarios change nothing (the app says so).
- The data has item numbers and product groups, not product names: "eggs" maps to the group EGGS; with several EGGS items the user picks the item.
- The rule parser understands common phrasings only; unusual wording becomes a clarification question.
- The default demo runs rules only. GenAI needs Groq (external, free tier, key), a GPU (Colab) or a laptop with Ollama.
- Rules first means the LLM only helps with questions the rules cannot read, so in the default mode the LLM reads few questions (on the 26 labelled questions, only the clarification questions reach it). A wrong but grounded and valid LLM reading of such a question can still be used; it is shown in the "Understood as" line. Four kinds of bad fake LLM change none of the 26 labelled answers in either mode.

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

**Change (commit 5): LLM-first (GenAI primary).** Every question goes to the LLM, with the rules as backstop (see Safety rules); the LLM writes the explanation with only the key placeholders required plus a direction check; default model Qwen2.5-3B-Instruct (7B in 4-bit optional); more few-shot examples for the Run 1 failures; notebook 12 measures how often the LLM read the question and wrote the explanation, runs on real data and can start the app with the LLM.
- Tests: 152 pass. Rules only: 22 of 22. Four bad fake LLMs (invented policy, invented stock change, "unsupported", garbage), LLM-first: 22 of 22 each.
- **Run 4 on Colab (Dec 15, T4, Qwen/Qwen2.5-3B-Instruct, LLM-first, commit 0134091):**
  - Rules only: 22 of 22. LLM-first: **22 of 22; question read by the LLM 13 of 22; explanation written by the LLM 3 of 12.**
  - The LLM read all valid stock and policy questions, including free wording ("Suppose a delivery just came in and item 100101 now has 15 on the shelf", "Could fresh products be ordered against the high estimate instead?").
  - The rules answered the unclear and unsupported ones (prices, promotions, forecast changes, "hello"); the LLM never ran a scenario for them.
  - Grounding blocked one invented value ("a couple dozen" → amount 20 not in the question); the app asked instead.
  - Real data (store 11, 2017-07-31): the LLM read "item 208384 already has thirty units on the shelf" and wrote the explanation; "eggs from 10 to 30" asked which of the 3 EGGS items.
  - Example LLM explanation: "The stock of 100101 has increased from 0 to 15, so we need to order less to meet the demand forecast. Previously, the suggested order was 9 units, but now it drops to 0 units, as the current stock covers the estimate better." (all numbers inserted by Python).
  - Multi-product explanations were rejected (missing {n_changed}); the template was used.

**Change (commit 6):** multi-product explanations need any 2 of the given numbers instead of two fixed ones, plus a direction check when every changed order goes the same way. Tests: 154 pass.
- **Run 5 on Colab (Dec 15, T4, Qwen/Qwen2.5-3B-Instruct, LLM-first, commit 5470362):** 22 of 22; question read by the LLM 13 of 22; **explanation written by the LLM 4 of 12** (now including a multi-product one). One multi-product explanation was rejected by the direction check (it said orders go down; all went up) and the template was used. Real data: same as Run 4.
- **App with the LLM (notebook section 7):** the demo app started on the Colab T4 with the real orders and a temporary public link (Cloudflare quick tunnel). The first version of the cell waited forever for the link; it now prints each step and stops after 60 seconds.

**Change (review by Raghad, PR #52):** notebook renamed to `12_whatif_llm_nour.ipynb`; product words matched against the 33 Favorita families with clarification for ambiguous words; optional Groq / OpenAI-compatible backend (key in Streamlit secrets, `.gitignore` line, rules fallback on any error, cache, request count, and the full request text visible); `main` merged into the branch (PROGRESS.md: both entries kept). Tests: 172 pass. Family-list check (notebook 12 section 2b, Colab, Dec 15): `items_v1.parquet` has 33 families, the simulator has the same 33 (none missing, none extra); `orders_v1` uses 15 of them, all in the list.

**Groq run 1 (notebook 12 section 8, Dec 15, `openai/gpt-oss-20b`):** every request was refused with HTTP 403 "error code: 1010": Groq is behind Cloudflare, which blocks Python's default "Python-urllib" User-Agent; the same request with a named User-Agent returned 200. The app fell back to the rules as designed (22 of 22, 32 requests). Fixed: requests now send `User-Agent: restockai-whatif/1.0`, and an HTTP error now includes the provider's short error text. 
**Groq run 2 (after the fix, Dec 15):** 22 of 22; question read by the LLM 4 of 22; explanation written by the LLM 3 of 12; 30 requests. Groq answered the first questions, then the free per-minute limit was reached and the rest fell back to the rules (the same question a minute later was read by Groq). Fixed: on HTTP 429 the app waits as Groq asks (Retry-After, at most 30 s) and retries up to 2 times before falling back; the notebook check pauses 10 s between questions. 
**Groq run 3 (Dec 15, `openai/gpt-oss-20b`, LLM-first, 10 s between questions, commit d263789):** **22 of 22; question read by the LLM 12 of 22; explanation written by the LLM 10 of 12; 27 requests, no rate-limit failures.** Groq read every valid stock and policy question except "thirty eggs" (read by the rules; Groq still wrote its explanation). The rules answered the unclear and unsupported questions, by design; Groq never ran a scenario for them. Compared with the local Qwen2.5-3B (Run 5: read 13 of 22, wrote 4 of 12), Groq reads about as many questions and writes far more explanations, without a GPU, so it can run behind a free hosted app.

**Integration test (Dec 16), local and Colab:** T20 (`zahraa/t20-app`, a6a0d82) + What-If + T21 combined in a throwaway branch (not pushed): all 247 tests pass together; PROGRESS.md and DATA.md conflicts only (keep both). The T20 start page passes the Groq choice and key to the What-If code correctly.
- Local (stand-in Groq server, STUB data): the LLM read a free-form stock question and a policy question and wrote both explanations; a price question was refused even when the stand-in LLM simulated it; "groceries" asked GROCERY I or II.
- Found and fixed: a corrected key was not picked up until restart (connection cached by backend and model only; now also by a hash of the key settings).
- Colab, real `orders_v1_explained.parquet`, Groq `openai/gpt-oss-20b`, store 11, 2017-07-31: "item 208384 already has thirty units" → 4 → 0 (read by the rules, Groq asked to clarify; explanation written by Groq); "fresh products … high estimate" → read by Groq, 74 of 201 products changed, all higher; "eggs from 10 to 30" → asked which of the 3 EGGS items, picked 208384 → read by Groq, explanation by Groq, note that the stated stock 10 differs from the saved 0; "milk 20% cheaper" → not supported; "groceries" → asks GROCERY I or II. Technical details showed what was sent: the prompt, the question and the product-group names with item numbers of the store/date; no forecasts, stock or order quantities.
- Found and fixed: Groq's multi-product explanation ("… {n_up} higher and {n_down} lower orders") was rejected as a wrong direction; a count before "lower orders" is no longer read as a direction claim. Tests: 176 pass.

**Change (Raghad review 2 on PR #52, Dec 16):**
1. Default mode is now `rules_first`; when the rules and the LLM read two different valid scenarios, the app asks the user (it no longer uses the LLM reading with a note). Tests updated; `llm_first` tests set the mode explicitly.
2. "All"/"every" no longer mean both product groups; only whole-store phrases do. "Use the high estimate" with no group asks. Same rule in the rules and in the LLM grounding. 3 labelled questions added (25 in total; rules 25 of 25) and 10 tests.
3. `notes/whatif_t20_integration.patch` removed; "T20 integration" describes Zahraa's actual hookup.
4. Test counts and the Dec 16 integration synced here and in PROGRESS.md.
5. Default demo: rules only (no API). Groq optional; the page shows an "external service" notice with what is sent (test `test_external_service_is_disclosed_on_the_page`).
6. T21: template explanations only in the app; no live LLM rewording in Recommended Orders. Checked in `t20` (a6a0d82): Recommended Orders uses `app/present.py` `explain()`, a deterministic sentence from the decision-layer values, with no LLM call.
7. Rules-only check without any key (Dec 16): with `RESTOCK_WHATIF_LLM` and `GROQ_API_KEY` unset, `from_env()` returns no LLM and the rules answer (tests run with no network and no key).
Test counts: Issue #55 lists 176 What-If-branch tests and 247 combined tests; those were the Dec 16 counts before review 2 (176 = 79 T19 + 97 What-If on the branch; 247 = main + T20 + What-If + T21 combined). After review 2 (commit 0d03f76): 191 on this branch (79 T19 + 112 What-If), 264 combined. After the follow-up below: 204 and 277.

**Follow-up to review 2 (Raghad, Dec 16):** in the default rules_first mode "What if I had 12 eggs in stock?" was read as "set to 12" without asking. Now any stock wording that could mean set or add ("had 12", "with 12", "12 in stock", a bare number) asks the user, with or without an LLM and in both modes; zero and clearly worded questions are not asked. The labelled question "item 100100 had 20 units available" now expects a clarification, and "item 100100 already had 20 units available" was added (26 labelled questions; rules 26 of 26). The page's example question and the LLM prompt use unambiguous wording. Tests: **204 pass** on this branch (79 T19 + 125 What-If); **277 pass** combined with `t20` + `t21`.
