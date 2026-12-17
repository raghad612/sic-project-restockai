# Progress log

Newest first. Each entry: done, decisions, open issues.

## 2026-12-15 — T20 application (Issue #45)

**Status:** Done locally. Public deployment not done (data restriction).

**Done:** Streamlit app on branch `zahraa/t20-app` (owners: Fatima and Zahraa). Stage A: application shell, start page and Recommended orders page; STUB table generated in code (seed 42, about 200 rows, 12-column T19 schema, labelled STUB; no data file committed). Stage B: What-if planner that builds a per-row stock table and calls the existing `recommend_orders` from `src/decision.py`. Stage C: the app ran locally on the real `orders_v1.parquet` (kept outside Git); a screen recording of the local run is saved in Drive and logged in DATA.md. Design: premium dashboard theme, pagination on both tables, browse button for the data file. `python -m pytest tests/test_app.py -q`: all pass, including the five acceptance checks. Notes: `notes/app.md`, `notes/redesign/README.md`.

**Decisions:**
- (a) Framework: Streamlit (Playbook default). It runs the existing Python and T19 code directly, with tables, inputs, upload and caching and no separate frontend; no strong reason to change was found.
- (b) One loading function (`logic.load_orders`) filters by date and store before display; results cached and keyed on the file path and modification time.
- (c) What-If changes only stock (per item, default 0) and the policy (q10/q50/q90 for perishable and for non-perishable). Forecasts go unchanged to `recommend_orders`; no decision logic is copied. A T19 ValueError is shown as a message.
- (d) q10, q50 and q90 are display-formatted only and never changed.
- (e) DEMO notice at the top of every page: demonstration policy, q50 median approximation (not calibrated), no savings or waste claims. Stock labelled assumed when `stock_source == demo_zero`.
- (f) The explanation column is optional; the app works without it.
- (g) Promotion scenarios out of scope (Issue #45).
- (h) Start page replaces setting environment variables in the terminal: browse to the saved table or choose the STUB. A browsed file is copied to the computer's temporary folder, never into the repository.
- (i) Pagination is display only (25 rows per page by default); What-If edits are keyed by item ID and survive page changes.
- (j) No public deployment: Raghad's Kaggle check does not allow uploading the real table to a host. Local run plus screen recording is the demo.
- (k) Work done on `zahraa/t20-app` instead of `fatima/t20-app`.
- (l) Theme colours changed from the brief's purple to navy and emerald: pending team approval. The official purple logo files (`app/assets/logo.svg`, `app/assets/favicon.png`) are not edited, but they are new files added by this PR (they were not in the repository before) and the app no longer loads them. The navy copies (`app/assets/logo_navy.svg`, `app/assets/favicon_navy.png`) are also new files and are the ones the app uses.

**Open:**
- Public deployment blocked by the data restriction; the recording is the backup demo.
- The five-point framework proposal was posted after the Dec 12 deadline, because the approach kept changing during the work as we tested what fit best.
- The optional Ask What-If page (PR #52, Nour) is not part of this PR; its hookup can be added after both are merged.
- What-If scenarios live in the browser session only. The app is desktop-first.

**For report section 3.4 User Interface:** A Streamlit demonstration app. A start page lets the user choose the saved forecast table (or a clearly labelled STUB sample). "Recommended orders" shows, for a chosen store and order date, each item's demand range (Low/Expected/High = q10/q50/q90), the ordering basis and the suggested order, with summary tiles, search, filters and pagination. "What-if planner" lets the user enter stock per item and change the ordering basis for perishable and non-perishable items, then shows the order recomputed by the T19 `recommend_orders` function next to the original. The app reads precomputed outputs only: no model is trained or loaded, and forecasts are never changed. It uses a demonstration policy and assumed zero stock by default, and makes no savings or waste claims.

**What did not work:**
- No blocking problems.

## 2026-12-15 — T14 final model comparison (Issue #49)

**Status:** Done

**Done:** Final comparison of seasonal naive, LightGBM, XGBoost, MLP v1 and MLP v2 from saved predictions, notebook notebooks/11_model_comparison_t14.ipynb, branch raghad/t14-comparison. Owners: Raghad and Ali; reviewer Ali. No training and no new predictions. Integrity: 374,738 identical unique keys and targets in all five files; no missing, infinite or negative predictions; validation 142,411 and test 232,327 rows (count families 101,562 and 165,512). Re-scored with src/evaluate.py: saved metrics reproduced (largest difference 7.1e-15 WAPE); independent numpy WAPE check passed. New files in restockai-work/outputs: model_comparison_overall_v1.csv (5 rows), model_comparison_by_family_v1.csv (155 rows), model_comparison_v1.png; three rows added to DATA.md. Results in notes/results.md.

**Decisions:**
- (a) Rule fixed in the Issue: best point model = lowest validation count-family WAPE; test is reported, never used to choose.
- (b) Validation count-family WAPE: XGBoost 40.7208, LightGBM 40.9917, MLP v2 41.1178, MLP v1 42.1239, naive 59.2370. Test: 40.5558, 41.6618, 43.1126, 45.9783, 59.0879. XGBoost has the lowest test WAPE in 12 of 14 families (MLP v2 wins HOME CARE and LIQUOR,WINE,BEER).
- (c) The quantile and order layer (T11, T19) stays on LightGBM; nothing was retrained after the freeze.
- (d) No mean/SD over seeds and no significance claim.

**Open:**
- One seed per model; the seed noise of the tree models was not measured. The XGBoost lead over LightGBM (0.27 validation points) is small, and LightGBM reached its 1,500-tree cap.
- MLP v2 validation predictions come from the D_valpred rerun (41.12), not the official tuning run (41.27).
- Validation is not fully fresh (item selection and EDA used data to 2017-04-30).
- Only LightGBM has quantile models, so interval quality is not compared across models.

**What did not work:** nothing failed in T14. Deeper MLPs and the extra MLP seed already failed in T18 (see that entry).

**For report section 3.3 Modeling:** Five point models were compared on identical rows. By validation count-family WAPE, XGBoost is first (40.72%), followed by LightGBM (40.99%), the tuned MLP (41.12%), the first MLP (42.12%) and the seasonal naive baseline (59.24%). The test order is the same (40.56%, 41.66%, 43.11%, 45.98%, 59.09%). The tree models beat the MLPs in most families, and tuning improved the MLP by 2.9 test points without closing the gap. The differences between the three best models are small and come from single runs.

**For report section 3.5 Testing and Improvements:** The comparison used only saved predictions, matched keys and targets across all models, and re-scored with the shared evaluate.py. The saved metrics were reproduced to 1e-14.

**For report section 4.1 Accomplishments:** XGBoost lowers test count-family WAPE by 31.4% against the same-day-last-week rule (59.09% to 40.56%). XGBoost is the selected point-forecast model (lowest validation WAPE under the pre-fixed rule), while the order recommendations continue to use the LightGBM quantile forecasts.
## 2026-12-15 — What-If Scenario Simulator, Level 1 (PR #52, T22 Issue #55)

**Status:** Done. PR #52 merged into `main` on Dec 16 (merge commit b438393; branch `nour/whatif-llm` at 5eb83e4), closes Issue #55 (T22). Raghad's reviews 1 (Dec 15) and 2 (Dec 16) addressed and accepted.

**Done:** Natural-language What-If simulator for inventory scenarios (owner: Nour). A manager types a question; the built-in rules read it into a fixed JSON scenario, and an optional LLM reads it only when the rules cannot; Python checks it (grounding in the question, item/group/number validation); T19 `recommend_orders` recalculates the original and the simulated orders; the page shows both side by side; with an LLM configured, the LLM writes the explanation and Python inserts every number (otherwise the template). Default demo: rules only, no external API. New files only: `src/whatif/` (schema, rules, llm, interpret, engine, narrate, simulator, page, demo_app, check_llm), `tests/test_whatif.py`, `notebooks/12_whatif_llm_nour.ipynb` (outputs cleared, no writes), `notes/whatif.md`, `requirements-whatif.txt`, and this entry (the earlier `notes/whatif_t20_integration.patch` was removed in review 2). `python -m pytest tests/ -q`: **204 passed** (79 T19 + 125 new). Integration: see "Integration status" below.

**Decisions:**
- (a) Scope Level 1 only: stock on hand (set / add / remove for one item, a product group only when set to zero, or all products only to zero) and the ordering basis (low / expected / high = q10 / q50 / q90) per perishable group. Prices, promotions, forecast changes and retraining are rejected.
- (b) Every order quantity comes from `src.decision.recommend_orders`. The LLM never calculates. The original is recomputed and must equal the saved `order_qty`, otherwise the comparison is refused; q10, q50 and q90 are checked identical in the saved, original and simulated tables; the input table is never modified.
- (c) Rules first (`RESTOCK_WHATIF_MODE=rules_first`, default since Raghad's review 2): the rules read every question; the LLM is consulted only when the rules cannot read it. An LLM reading is used only if every number, item number, ordering level and product group it returns is named in the question and the scenario validates. If the rules and the LLM read two different valid scenarios, the app asks the user. Stock wording that can mean "set N" or "add N" ("What if I had 12 eggs in stock?") always asks the user, with or without an LLM and in both modes; the LLM is never asked to choose. A price, promotion or forecast question is never simulated. `llm_first` remains available for comparison runs, with the same checks.
- (d) One stock value is never copied to several items: the app asks "which item?" and offers a pick list.
- (e) No paid API. Default demo configuration: no LLM (rules and template answer every question; no external API needed). Optional: Groq free tier (external), `Qwen/Qwen2.5-3B-Instruct` via transformers on Colab (optional 4-bit), or Ollama.
- (f) LLM explanations need the key placeholders (item, original and new order; for several products any 2 counts), no own digits, no banned claim words, direction words about the order that match the real change, at most 90 words; otherwise the template. A rejected text is shown under Technical details.
- (g) No existing file edited apart from this entry and one `.gitignore` line (`.streamlit/secrets.toml`); independent of T21 (`src/explain.py` is not imported). The T20 hookup is Zahraa's (start-page toggle, guarded import and render, `zahraa/t20-app`); the patch file was removed.

- (h) Product-group words (Raghad's review): matched against all 33 Favorita families; a word that fits several families ("grocery", "cleaner", "detergent", "soap", "cheese", "drink", "shampoo") or a question naming two groups asks for clarification instead of choosing; the LLM may not resolve such a word either.
- (i) Groq free tier as an optional hosted backend (Raghad's review): key only in Streamlit secrets or the environment, rules fallback on any error (missing key, 401, 429, timeout), identical requests cached, every request shown under Technical details. What is sent: the question, product-group names and item numbers, prompt rules and the explanation template with placeholders; no forecasts, sales, stock or order quantities.
- (j) Notebook renamed from 11 to 12 (notebook 11 is T14).
- (l) Raghad's review 2: "all"/"every" alone no longer mean both product groups ("all perishable products" = perishables only); only whole-store phrases ("all products", "everything", "the whole store", "both groups") do; "Use the high estimate" with no group asks. Same rule in the rules and the LLM grounding; labelled questions now 26 (rules 26 of 26).
- (m) While Groq is on, the page shows an "external service" notice: the question and the product-group names and item numbers of the store/date are sent; no forecasts, stock, orders or sales.
- (n) T21 in the app: template explanations only (the optional `explanation` column of `orders_v1_explained.parquet`, shown as "Saved note"); no live LLM rewording in Recommended Orders (2 of 20 rewrites passed the manual review).
- (k) Colab checks for the review (Dec 15): the family list matches `items_v1.parquet` exactly (33 of 33); Groq (`openai/gpt-oss-20b`, free tier) matched 22 of 22, read 12 of 22 questions and wrote 10 of 12 explanations in 27 requests. Two fixes were needed: a named User-Agent (Cloudflare refused Python's default with HTTP 403, error 1010) and waiting/retrying on HTTP 429 (free per-minute limit).

**Integration status:**
- Done: combined test of T20 (`zahraa/t20-app` a6a0d82) + What-If + T21 in a throwaway branch: 247 tests on Dec 16 before review 2, 277 after; the page ran in the T20 app on the real table (store 11, 2017-07-31) with rules only and with Groq.
- Remaining (not What-If code): merge T20 (PR #54), which adds the "Ask What-If" page through Zahraa's start-page toggle; suggested for T20: preselect "No language model". After the T20 and T21 (PR #51) merges: run `python -m pytest tests/ -q` on `main`, check the page, record the demo (rules only).

**Open (known limits):**
- A free hosted app (Streamlit Community Cloud, Replit) has no GPU and too little memory for a local model; with a Groq key in its secrets it uses Groq, otherwise the rules. The app is not deployed (demo recorded locally).
- All T19 DEMO assumptions (policy, zero stock, rounding, timing) apply to every simulated result; with DEMO zero stock, "zero stock" scenarios change nothing.
- The data has item numbers and product groups, not product names.

**What did not work:**
- Run 1 (LLM first, numbers-only grounding, Qwen2.5-1.5B): 9 of 16 labelled questions; the LLM invented a policy for "change the inventory policy", changed both groups when only perishables were named, and answered "unsupported" for valid questions. Fixed by grounding ordering levels and product groups, the rules backstop and more examples.
- Run 2 (rules first, 1.5B): safe (22 of 22) but the LLM answer was used 0 times. Replaced by LLM-first with the 3B model on Dec 15; back to rules first as the default on Dec 16 (review 2), because two valid readings could disagree and safety comes first.
- Local Mac Python is 3.9.6, too old for the pinned numpy; tests were run on Colab instead.
- Opening the notebook straight from GitHub could not mount Drive ("credential propagation was unsuccessful"); a copy saved in Drive works.
- The first notebook section 7 waited forever for the tunnel link; it now reports each step and stops after 60 s.

**For report section 2.4 System Design / 3.3 Modeling / 3.5 Testing:** A What-If simulator lets a manager ask in plain English how a different stock on hand or ordering basis would change the recommended orders. Built-in rules read the question into a fixed JSON scenario; an optional LLM (Groq gpt-oss-20b or a local Qwen2.5-3B-Instruct) reads questions the rules cannot and writes the explanation, and disagreements are put back to the user; Python checks every value against the question and the data, and the T19 decision layer calculates every order quantity. On 22 labelled questions (SAMPLE data) the system matched 22 of 22. With a local Qwen2.5-3B on a Colab T4 the LLM read 13 of 22 questions and wrote 4 of 12 explanations; through Groq's free API (gpt-oss-20b, no GPU) it read 12 of 22 and wrote 10 of 12; rejected LLM outputs (an invented amount, a wrong direction) were replaced by the rules or the template. On the real T19 output (374,738 rows, 12 stores, 148 dates) all 1,776 store/date slices reproduce the saved `order_qty` exactly through the simulator. 204 unit tests pass, including four deliberately bad fake LLMs that change none of the labelled answers in either mode. Simulated results use the T19 demonstration policy and are not measured outcomes.

## 2026-12-15 — T21 Stage 2: LLM rewording on a small sample (Issue #50)

**Status:** Done (run and manual review complete). PR #51 ready for review after the Dec 16 sync with `main`.

**Done:** Stage 2 (Leen) on branch `nour/t21-explain` at commit 1cee58a, in Colab on a Tesla T4 (106 tests passed). First inference with `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0): load 69.6 s including the first download, 18.8 tokens/s, peak GPU memory 3.11 of 15.6 GB. Then 20 rows (store 11, 2017-07-31; 10 perishable, 10 non-perishable) were reworded and checked with `validate`: 3 accepted, 17 kept the template. Review sheet `t21_rewrites_v1.csv` saved in restockai-work/outputs. Details, prompt and per-row results are in `notes/explanations.md`.

**Decisions:**
- (a) `src/explain.py` and `validate` were not changed to let more rewrites pass.
- (b) The model receives only the template with placeholders, never the row's numbers or family name.
- (c) Sampling (temperature 0.7, seed 42), because there are only two templates.

**Open:**
- Manual review done (Nour, Dec 15): of the 3 rewrites that passed `validate`, 2 accepted and 1 rejected by hand (row 372585: adds "units", which is not an allowed fact, and presents DEMO zero stock as real). Final: 2 of 20 LLM rewrites used.
- Dec 16 (Nour, for PR #51): branch synced with `main` (What-If PR #52 merged; PROGRESS.md conflict only, both kept); notebook renamed `10_explain_llm_leen.ipynb` → `13_explain_llm_leen.ipynb` (10 is taken on `main`); `tests/test_explain_t20.py` added (3 tests: the explained table loads in T20 with the 12 T19 columns identical; T20 still works without it; an accepted rewrite reaches T20 and an invalid one falls back to the template; skipped until T20 is on the branch). `python -m pytest tests/ -q`: 231 passed, 1 skipped on this branch (79 T19 + 27 T21 + 125 What-If); 280 passed with `zahraa/t20-app` merged in a throwaway branch.
- The store and date were not matched to the T20 demo.
- `orders_v1_explained.parquet` holds template text only; the 2 accepted rewrites are only in `t21_rewrites_v1.csv`. Final approach (Dec 16): the app keeps the template output; no live LLM rewording in Recommended Orders (Raghad, What-If review 2).
- The run's notebook is `notebooks/13_explain_llm_leen.ipynb` (outputs cleared; renamed from `10_explain_llm_leen.ipynb` on Dec 16 because 10 is taken on `main`); the first-inference figures come from a separate single cell that is not in the repo.

**What did not work:** The first inference lost 4 of the 6 placeholders and the phrase "Demonstration policy". A stricter prompt that names each placeholder still gave only 3 of 20 valid rewrites: 15 lost placeholders (usually `{family}`, or q10/q50/q90 written without braces) and 11 lost a required phrase.

**For report section 3.3 Modeling / 3.4:** An open-weight LLM (Qwen2.5-1.5B-Instruct) was tried as an optional rewording step on 20 recommendation explanations, offline in Colab. It received only the template with placeholders, and a rewrite was used only if it passed the same validator as the template. 3 of 20 rewrites passed `validate` and 2 of 20 also passed manual review; the other 18 fell back to the template, mostly because the model dropped placeholders or required wording. The explanations for the full table remain template-based, and Python supplies every fact and number. No savings, waste or accuracy claims are made.

## 2026-12-14 — T21 LLM-assisted recommendation explanations (Issue #50)

**Status:** Done (Stage 1; Stage 2 done, see the entry above)

**Done:** Stage 1 (Nour) on branch `nour/t21-explain`. Verified the merged T19 schema in `src/decision.py` and `orders_v1.parquet`: 12 columns, 374,738 rows, `rule_used` nonperishable_q90 232,120 rows and perishable_q50 142,618 rows, `stock_source` demo_zero on every row. `src/explain.py`: `build_template(row)`, `fill(template, row)` and `validate(text, row)` (commit fc1f95d); `choose_text(row, rewrite=None)`, `add_explanations(orders, rewrites=None)` and `save_explained(out, path, overwrite=False)` (commit 217c57d). `tests/test_explain.py` (commit 8946807): 3 fixed rows with expected text; an invented number, each banned example word and each missing placeholder fail validation; a table without the column still works; the original 12 columns are unchanged; plus unknown placeholder, too long, wrong-rule wording, LLM rewrite used only when valid, wrong columns and no-overwrite cases. `python -m pytest tests/ -q`: 106 passed (79 T19 + 27 T21). Full run in Colab on commit 217c57d: `orders_v1_explained.parquet` (374,738 × 13) saved in restockai-work/outputs and reloaded; the 12 original columns are identical to `orders_v1.parquet` (`assert_frame_equal`); 0 missing explanations; max 35 words; 81.6 s.

**Decisions:**
- (a) Facts come only from q10, q50, q90, stock_on_hand, rule_used, order_qty, family and perishable. One template per `rule_used` value; an unknown rule raises ValueError instead of guessing.
- (b) The text says "low / middle / high estimate" instead of "q10 / q50 / q90", because labels containing digits would break the "no digits of its own" rule.
- (c) Number display only: whole numbers plain (21), others with 1 decimal (11.9; 1.25 shows as 1.2). Table values are never changed.
- (d) Rounding is not mentioned, because it is not an allowed fact. `stock_source` is not mentioned; stock is shown as its number.
- (e) `validate(text, row)` returns a list of problems (empty = accepted) and checks text that still has placeholders: all 6 placeholders present, no unknown placeholders or stray braces, no digits outside placeholders, no banned claim words (issue examples plus variants, SHAP and driver), at most 50 words after filling. It also requires the DEMO wording ("demonstration policy"; for perishable rows "median approximation", "not a calibrated median") and rejects wrong-rule wording, so an LLM cannot swap high and middle. Posted on #50 for confirmation.
- (f) `choose_text` uses an LLM rewrite only if it passes `validate`; otherwise the template is used. The template is validated too, so a broken template cannot be saved.
- (g) `save_explained` refuses to overwrite unless `overwrite=True` and checks the exact 13 columns (same pattern as `save_orders`).
- (h) src/config.py was not edited. Paths used in Colab: input `restockai-work/outputs/orders_v1.parquet`, output `restockai-work/outputs/orders_v1_explained.parquet`.

**Open:**
- Decisions (b) to (e) are waiting for Raghad's confirmation on #50.
- Stage 2 (Leen): done on Dec 15, see the entry above.
- Integration check: done on Dec 16. T20 shows the `explanation` column as "Saved note" (Colab, real table, store 11, 2017-07-31) and `tests/test_explain_t20.py` checks the load with the 12 T19 columns unchanged.
- The banned-word list is a fixed word list; it cannot catch every unsupported claim an LLM might phrase differently.
- Stage 1 explanations are template-based and must not be called GenAI in the report. Stage 2 (LLM rewording) is reported as an experiment: 2 of 20 rewrites accepted.

**What did not work:**
- Running the tests locally: the Mac's built-in Python 3.9 cannot install the pinned `numpy==2.4.6` and `pandas==2.2.3` (they need Python 3.11+), and Homebrew `python@3.12` failed to build on Intel macOS (Tier 3, mpdecimal compile error). Tests and the full run were done in Colab on the pushed branch instead, so the tested code is the committed code.
- Re-running the clone cell while Colab's working directory was inside the deleted repo folder broke `git clone`; fixed by `%cd /content` before `rm -rf`.
- A long paste into VS Code was cut off once, and one file was saved into a nested `tests/tests/` folder; both were caught by checking line counts and `git status` before committing.

**For report section 3.3 Modeling / 3.4:** A template-based explanation layer (`src/explain.py`) adds a plain-language `explanation` column to each recommended order. Python supplies every fact and number (the forecast range q10/q50/q90, stock on hand, the DEMO rule and the order quantity); one fixed template per rule turns them into one sentence, for example: "Demonstration policy: GROCERY I is non-perishable, so the order follows the high estimate. Forecast range: low 4.0, middle 11.9, high 20.4. Stock on hand: 0. Recommended order: 21." Every text is checked by `validate()` (all placeholders present, no digits of its own, no banned claim words, at most 50 words, DEMO wording kept). All 374,738 rows were explained (max 35 words) and the original 12 columns are unchanged. Stage 1 explanations are template-based and not generated by an LLM; the Stage 2 open-weight LLM rewording result will be added by Leen. No savings, waste or accuracy claims are made.

## 2026-12-12

**Done:** T18 MLP tuning (Issue #41), branch `raghad/t18-mlp-tuning`. Owners: Raghad (lead; `src/dl_tune.py`, decision rule, reviews) and Ali (code inspection, optional `seed` and `max_epochs` arguments, configs D-G and v2 paths, `src/dl_log.py`, `TimeLimit` flag, smoke test, tuning runs, `src/dl_final.py`). Validation-only tuning of five configurations (C_ref, D, E, F, G) with seed 42 in one T4 session, then D with seeds 43 and 44. All attempts completed on their first attempt (no failed or stopped attempts, no reruns). Smoke test (task 7, scratch log, 1 epoch, seeds 42 and 43) passed the gate (task 8). Path A (winner D): one-time run of `dl_final.refit_and_test_once()` (commit 131a03b): validation-prediction run D_valpred_attempt1, then refit D_refit_attempt1 (D, seed 42, exactly 9 epochs), test predicted and scored once. Files in restockai-work/outputs: `dl_predictions_v2.parquet` (374,738 rows), `dl_metrics_v2.csv` (31 rows), `dl_model_v2.keras`, `dl_history_v2.png`, `dl_run_log_v2.csv` (8 rows), `dl_finalization_log_v2.csv` (1 row); six rows added to DATA.md. v1 files unchanged. Re-scored with `src/evaluate.py` from the saved predictions: same 31 rows and order as the metrics file, largest difference 3.6e-15 in MAE and 7.1e-15 in WAPE. Documented in `notes/results-dl.md` section 12. Count-family WAPE of MLP v2 (D): validation 41.1178% (from D_valpred_attempt1), test 43.1126%; MAE validation 10.0735, test 10.5447. Training minutes: 10.07 of the 60-minute tuning budget (tuning attempts and the validation-prediction run); the refit took 0.83 minutes and is not in the budget.

**Decisions:**
- (a) Scope: C_ref + D + E + F + G. H (embedding size 8) excluded; embedding size was not evaluated. Candidates: D wider (256-128), E less dropout (0.1), F deeper (128-64-32), G wider and deeper (256-128-64, B's layers with C's dropout rate and learning rate). D and E change one aspect of C. `build_model` puts dropout after every hidden layer except the last, so C, D and E have one dropout layer and F and G have two: F is not only deeper, and G changes width, depth and the number of dropout layers. All keep embedding sizes 4 and 3.
- (b) Rule fixed before the runs: a candidate qualifies if C_ref WAPE - candidate WAPE >= 0.20 points (validation count-family WAPE, seed 42); if several qualify, the lowest WAPE wins. Practical threshold, not a significance test. Never chosen by loss, test or best seed.
- (c) Result (task 10): D 41.2731 (+0.8410) and E 41.7132 (+0.4009) qualify; F 50.4122 (-8.2981) and G 48.3762 (-6.2621) do not. Path A, winner D. C_ref 42.1141, close to T13's config C (42.1239).
- (d) D with seeds 43 and 44 (task 11): 41.3742 and 42.4822; seeds 43/44 mean 41.9282, sample std 0.7834; all three seeds mean 41.7098, sample std 0.6708, range 1.2091. Descriptive only (seed 42 selected D); the decision is unchanged.
- (e) Refit (task 12, option A): D, seed 42, exactly 9 epochs (best epoch of D_attempt1), statistics, vocabularies and cardinalities recomputed from fit + validation rows; the test rows were prepared only after the refit and scored once; the four v2 output files were written only at the end behind a write guard with no overwrite option. Validation predictions come from a new validation-prediction run (D, seed 42, fit-only statistics, same early-stopping procedure as D_attempt1), logged as D_valpred_attempt1 and counted in the budget, so they are out-of-sample as in T13. It did not reproduce D_attempt1 (best epoch 16 instead of 9, validation WAPE 41.1178 instead of 41.2731; run-to-run variability). The official D seed-42 result stays 41.273096, and the refit stayed frozen at 9 epochs. No decision was changed after seeing the test result.
- (f) Run IDs: CONFIG_attemptN for seed 42, CONFIG_seedS_attemptN for extra seeds. Failed and stopped attempts stay in the log and their minutes count; a completed attempt is never rerun. The refit is a finalization run: recorded in `dl_finalization_log_v2.csv`, not in the tuning log and not in the tuning budget.
- (g) Code changes in `src/dl.py`: `train_validation_run` and `train_refit` take optional `seed` (None = config.SEED) and `max_epochs` (None = 30, validation run only); `TimeLimit` exposes `time_limit_reached`, attached as `hist.time_limit_reached` (logged as status `stopped_time`). `src/dl_final.py` is not imported by `src/dl_tune.py` or the tuning cells of notebook 10. It checks the attempt numbers and refuses an existing run_id before any training, and it stops if the finalization log shows that the test was already scored.
test_scored is set right after the test prediction, before the scoring, the output checks and the file writes, so a failure after scoring would have blocked a rerun (it did not happen).
- (h) Test isolation during tuning: features are read with date <= VAL_END. Test-period rows that share a parquet row group may be decoded, are dropped at load, asserted absent (max date <= 2017-04-30) and never reach preparation, training, prediction or scoring.

**Open:**
- T18 PR #48 (Closes #41) merged into `main` on 2026-12-15.
- Model comparison and verdict are left to T14.
- D's three-seed range (1.2091) is larger than its seed-42 gain over C_ref (0.8410). C_ref has one seed only, so this is not a like-for-like comparison, and D is not claimed to be reliably better than C.
- F and G (three hidden layers) scored far worse than C_ref, with validation loss high from the first epoch (F 0.6256, G 0.5990 at epoch 1, against about 0.49 for C_ref, D and E). B in T13, also three layers, scored 48.4828. No cause is claimed.
- The validation-prediction run reached its best epoch at 16, while the refit was frozen at 9 (D_attempt1). The effect of the frozen epoch on the test result was not studied.
- Upstream limitation from T8 still holds: flagged future-dependent filled rows can influence later lag features, including the first test rows.

**For report section 3.3 Modeling / 3.5 Testing:** A validation-only tuning round compared config C, rerun in the same session as C_ref (42.11%), with four variants: wider D (41.27%) and less dropout E (41.71%), which each change one aspect of C, and deeper F (50.41%) and wider and deeper G (48.38%), which also have a second dropout layer (dropout follows every hidden layer except the last), all validation count-family WAPE with seed 42. D passed the 0.20-point rule and was chosen. With seeds 42, 43 and 44, D scored 41.27-42.48% (mean 41.71%, sample std 0.67); seed 42 selected D, so these results are descriptive, and D is not claimed to be reliably better than C. The refit of D on fit + validation, frozen at 9 epochs and scored once, gives test count-family WAPE 43.11% (MAE 10.54), on the same scored rows as MLP v1 (C) 45.98%, LightGBM 41.66% and the lag_7 baseline 59.09%. The comparison between models is T14.

**What did not work:** Deeper networks: F (128-64-32) and G (256-128-64) scored 8.30 and 6.26 points worse than C_ref on validation. One extra seed of the winner, D seed 44 (42.4822), scored worse than C_ref with seed 42 (42.1141). The validation-prediction rerun of D did not reproduce D_attempt1 (best epoch 16 instead of 9).

## 2026-12-11 — T19 decision layer (Issue #44)

**Status:** Done

**Done:** T19 decision layer on branch `nour/t19-decision-layer`. Stage 0 (Nour): the final T11 table `lgbm_quantiles_v1.parquet` was verified (8 columns in order, 374,738 rows, validation 142,411, test 232,327, no nulls, no duplicate keys, no crossing, non-finite or negative quantiles, perishable only 0/1, 15 families); printout posted on #44. Stage A.1 (Nour): `src/decision.py` with `validate_forecasts(df, policy)`, `resolve_stock(df, stock, stock_mode)` and `recommend_orders(df, policy, stock=None, stock_mode=None)` (commits c82f12e, 2a04a37). Stage A.2 (Leen): `tests/test_decision.py` covering every case in the issue plus the 7 Dec 11 additions, and `save_orders(out, path, overwrite=False)` added to `src/decision.py` (commit 1717b79); `python -m pytest tests/ -q`: 79 passed. Stage B (Leen, results reviewed by Nour): one full run on commit 1717b79 with `stock_mode="demo_zero"`; `orders_v1.parquet` saved in restockai-work/outputs and reloaded identically; all pre-save checks passed. Stage C (Nour): T19 section in `notes/results.md`, row in `DATA.md`, this entry, notebook `notebooks/09_decision_check_nour_leen.ipynb` with outputs cleared.

**Decisions:**
- (a) DEMO policy: perishable items use q50, non-perishable items use q90, passed in as the `policy` argument, never hard-coded. `rule_used` is `perishable_q50` or `nonperishable_q90`.
- (b) `validate_forecasts(df, policy)` takes the policy as a second argument so it can check that the policy names valid forecast columns (accepted by Raghad on Dec 11).
- (c) q10, q50 and q90 are validated and never repaired: invalid input raises ValueError with the failure count and up to 3 example keys. They are copied unchanged into the output.
- (d) Family check: src/evaluate.py and src/config.py have no complete list of the 15 families (checked on main and the T11 and T17 branches), so no second list was created and `unit_type()` was not changed. Only null or empty family names are rejected (Raghad, Dec 11).
- (e) Stock: no stock table is allowed only with the explicit `stock_mode="demo_zero"` (DEMO, stock 0). A provided stock table needs exactly one finite, non-negative value per forecast key; extra stock rows are ignored; a stock table together with a stock_mode, or a single scalar value, raises an error. Stock values are copied back by position, so forecast columns keep their exact values and dtypes.
- (f) DEMO rounding: count families round UP (tolerance 1e-9 inside the ceiling only); kg and mixed families are not rounded. Zero orders are always positive 0.0.
- (g) `save_orders` refuses to overwrite unless `overwrite=True` (same pattern as src/lgbm.py) and checks the exact output columns.
- (h) src/config.py was not edited (Raghad, Dec 11). Values used: input `f"{OUTPUTS}/lgbm_quantiles_v1.parquet"`, output `f"{OUTPUTS}/orders_v1.parquet"` and DEMO policy `{"perishable": "q50", "nonperishable": "q90"}` as notebook variables in notebook 09; DEMO rounding `ROUND_UP_UNIT_TYPES = ["count"]` and `CEIL_TOLERANCE = 1e-9` in src/decision.py.

**Open:**
- A new, unrecognized family would currently fall back to "count" in `unit_type()` and be rounded up. Stage 0 checked that all 15 families in the real data are known.
- The T19 paths and DEMO settings are not in src/config.py yet. Intended merge order: T11, T17, T18, then T19; the exact paths and settings used are recorded in decision (h).
- All DEMO assumptions (policy, zero stock, rounding, timing) are not validated against operational data. Evidence for a real ordering policy (per-quantile calibration, inventory history, lead times, business costs) is deferred.
- Waste/stockout simulation, promotion scenarios, explanations (T21) and app integration (T20) are outside T19.
- Sales are not necessarily demand: stockouts can censor observed sales.

**What did not work:**
- Pasting code into Colab cells cut lines at the `<` character, which caused a SyntaxError; the stock check was rewritten with `np.less(values, 0)`. After the first commit, src/decision.py was edited only in VS Code and Colab cloned the branch, so the tested code is the committed code.
- The issue's unknown-family check could not be implemented with the existing mapping (`unit_type()` returns "count" for any name); replaced by the null/empty family check after Raghad's Dec 11 decision.

**For report section 2.4 System Design / 3.3 Modeling / 3.5 Testing:** A demonstration decision layer (`src/decision.py`) turns the T11 forecast range into a recommended order per store-item-day: perishable items use q50, non-perishable items use q90, order_qty = max(0, selected - stock_on_hand), count families rounded up, kg and mixed not rounded. With DEMO zero stock, the full run produced 374,738 rows (validation 142,411, test 232,327): nonperishable_q90 232,120 rows, perishable_q50 142,618 rows; mean order_qty 36.41 units (count, 267,074 rows), 30.83 kg (kg, 104,279 rows), 36.89 (mixed, 3,385 rows); zero-order share 0.66% (2,461 rows). 79 unit tests pass. This is a demonstration policy, not an optimized or validated ordering policy; no savings, waste, stockout or cost figures are computed.

## 2026-12-08 — T17 Stages 3 and 4

**Done:** T17 XGBoost point forecast (Issue #40), Stage 3 final refit and test scoring by Leen, and Stage 4 results documentation by Nour. Reviewer: Zahraa. Stage 3 implementation committed in `9ccf34a` on `leen/t17-xgb`. The selected S6 configuration was frozen at 582 trees. The fit-only validation model reproduced the Stage 2 validation count-family WAPE of 40.720759% exactly at the reported precision. The final model was refitted on fit + validation rows, excluding flagged rows, and test was scored once. All prediction integrity checks passed. Three final artifacts were saved in restockai-work/outputs and registered in DATA.md. Updated `notes/results.md` with early-stopping information for all six tuning configurations, official final results, per-family MAE and WAPE comparisons with LightGBM and MLP v1, and comparison limitations. No existing outputs were overwritten, and no additional training or scoring was performed during Stage 4.

**Decisions:**
- (a) Frozen configuration: SET_B (18 features), objective `reg:absoluteerror`, max_depth 8, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, 582 trees, seed 42.
- (b) Both the fit-only validation model and the final refit use exactly 582 trees, without early stopping or validation eval_set.
- (c) Stage 3 introduced a validation reproduction tolerance of 0.03 WAPE percentage points. Zahraa accepted this threshold during the PR review on 2026-12-10, as it is above the observed GPU variation and below the S6-S2 validation WAPE gap. Her independent validation-only run reproduced the Stage 2 WAPE of 40.720759%, with a difference of 0.000000 points at the reported precision. This open point is resolved.
- (d) All six Stage 2 configurations stopped early before reaching the 1,500-tree cap. The selected S6 configuration trained 632 trees including the 50-round patience window, with 582 best trees retained for the frozen configuration.
- (e) Scored rows match the baseline: validation 142,411 (count-family 101,562), test 232,327 (count-family 165,512). No missing or negative predictions; prediction keys match the baseline. The saved model was reloaded and verified to contain 582 trees.
- (f) Official XGBoost count-family results: validation MAE 9.976213 and WAPE 40.720759%; test MAE 9.919372 and WAPE 40.555770%.
- (g) LightGBM and MLP v1 comparison values were copied from existing documentation without recomputation. Kg and mixed families remain separate from COUNT_OVERALL. PREPARED FOODS has no scored test rows.
- (h) XGBoost S6 reached its best validation performance at 582 trees and stopped after 632 rounds, including the 50-round patience window. LightGBM configuration 5 reached the 1,500-tree cap while validation performance was still improving. A larger tree budget might have improved LightGBM further, potentially narrowing the observed 1.11-percentage-point test WAPE gap. Both final refits use fixed tree counts, so the comparison remains approximate.
- (i) Results remain in `notes/results.md`. Both versions must be preserved if T11 introduces documentation conflicts during the merge.
- (j) Final artifacts: `xgb_predictions_v1.parquet` (374,738 rows), `xgb_metrics_v1.csv` (31 rows), and `xgb_model_v1.json`.
- (k) Review follow-up (`0f543bc`, Leen): `--validation-only` no longer requires `--overwrite`, and normal runs still refuse to overwrite existing outputs. Training and scoring code are unchanged, so no Colab rerun was needed.

**What did not work:**
- Increasing min_child_weight to 100 and reducing learning_rate to 0.05 did not improve validation WAPE relative to S2. Increasing max_depth to 10 with min_child_weight 100 recovered some performance but did not outperform S2.
- A CPU/GPU device mismatch warning occurred during prediction, causing fallback to DMatrix prediction. The warning was non-fatal and all integrity checks passed.
- No tuning configurations failed or exceeded the time budget. No validation reproduction or final prediction integrity checks failed.

**Open:**
- Only one random seed was evaluated. Validation overlaps upstream item selection and EDA and was used for configuration selection and early stopping.
- The upstream limitation concerning future-dependent flagged filled rows influencing later lag features remains.
- The test period is a shared holdout previously evaluated by other models, not a newly independent test dataset.
- Final model comparison and selection belong to T14. No overall model-selection verdict is made in T17.

**For report section 3.3 Modeling / 3.5 Testing:** One global XGBoost point forecasting model predicts next-day sales per store-item using 18 features, categorical support, histogram-based trees and an absolute-error objective. Six configurations were evaluated on chronological validation using a single seed. S6 was selected exclusively by validation count-family WAPE, with max_depth 8, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8 and 582 best trees. Total tuning fit time was 101.56 seconds on a Tesla T4 GPU. The final model was refitted on fit + validation rows with exactly 582 trees and scored once on test. Count-family WAPE was 40.720759% on validation and 40.555770% on test, with MAE of 9.976213 and 9.919372, respectively. The corresponding test WAPE values for the naive lag_7 baseline, LightGBM and MLP v1 were 59.087923%, 41.661813% and 45.9783%. All models use the same eligible scoring rows. Per-family results and comparison limitations are documented in `notes/results.md`. Final model selection is reserved for T14.



## 2026-12-08

**Done:** T17 XGBoost point forecast, Stage 2 (hyperparameter tuning). Owner: Nour; Stage 1 implementation by Leen; reviewer: Zahraa. All six configurations were evaluated using `src/xgb.py` on Colab with an NVIDIA Tesla T4 GPU and XGBoost 3.4.1. Notebook: `notebooks/08_xgb_tuning_nour.ipynb` (outputs cleared). All validation row checks passed: 142,411 eligible rows, including 101,562 count-family rows. Three tuning artifacts were saved in restockai-work/outputs and registered in DATA.md. No existing outputs were overwritten.

**Decisions:**
- (a) Reused feature set B (18 features), the chronological split, shared categorical representations, missing onpromotion mapped to 0, and scoring through `src/evaluate.py`.
- (b) Used objective `reg:absoluteerror`, histogram tree method, categorical support, seed 42, maximum 1,500 trees and early stopping patience of 50 rounds.
- (c) Selected S6 exclusively by validation count-family WAPE: max_depth 8, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8.
- (d) S6 achieved validation count-family WAPE 40.720759% and MAE 9.976213, with a best tree count of 582.
- (e) All six configurations completed within the budget. Total fit time: 101.56 seconds; total experiment time: 106.61 seconds. No failed or over-budget configurations.
- (f) The selected configuration and fixed tree count of 582 are handed over to Stage 3 for refitting on fit + validation rows, excluding flagged rows.

**What did not work:**
- Increasing min_child_weight to 100 worsened validation WAPE compared with S2.
- Increasing max_depth to 10 with min_child_weight 100 recovered some performance but did not outperform S2.
- Reducing learning_rate to 0.05 did not improve WAPE compared with S2.
- A non-fatal CPU/GPU device mismatch warning occurred during prediction. Prediction and validation checks completed successfully.

**Open:**
- Stage 3: Leen to complete the final refit with the selected configuration and fixed tree count, and score test once.
- Stage 4: Nour to document the per-family test comparison with LightGBM and MLP using the existing saved results.
- Zahraa's review and the T17 PR merge remain pending.
- Validation is not fully fresh because upstream item selection and EDA used data through 2017-04-30.
- The upstream limitation concerning flagged zero-filled rows influencing later lag features remains.
- Only one random seed was evaluated; small differences between configurations should not be overstated.

**For report section 3.3 Modeling:** Six XGBoost configurations were compared using chronological validation, the same 18 features and shared scoring rules as LightGBM. S6, using depth 8, learning rate 0.1, row and feature subsampling of 0.8, achieved the lowest validation count-family WAPE (40.720759%) and MAE of 9.976213. Early stopping selected 582 trees. Total tuning fit time was 101.56 seconds on a Tesla T4 GPU. No test scoring was performed during Stage 2.


## 2026-12-08

**Done:** T11 LightGBM quantile forecasts (Issue #39). Owners: Fatima and Zahraa. Added src/lgbm_quantiles.py, src/quantiles.py and the T11 paths in src/config.py; src/lgbm.py unchanged. STUB first (lgbm_quantiles_stub_v1.parquet, synthetic placeholder). Saved in restockai-work/outputs: lgbm_quantiles_raw_v1.parquet (374,738 rows), lgbm_quantiles_v1.parquet (374,738 rows), lgbm_q10_model_v1.txt, lgbm_q90_model_v1.txt, lgbm_quantiles_metrics_v1.csv, lgbm_quantiles_run_log_v1.csv. Check notebook: notebooks/07_quantiles_check_fatima_zahraa.ipynb (outputs cleared).

**Decisions:**
- (a) q50 = T10 regression_l1 predictions by key (median approximation, not alpha 0.5), never altered: checked equal to T10 with no tolerance.
- (b) q10 / q90: objective quantile, alpha 0.1 / 0.9, T10 chosen settings, set B, NaN to 0. q10: 1186 trees (early stopping), validation quantile loss 1.791084, fit 3.02 min, refit 3.07 min. q90: 1491 trees (no early stop within the 1,500 cap), validation quantile loss 3.158616, fit 3.61 min, refit 4.14 min.
- (c) Final = min/max correction around q50, no sorting. q10 changed in 15,983 test rows (9.66%), q90 in 240 (0.15%).
- (d) Extra file lgbm_quantiles_run_log_v1.csv records tree counts, validation metric and times.

**Open:**
- q90 did not stop early (best iteration 1,491 of the 1,500 cap): more trees might help slightly. Not tried, because the card fixes the settings.

**For report section 3.3 Modeling / 3.5 Testing:** Two LightGBM quantile models (alpha 0.1 and 0.9) around the T10 point forecast give a low-middle-high range for every scored store-item-day. On test count families, 78.57% of actual sales fall inside q10-q90 (validation 78.47%), with a mean width of 27.10 units. Raw outputs crossed q50 in 0.33% of test rows; a min/max correction around q50 fixes the order without retraining.

**What did not work:** A first run on 8 Dec sorted the three values (which changed q50) and saved raw values clipped at 0. Its outputs were deleted before any review, and the run was repeated with the card's correction and unclipped raw values. Settings, features and tree counts were unchanged (1,186 and 1,491 trees in both runs).

## 2026-11-29

**Done:** T13 small MLP (Issue #35, PR #37), code in `src/dl.py`. Owners: Ali (feature preparation, steps 1-3) and Raghad (model training, scoring, refit, final run, steps 4-12). Config C (embeddings + Dense 128-64, dropout 0.2, learning rate 0.0005, 12,916 parameters) was trained on fit rows, chosen on validation count-family WAPE, refit on fit + validation rows, frozen at 5 epochs, and scored once on test. Files in restockai-work/outputs: `dl_predictions_v1.parquet` (374,738 rows), `dl_metrics_v1.csv` (31 rows), `dl_model_v1.keras`, `dl_history_v1.png`, `dl_run_log_v1.csv`; five rows added to DATA.md. Documented in `notes/results-dl.md`; walkthrough notebook `notebooks/06_dl_mlp_raghad_ali.ipynb` (outputs cleared, no cell writes to Drive). `requirements.txt` now has tensorflow 2.21.0 and keras 3.13.2. Scored rows equal the baseline's: validation 142,411 (count-family 101,562), test 232,327 (count-family 165,512). Official numbers, re-scored with `src/evaluate.py` after T10 merged (same result as the saved file, largest difference 7.1e-15 in WAPE): count-family WAPE validation 42.1239% (baseline 59.2370%), test 45.9783% (baseline 59.0879%); MAE validation 10.3200 (baseline 14.5125), test 11.2457 (baseline 14.4521).

**Decisions:**
- (a) Config C chosen by validation count-family WAPE, not loss: A 42.3768, B 48.4828, C 42.1239. A and C are practically tied, one seed each.
- (b) Final model: refit of C on fit + validation rows (to 2017-04-30). Scaling statistics, medians, vocabularies and cardinalities recomputed from those rows only, model rebuilt, frozen at C's best epoch 5, no early stopping. Test scored once.
- (c) The official numbers are those of the first run. A rerun of the whole script with the same seed (into a scratch folder, only to check that `src/dl.py` works) gave validation 42.1344% and test 45.7655%. That rerun scored test a second time. No decision was based on it, and the official files were not replaced. A third run, in the notebook (same seed, `dl.train_validation_run`), stopped at best epoch 7 and scored validation 42.3216%, about 0.2 points worse than the two runs with best epoch 5 (42.1239% and 42.1344%), although its validation loss was 0.0001 lower. Validation loss at epochs 5 and 7 is almost tied, and GPU runs are not perfectly repeatable, so the best epoch can change between runs. The official numbers are those of the first run and the frozen epoch stays 5. `python -m src.dl` stops if the output files exist; `--overwrite` replaces them.
- (d) After T10 merged, `src/dl.py` imports the family lists from `src/evaluate.py` (T10 moved them out of `src/baseline.py`). T10's onpromotion rule (missing = 0, no flag) matches ours. The merge conflict in `src/config.py` was resolved by keeping both the DL_ and the LGBM_ paths.
- (e) Leen's review (changes requested): `fit_prep` and `apply_prep` now assert that the target and the history columns are at least 0 before log1p and that no NaN reaches the model, and `make_tables` and `score_predictions` now call `evaluate.eligible_rows` and `evaluate.score_period` from `src/evaluate.py`. The official files were made by the first run with the Colab notebook code, which was then moved into `src/dl.py`; the moved code reproduces `dl_metrics_v1.csv` (largest difference 7.1e-15 in WAPE). The asserts and the shared code were added after the official run, and the training functions and `run_final` were not run again after that change.
  
**Open:**
- Leen's review of PR #37, then merge by Raghad without the bypass.
- On test the MLP is worse than the baseline in EGGS, MEATS and PRODUCE. The cause was not investigated.
- PREPARED FOODS has scored rows in validation (671) and none in test. The cause was not checked.
- Test WAPE (45.98%) is higher than validation (42.12%). Period, refit and selection effects were not separated.
- Comparison with LightGBM is T14. T10's numbers were not used in T13.
- Upstream limitation from T8 still holds: flagged future-dependent filled rows can influence later lag features, including the first test rows.

**For report section 2.2 Training Methodology:** One small MLP (stacked fully connected layers) predicts next-day sales per store-item. It takes embeddings for family, class, store, day of week and month, plus 13 numeric inputs (log1p and standardized lags and rolling means, 6 flags, 2 missing flags). The target is log1p of sales, the loss is L1 (mean absolute error), and predictions are converted back and clipped at 0. Training uses Adam, batch 1024, early stopping on validation loss (patience 3), seed 42, and a 60-minute total training budget (about 5.8 minutes used). Validation is always a later time period than the fit rows, never a random split. Scaling statistics and vocabularies come from training rows only, and are recomputed for the final refit. Target leakage was avoided by excluding is_filled and is_return.

**For report section 3.3 Modeling / 3.5 Testing:** On the same scored rows as the naive baseline, the MLP gives count-family WAPE 42.12% on validation and 45.98% on test, against 59.24% and 59.09% for the baseline (WAPE = 100 * sum of absolute errors / sum of sales). It beats the baseline overall in both periods and in 11 of 14 families on test, and loses in EGGS, MEATS and PRODUCE. Three configurations were compared on validation, and the choice between A and C was narrow. Caveats: one seed (seed 42), and GPU runs are not perfectly repeatable (a script rerun differed by 0.01 WAPE points on validation and 0.21 on test, and a notebook run stopped at best epoch 7 instead of 5 with validation WAPE 0.2 points worse, 42.32%). Validation is not fully fresh: item selection and EDA used data to 2017-04-30, and validation also chose the config and the best epoch. The comparison with LightGBM is T14.

## 2026-11-28

**Done:** T10 LightGBM point forecast (Issue #34). Owners: Fatima and Zahraa. Added `src/evaluate.py` (shared scoring) and `src/lgbm.py` (feature sets, NaN rule, train, predict, refit, main with `--overwrite`). `src/baseline.py` now imports `src/evaluate.py`. Saved `lgbm_predictions_v1.parquet` (374,738 rows), `lgbm_metrics_v1.csv` and `lgbm_model_v1.txt` in restockai-work/outputs. Results in `notes/results.md`. Check notebook: `notebooks/05_lgbm_check_fatima_zahraa.ipynb` (saved-artifact checks PASS).

**Decisions:**
- (a) Leakage audit of `src/features.py` (list: Zahraa, verdicts: Fatima): holiday flags, lags and rolling means are safe because they use only past days or the calendar. `fill_after_last_train` is built from sales after TRAIN_END, so it is not a feature; it is only used to drop rows from fit.
- (a2) Columns not used as features. From the issue: `item_nbr` (cold start, overfitting risk). From our audit: `unit_sales` and `target` (they are the answer), `is_filled` and `is_return` (they reveal the answer), `date` (already split into calendar columns).
- (b) `.gitignore`: added `*.7z`, `*.h5`, `*.pt`, `outputs/*.txt` (not bare `*.txt`, so `requirements.txt` stays tracked).
- (c) Test rows per family match the baseline for all 14 families (232,327 scored, 165,512 count-family); PREPARED FOODS has 0 test rows; 3 WAPE values match `notes/results.md`.
- (d) Scoring moved to `src/evaluate.py`; the baseline rerun reproduces T9 metrics and all 374,738 predictions exactly.
- (e) onpromotion NaN set to 0 in one function for fit, validation and test. All NaN rows have target 0 (fit 126,093; validation 12,893).
- (f) Feature set B (store_nbr as category) chosen: validation count-family WAPE 41.097 vs 42.209 for set A.
- (g) onpromotion ablation: NaN kept gives 40.157 (0.94 points lower), which is the leak, so NaN to 0 stays.
- (h) Step 5 chosen settings (config 5 of 6): regression_l1, learning_rate 0.1, n_estimators 1500, other values as the starting ones; validation count-family WAPE 40.992, 4.69 minutes. Config 2 (lr 0.1, 2000 trees) was 0.17 points better but over the 5-minute limit. Total tuning 19.4 minutes.
- (i) Step 7: the fit-only model used all 1,500 trees (no early stop), so the refit on fit + validation (flagged rows out) used 1,500 trees. Count-family WAPE: validation 40.991724% (baseline 59.237007%), test 41.661813% (baseline 59.087923%).
- (j) Error analysis compares validation and test by store and item (count families; items need ≥100 scored rows in both periods, 159 qualify). Store 39 rose most (44.39% to 55.16%). scikit-learn==1.6.1 added to requirements.txt (needed by LGBMRegressor).

**Open:**
- Leen's PR review, then Raghad merges.
- Set B with starting values hit 2000 trees without early stopping and took over 5 minutes.
- Validation is used for early stopping and is not fully fresh (item selection and EDA used data to 2017-04-30).
- Flagged zeros still count in the lags and rolling means of later rows (from T8).
- Room to improve: every regression_l1 run hit its tree cap without early stopping, so the model was still improving. More trees or bigger trees would likely lower WAPE further, but the issue's limits (6 configs, one fit under 5 minutes, tuning under 30 minutes) stopped us. Config 2 (2000 trees) was already 0.17 points better. Suggest a follow-up if Raghad allows a longer fit.
  
**For report section 2.2 Training Methodology:** The date split is chronological. Config selection used the validation period. The model refit on data through 2017-04-30 with a fixed 1,500 trees before the final test run. Validation is not fully fresh because item selection and EDA also used data through 2017-04-30.

**For report section 3.3 Modeling / 3.5 Testing:** One global LightGBM point model beat the lag_7 baseline on validation and test count-family MAE and WAPE under the shared scoring rules. The headline uses count units, with kg and mixed results reported per family.

## 2026-11-23

**Done:** T9 baseline implementation and evaluation (Issue #31). Owner: Nour. Implemented `src/split.py`, `src/metrics.py`, and `src/baseline.py`. Ran the seven-day naive baseline on `features_v1.parquet` using the existing `lag_7` feature. Saved `baseline_predictions_v1.parquet` (374,738 rows) and `baseline_metrics_v1.csv` (31 rows) in restockai-work/outputs. Documented the methodology and results in `notes/results.md`.
The T9 check notebook, `notebooks/04_baseline_check_nour_fatima.ipynb`, was completed and verified with outputs cleared.

**Decisions:**
- (a) Updated chronological split: fit through 2017-03-05, validation 2017-03-06 to 2017-04-30, test 2017-05-01 to 2017-07-31. No random splitting. Existing `TRAIN_END` remains unchanged.
- (b) Exclude `fill_after_last_train` from fitting and validation scoring. Fit contains 1,521,769 eligible rows after excluding 1,269 flagged rows.
- (c) Exclude missing `lag_7` values from scoring. Validation: 145,005 total, 2,594 unique exclusions, 142,411 scored. Test: 232,489 total, 162 exclusions, 232,327 scored.
- (d) Compute MAE and WAPE separately on validation and test. WAPE (%) = 100 * sum(abs(target - prediction)) / sum(target).
- (e) Report per-family metrics. POULTRY, MEATS, and PRODUCE are kg families; PREPARED FOODS and FROZEN FOODS are mixed. Overall metrics use count families only.
- (f) Official count-family results: validation MAE 14.512524, WAPE 59.237007%; test MAE 14.452076, WAPE 59.087923%.
- (g) Existing predictions were verified without overwriting. The baseline refuses accidental output overwrites.

**Open:**
- Complete the PR review and merge process for Issue #31.
- Upstream limitation: flagged future-dependent filled rows may influence later lag features; T9 does not modify T8.
- Upstream item selection used data through 2017-04-30, beyond the updated fit cutoff. This potential selection bias remains.
 
**For report section 3.3 Modeling / 3.5 Testing:** The naive baseline predicts each store-item day's sales using its existing seven-day lag. A chronological fit/validation/test split prevents random mixing of dates. Validation and test MAE/WAPE are calculated on eligible rows, with missing lags and flagged rows excluded according to the documented rules. Count-family WAPE is 59.2370% on validation and 59.0879% on test. Per-family results are reported separately to avoid mixing kg and count units. 
Validation (2017-03-06 to 2017-04-30) is used for tuning later models, but item selection and EDA also used data through 2017-04-30, so validation is not fully fresh. The test period remains untouched.



## 2026-11-22

**Done:** T8 features (Issue #28), `src/features.py`, run in full on Colab. Owner: Zahraa. Output: `features_v1.parquet` (1,900,532 rows = same as sales_clean_v1, 25 columns) in restockai-work/processed. Check notebook: `notebooks/03_features_check_zahraa.ipynb`: checks in sections 0-9 all PASS (assert), section 10 lists missing values per column.

**Decisions:**
- (a) target = unit_sales with negatives set to 0 (55 rows).
- (b) Lags (1, 7, 14) and rolling means (7, 28) go by date, never by row: lags merge on a shifted date, rolling means use a 7D/28D window with closed="left" (today excluded). A missing day gives a missing lag, not a wrong one.
- (c) Holidays follow T6: hol_national_dayoff (Holiday/Transfer), hol_national_shopping (Additional/Bridge), hol_local (matched on city). No regional flag, no Events, Transfer row is the real day. Deduplicated before merging (answers T6: 24 matched local rows = 22 distinct store-days). Training part: 34 national dates (20 day-off + 14 shopping, as in T6) and 22 local store-days; 17 day-off dates on sales rows, because 3 are closures with no rows.
- (d) onpromotion: float32 (1 = promo, 0 = no promo), NaN kept on the 159,307 zero-filled rows (answers T7's open item). Reason: we do not know if there was a promotion on those days, and LightGBM handles NaN in numeric columns. Pitfall: filling with 0 would invent "no promotion" on days we know nothing about.
- (e) fill_after_last_train: 3,828 rows (same as T7). Rows kept, the ML phase skips them in training.
- (f) quake_period kept from T7, not recreated.
- (g) Item columns (family, class, perishable) kept as they are from T7.

**Open:**
- 2 store-days with no rows beyond the 4 chain-wide closures (50 found, 48 expected), cause not explained, not fixed in T8.
- Flagged fill_after_last_train zeros still count in the lags and rolling means of later rows, including the first test rows.
- onpromotion is NaN exactly on the zero-filled rows (target = 0), so a model can learn "NaN means 0 sales". In real use the promotion plan is known, so this pattern would not exist. The ML phase should decide how to handle it.
- Possible v2 features from T6 (not built, need Raghad's OK): Black Friday/Cyber Monday flag (point 6), days to Christmas (point 9, needs a time-split check first).

**For report section 3.1:** features_v1 gives the model one row per store-item-day with the target (sales, returns set to 0), calendar and holiday flags, lags 1/7/14 and rolling means 7/28 built by date from past days only, and onpromotion kept missing on zero-filled days, checked by hand so no feature uses future information.

## 2026-11-20

**Done:** T7 cleaning step (Issue #23), `src/clean.py`, run in full on Colab. Owners: Ali and Leen. `find_bad_rows` (schema, null and duplicate checks) by Leen; date and window checks, quarantine, zero-fill, flags and summary by Ali. Output: `sales_clean_v1.parquet` (1,900,532 rows = 1,741,225 in + 159,307 zero-filled) and `sales_quarantine_v1.parquet` (0 rows), both in restockai-work/interim. rows_in + filled = rows_out + quarantined: PASS. Both independent checks done (Leen: window, row counts; Ali: duplicates and nulls, all 0).

**Decisions:**
- (a) Negative unit_sales: kept, not deleted, flagged with `is_return`. T8 counts them as 0 demand when it builds the target.
- (b) Missing zero-sales rows: zero-filled only inside each store-item's first-to-last-row period, skipping the 4 likely closure dates (2015-12-25, 2016-01-01, 2016-12-25, 2017-01-01; not verified). Filled rows get `is_filled`, family/class/perishable copied from the item, onpromotion null.
- (c) kg vs counts: values unchanged, no conversion.
- Apr 16-30 2016 kept and flagged with `quake_period`.

**Open:**
- T8 decides how to encode the null onpromotion on filled rows.
- The active period is taken over the full window, so 3,828 zeros in the training part exist only because the item sold again after 2017-04-30. Raghad to decide if train and test should be computed separately.

## 2026-11-18

### T5 (PR #26, Closes #21)

**Done:** T5 EDA notebook notebooks/01_eda_sales_fatima.ipynb (Fatima, Zahraa).

Findings:
- Sunday is the busiest weekday (27.6% above the weekly average) and Thursday the quietest (20.4% below); Sunday averages 1.6x Thursday's daily units (train part). Saturday is 15.3% above the weekly average, so weekends (Sat + Sun) are clearly higher.
- BEVERAGES is the top family with 30.2% of all units (train part) (units mix counts and kg; sample, not the real family mix).
- The biggest store sells 3.92x the smallest store.
- Sales are very skewed: median positive unit_sales is 17.0 per row, but the 99.9th percentile is 597.6.
- 20.3% of store-item-days have no row (per calendar day, 639 days in the training part), and there are 0 explicit zeros: a day with no sale is probably a missing row. Store 33 has the most gaps (26.4%), store 39 the fewest (15.9%).
- Share of non-whole rows by family: POULTRY 99.6%, MEATS 98.7%, PRODUCE 60.3%. Probably sold by weight. Overall, 18.2% of positive rows are not whole numbers.
- After the Apr 16 2016 earthquake, units per day were 19.3% higher (Apr 16-30 vs Apr 1-15), matching T4.
- Average daily units were 4.2% lower in Aug16-Apr17 than in Aug15-Apr16, in this sample only.

Decisions: all numbers use the training part only; missing share uses calendar days, same as T4. No data changed.

Open:
- Missing store-item-days (zeros): 20.3% have no row (per calendar day) and there are no explicit zeros. T7 decides whether to fill them with 0 (some may be "not stocked yet", not "no sale"). 4 calendar dates have no sales in any store (likely closures): 2015-12-25, 2016-01-01, 2016-12-25, 2017-01-01.
- Negative values: 45 rows in the training part (sum -3791.24; 55 in the full file, as T4 said), 19 of them BEVERAGES. Possibly returns; one very large negative value (-1806), cause unknown. T7 decides: clip to 0, drop, or keep.
- kg vs counts: POULTRY, MEATS, PRODUCE (and partly PREPARED FOODS, FROZEN FOODS) are sold by weight. Do not mix with count families without care (e.g. in totals or scaling).
- Capped families / DAIRY only 6 items: GROCERY I, BEVERAGES, PRODUCE are at the 62-item cap; DAIRY has 6, LIQUOR,WINE,BEER only 2. Family-level totals reflect the sample, not real store mix.
- April 2016: +19.3% after the earthquake. T8 may need a flag/feature for this period, or T7 may treat it as unusual.
- New: store 33 has 26.4% missing days (highest); sales are heavily skewed (99.9th pct 597.6 vs median 17), so outliers need a rule.

## 2026-11-15

T6 (PR #24) and T6b (PR #25)
Done: T6 EDA of promotions and holidays merged (PR #24, Closes #22), plus T6b follow-up (PR #25, Refs #22): notebooks/02_eda_promo_holidays_raghad.ipynb. Owner: Raghad. Reviewed by Nour.

Findings:
- Promoted share: 12.83% (ranging from 10.57% to 14.78% by store).
- Average unit sales for promoted vs. non-promoted observations: 41.13 vs. 28.02 on the training split (correlation only, not causation).
- Sanity check only (last 3 months, test period): promoted 46.02 vs not promoted 25.93. Not used for any decision or rule.
- Holidays affect relatively few store-days: national 5.32%, local 0.29%, regional 0% (none of the 4 provinces with regional holidays is among our 6 states).
- Holiday vs. regular days (same weekday):
  - Days off: approximately +10% (1.098).
  - Shopping days (Additional/Bridge): approximately +38% (1.384).
  - Local holidays: no clear effect (0.955, based on 21 store-days).
- 45 negative rows = training part only; T4 and T5 count 55 on the full file.
- Local shows 21 store-days here vs 22 in the matching step: store 36 (Libertad) on 2017-04-14 is also a national holiday, so the comparison counts it as national. No store-day was dropped.
- T8 encoding list (11 points) is included in the notebook and updated with two national flags.

Decisions:
- T6 reassigned to Raghad on November 15.
- Reviewer changed from Zahraa to Nour.
- Promotions analysed before holidays.
- Sales-around-holidays chart completed (Navidad and Fundacion de Quito).
- No regional holiday flag in v1.
- The Transfer row represents the actual celebration day.
- Events kept out of holiday flags.
- Holiday flags are built from date, locale, and place so the methodology can transfer to another country.

Open:
- Promotions by product family left for later.
- Rule for no-record days (Dec 25, Jan 1; closure not verified).
- Investigate the 20.6% of store-item-days with no row (T7's job).
- Deduplicate holiday flags before merging (24 matched local rows = 22 distinct store-days).
- Finalize T8 encoding priorities and test "days to/since holiday" on the time split.

## 2026-11-15
Done: T4 sample built by src/subsample.py (Ali) and small tables by src/small_tables.py (Leen), all in restockai-work/interim, paths from src/config.py. sales_sample_v1.parquet: 1,741,225 rows, 2015-08-01 to 2017-07-31, 12 stores, 250 items, 105 perishable (42.0%), 15 families, 0.00% empty onpromotion, 55 negative unit_sales rows, 5.6 MB. stores_v1 (54 rows), items_v1 (4,100 rows), holidays_events_v1 (350 rows). First pass 189 s, whole script 317 s on free Colab. notes/dataset-check.md updated with the measured facts (Leen). DATA.md has the 4 files. PR for #17 opened, reviewer Raghad.
Decisions (confirmed by Raghad): stores = rows in all 24 months (50 of 54 eligible; 52, 18, 22, 25 excluded), then round-robin over types A-E by training-part sales, max 2 per city (5 types, 10 cities). Week = 7-day block from 2015-08-01, 91 full weeks in the training part; "sold" = unit_sales > 0 in any chosen store. Items filled in 3 phases: best perishables to 84, missing families to 8, then best remaining to 250, max 62 per family. Family cap 62 and ranking by unit_sales kept for v1.
Open: Notes for T5 to T8: GROCERY I, BEVERAGES and PRODUCE are at the 62 cap (186 of 250 items); ranking by unit_sales mixes counts and kg, so DAIRY has only 6 items; 20.6% of store-item-days have no row (zero-sales question for T7/T8); Apr 16-30 2016 is +19.3% units per day versus Apr 1-15 (earthquake period, kept).

## 2026-11-14
Done: T4 Issue #17 is on the board for Ali and Leen. T4 paths (ZIP_PATH, LOCAL, SALES_SAMPLE, STORES_OUT, ITEMS_OUT, HOLIDAYS_OUT) added to src/config.py on main (branch raghad/config-t4, merged by Raghad with the bypass). Kaggle rules message sent to Fatima, Nour and Zahraa.
Decisions: Phase 1 gate moved from Nov 15 to Nov 22, because T4 started on Nov 13 and T5 to T9 need about 7-8 working days after it. ML gate moved from Nov 24 to Nov 28. DL phase stays Nov 25 to Dec 1 and overlaps the ML phase (a different pair, comparison after the Nov 28 ML gate). T5, T6 and T7 run in parallel after T4 merges. Dec 1, Dec 5 and Dec 15 are unchanged. T8 and T9 stay single tasks, with no extra prep tasks.
Open: T4 in progress. Kaggle confirmations pending from Fatima, Nour and Zahraa. T5, T6 and T7 Issues and pairs to be written when T4 merges. Official guidelines and pitch date not received.

## 2026-11-13
Done: Raw zip checked: 8 .csv.7z files, train is 474 MB. Unzip method (zipfile + py7zr, Colab local disk) tested and works. Full train.csv measured: 125,497,040 rows, 2013-01-01 to 2017-08-15, 54 stores, 4,036 items, 5.0 GB extracted, 7,795 negative unit_sales rows, 17.3% empty onpromotion. Ali and Leen accepted the Kaggle rules. T4 Issue and teammate message written.
Decisions: T4 window 2015-08-01 to 2017-07-31; about 12 stores; about 250 items chosen on the training part only (up to 2017-04-30); Ali drives with Leen as associate; extracted data stays on Colab local disk, never in Drive or GitHub.
Open: T4 in progress (Ali and Leen); notes/dataset-check.md still has unconfirmed lines (Leen updates them in T4); Phase 1 gate (Nov 15) will slip, new date to decide; T5/T6 pairs not decided; official guidelines not received; pitch date not confirmed.

## 2026-11-12
Done: T3 merged. Favorita locked, M5 runner-up. Raw data downloaded to restockai-raw. PLAYBOOK T4 steps 1-2 updated. Ali.md and nour.md moved into team/.
Decisions: every teammate accepts the Kaggle competition rules on their own account; data stays in the private Drive, never in GitHub. Store, item and row counts are not confirmed yet and will be confirmed in T4. The report says the method transfers, not the numbers.
Open: T4 (subsample) goes to Ali and Leen; unzip method still to verify.

## 2026-11-10
Done: T3 dataset comparison completed. Compared Corporación Favorita, Rossmann, and M5 Forecasting against the project requirements. Created notes/dataset-check.md, committed the changes, and pushed branch nour/T3-dataset-check.
Decisions: Corporación Favorita selected as the recommended dataset; M5 Forecasting selected as the runner-up. Rossmann does not meet the product-level sales requirement.
Open: resolved, see 2026-11-12.

## 2026-11-08
Done: T1 complete. Repo renamed to sic-project-restockai; README, .gitignore, folder skeleton, working rules; board with To do, In progress, Review, Done; main protected with one approval. Leen and Nour joined and merged their practice PRs (#6, #7).
Decisions: code in GitHub, data in shared Drive; one Issue per task; no Issue template file; final deadline Dec 15, feature freeze Dec 8 (provisional); LLM explanation layer is cut first if time runs short.
Open: 3 teammates (invited and accepted) still need their T2 practice cards; T3 dataset check to assign to Leen and Nour; Drive folders to create and share; official guidelines not received.

## 2026-11-07
Done: repo renamed, README and .gitignore written, working rules and shared paths added.
Decisions: code in GitHub, data in shared Google Drive; GitHub Issues and board for tracking.
Open: dataset not locked yet (task T3); teammates not invited yet.

