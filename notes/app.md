# T20 application (Issue #45)

## Framework and why
Streamlit, the Playbook default. No strong reason to change was found: it runs the existing Python code and the T19 `recommend_orders` function directly, gives tables, inputs, file upload and caching without a separate frontend or API, and could be built and tested in the time available.

## Architecture
- `app/streamlit_app.py`: application shell. Start page first, then a shared store/date bar and top navigation with two pages.
- `app/views/setup.py`: start page. The user browses to (or types the path of) the saved table, or chooses the STUB sample. Values set in environment variables fill its defaults; `RESTOCK_SKIP_SETUP=1` skips it (used by the tests).
- `app/views/orders.py`: Page 1, Recommended orders. `app/views/whatif.py`: Page 2, What-if planner.
- `app/logic.py`: loading and What-If calls, no Streamlit code, tested. `logic.load_orders` is the one loading function; it filters by date and store before display and the parquet reader pushes the filter down, so the 374,738-row table is never shown whole. Results are cached with `st.cache_data`, keyed on the path and the file's modification time.
- `app/present.py` and `app/scenario.py`: display formatting and What-If state (pure functions, tested).
- `app/theme.py`, `app/ui.py`, `app/assets/theme.css`, `.streamlit/config.toml`: design tokens, components and theme. Font: Inter, bundled in `app/static/fonts` (SIL Open Font License).
- What-If builds a stock table with one row per (date, store_nbr, item_nbr) and calls the existing `src.decision.recommend_orders` with the unchanged forecasts, the chosen policy and that stock table. No decision rule is copied. A T19 ValueError is shown as a message. q10, q50 and q90 are never changed.
- Tables are paginated (10, 25, 50 or 100 rows per page). Pagination only chooses which rows are drawn; What-If stock edits are keyed by item ID, so they stay when the page changes.

## How to run
1. `pip install -r requirements.txt`
2. From the repo root: `python -m streamlit run app/streamlit_app.py`
3. On the start page choose **Saved forecast table** and browse to `orders_v1.parquet` (or `orders_v1_explained.parquet`), or choose **STUB sample data**, then press **Open ReStock AI**.

Tests: `python -m pytest tests/test_app.py -q`.

## Where the real table is stored
`orders_v1.parquet` (T19 Stage B) is in Drive at restockai-work/outputs. Download it to a folder outside the repository. A file chosen with the browse button is copied to the computer's temporary folder, never into the repository. The real table is not committed.

## Acceptance checks
All five are automated in `tests/test_app.py` on the STUB. They were also checked by hand on the real table, locally.
1. Tomorrow's Orders: choosing a date and store shows exactly the matching rows.
2. What-If calculation: changing stock changes the recommendation, and the displayed order equals `recommend_orders` with the same inputs.
3. Forecast integrity: q10, q50 and q90 shown are identical to the source table.
4. Optional explanation: the app starts and works without the `explanation` column.
5. Error handling: invalid stock, a missing file or a table with missing columns gives a clear message, not a crash.

## Deployment approach and result
Not deployed. Raghad's Kaggle redistribution check: the real forecast table may not be uploaded to a hosting provider. Following the issue, the real table was not uploaded anywhere; the app was run locally on the real table and a screen recording of that run is the backup demo (saved in Drive, logged in DATA.md). Because nothing was hosted, the free-plan limits of Replit and Streamlit Community Cloud were not tested.

## Limitations
- DEMO assumptions: demonstration ordering policy (not optimized or validated), q50 is a median approximation and not a calibrated median, stock assumed 0 unless changed in the What-if planner, no savings or waste claims. These are shown at the top of every page.
- Promotion scenarios are not included (scope decision in Issue #45).
- What-If scenarios live in the browser session only; nothing is saved.
- Desktop-first: on a phone, tables scroll sideways.
- The STUB sample is artificial and must never appear in the report or slides as results.
- The explanation column is optional and not required.
