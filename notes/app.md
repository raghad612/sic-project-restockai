# T20 application (draft, local only)

Framework: Streamlit (the Playbook default; no reason found to change). Files: `app/logic.py` (loading and What-If, no Streamlit code, tested), `app/present.py` and `app/scenario.py` (display and scenario helpers, tested), `app/streamlit_app.py` (shell, store/date bar, navigation), `app/views/` (the two pages), `app/theme.py` and `app/ui.py` (design tokens and components), `.streamlit/config.toml` (theme), `tests/test_app.py`. Design notes and screenshots: `notes/redesign/README.md`.

Run from the repo root: `pip install -r requirements.txt` then `streamlit run app/streamlit_app.py`.
Real table: set `RESTOCK_ORDERS_PATH` to the local `orders_v1.parquet` (kept outside Git). Without it the app shows a table labelled STUB (fake numbers, seed 42, about 200 rows).

Architecture: one loading function (`logic.load_orders`) filters by date and store before display; the parquet reader pushes the filter down. What-If builds a stock table with one row per (date, store_nbr, item_nbr) and calls the existing `src.decision.recommend_orders`. Forecast columns are never changed. A T19 ValueError is shown as an error message.

Tests: `python -m pytest tests/test_app.py -q` (37 checks: the five acceptance checks on the STUB, presentation, scenario, WCAG contrast, data validation, callbacks and app smoke tests).
Deployment: not done. Local run only. Public hosting needs Raghad's Kaggle redistribution decision first.
Limitations: DEMO policy and zero default stock; promotion scenarios are not included (scope decision in issue #45); explanation column is optional and not required.
