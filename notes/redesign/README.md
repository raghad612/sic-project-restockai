# ReStock AI UI redesign (T20)

Screenshots: `before/` (original prototype) and `after/` (redesign, six viewports + detail panel + methodology panel).
They were taken from the real saved forecast table. Check the Kaggle redistribution decision before committing them.

## UX audit of the prototype
| Problem | Principle | Fix |
|---|---|---|
| One large amber DEMO block above every page; limits repeated on each view | Cognitive load, signal vs noise | Compact "Demo mode" and data-status chips; one contextual stock notice; full disclosure in a "How recommendations work" panel |
| Empty sidebar took 300px that tables need | Layout efficiency | Top navigation, no sidebar; persistent Store and Order date bar |
| Dates shown as `2017-07-31`, labelled like a real "tomorrow" | Match with the real world | "Monday, 31 July 2017" under the label *Order date* |
| No overview, no prioritisation | Visibility of system status | Four summary tiles that double as filters |
| 4-6 decimals, header jargon (`q10`, "Rule used", "T19", file names) | Plain language | 1-decimal display, units, "Ordering basis", no internals in primary views |
| Suggested order was just another column | Visual hierarchy | Second column after the product, tinted, with unit |
| No search or filters; 201 rows to scan | Hick's law, efficiency | Search, group, type, sort, quick filters, result count, Clear |
| What-If had two big tables and forced memory between them | Recognition over recall | One editable table: forecast, stock (editable), original order, new order, difference, result |
| What-If edits were keyed to row position and lost on rerun | Error prevention | Edits keyed by item ID, kept per store and date, individual and full reset |
| No explanation of a quantity | Explainability | Deterministic sentence from the row's own values in a detail panel |

## Main decisions
- **Navigation:** two pages do not justify a sidebar, so top navigation ("Recommended orders", "What-if planner") plus a context bar that both pages share.
- **Colour (updated Dec 15, pending team approval):** premium dashboard palette. Deep navy = brand, structure and selection; emerald = the single accent (primary button, active page and tile); white cards with soft shadows on a white page; amber = demo and STUB caution; blue = neutral info (assumed stock); red only for real errors. No colour is used for "high" or "low" orders. Direction is always shown with text and arrows. Every text colour pair passes WCAG AA (checked in tests). The official purple logo files are unchanged; the app uses navy copies (`logo_navy.svg`, `favicon_navy.png`).
- **Start page:** a hero section and two cards (forecast data, optional Ask What-If) replace typing environment variables before running.
- **Pagination:** both tables show 25 rows per page by default (10/25/50/100), with Previous / Next under the table.
- **Demand range:** shown as a bar (band = Low to High, line = Expected) only in the detail panel, with the three numbers printed and a text alternative. The table keeps Low/Expected/High as sortable numbers.
- **Units:** kg and unit items are never added together. What-if totals are split by unit type; mixed-unit items are not totalled.
- **Honesty:** nothing invented (no names, prices, stock, savings). Stock is labelled *assumed* wherever `stock_source == demo_zero`; sample data is labelled in a chip and a banner.

## Files
- `app/streamlit_app.py` shell, context bar, navigation. `app/views/orders.py`, `app/views/whatif.py` pages.
- `app/present.py` formatting, explanations, filters (pure). `app/scenario.py` What-if state (pure). `app/logic.py` unchanged.
- `app/theme.py` tokens, WCAG helper, stylesheet. `app/ui.py` small HTML components and the table pager. `app/assets/logo_navy.svg`. `.streamlit/config.toml` theme and font.
- `app/views/setup.py` start page.
- `tests/test_app.py` extended (12 new checks).

## Known limitations
- Tables are Streamlit's canvas grids. They are fast, sortable and keyboard navigable, but screen readers get less than from a native HTML table.
- On a phone the nav collapses into Streamlit's menu and tables scroll sideways. The app is desktop-first.
- Scenarios live in the browser session only (cleared when the tab closes). Nothing is saved or submitted.
- Inter is bundled in `app/static/fonts` (SIL Open Font License) and served by the app, so no external font request is made.
