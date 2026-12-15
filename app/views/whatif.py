"""What-if planner: change stock and ordering strategy, see the effect next to the original recommendation."""
import streamlit as st

from app import logic, present, scenario, ui
from app.context import PageContext
from app.present import UNIT_LABEL, fmt_num, fmt_signed
from src.decision import QUANTILES

MAX_EDITED_LISTED = 60     # the "Edited stock" popover lists at most this many products
FILTER_DEFAULTS = {"whatif_search": "", "whatif_kind": "All", "whatif_changed": False}


def _scenarios():
    return st.session_state.setdefault("scenarios", {})


def keep_filters():
    """Called by the shell on every run (see orders.keep_filters): keeps the filters while the other page is open."""
    for key, default in FILTER_DEFAULTS.items():
        st.session_state[key] = st.session_state.get(key, default)


# ---------- callbacks (they run before the script reruns) ----------
def _on_policy(scope, group, widget_key):
    sc = scenario.get_scenario(_scenarios(), scope)
    sc["policy"][group] = st.session_state[widget_key]


def _on_edit(scope, key, ids, baseline):
    sc = scenario.get_scenario(_scenarios(), scope)
    state = st.session_state.get(key) or {}
    sc["stock"], problems = scenario.fold_edits(sc["stock"], baseline, ids, state.get("edited_rows"),
                                                column="stock_on_hand")
    if problems:
        st.session_state["whatif_problems"] = problems
        sc["nonce"] += 1            # remount the grid so the rejected cell shows the kept value again


def _reset_item(scope, item):
    sc = scenario.get_scenario(_scenarios(), scope)
    sc["stock"].pop(item, None)
    sc["nonce"] += 1


def _reset_all(scope):
    sc = scenario.get_scenario(_scenarios(), scope)
    sc["stock"] = {}
    sc["policy"] = dict(sc["base_policy"])
    sc["nonce"] += 1
    for group, quantile in sc["base_policy"].items():
        st.session_state[f"pol_{group}_{scope}"] = quantile
    st.session_state["whatif_problems"] = []


# ---------- sections ----------
def _strategy(scope, sc, group, title, hint):
    key = f"pol_{group}_{scope}"
    original = sc["base_policy"][group]
    st.html(f'<div class="rs-sc-title">{ui.esc(title)}</div>')
    st.segmented_control(
        title, QUANTILES, key=key, default=sc["policy"][group], required=True,
        format_func=lambda q: present.BASIS_CHOICE[q] + (" (default)" if q == original else ""),
        on_change=_on_policy, args=(scope, group, key), label_visibility="collapsed", help=hint)
    chosen = st.session_state.get(key, sc["policy"][group])
    st.html(f'<div class="rs-blurb"><b>{present.BASIS_NAME[chosen]}.</b> {present.BASIS_BLURB[chosen]}</div>')


def _controls(scope, sc):
    with st.container(border=True, key="rs_card_scenario"):   # styled as a card (theme.css)
        col_perishable, col_other, col_reset = st.columns([2.2, 2.2, 1.2], vertical_alignment="top")
        with col_perishable:
            _strategy(scope, sc, "perishable", "Perishable products",
                      "Products flagged as perishable in the forecast data.")
        with col_other:
            _strategy(scope, sc, "nonperishable", "All other products",
                      "Everything not flagged as perishable.")
        with col_reset:
            st.html('<div class="rs-sc-title">Your scenario</div>')
            dirty = bool(sc["stock"]) or sc["policy"] != sc["base_policy"]
            st.button("Reset to original", key=f"resetall_{scope}", on_click=_reset_all, args=(scope,),
                      icon=":material/restart_alt:", disabled=not dirty, width="stretch",
                      help="Clears every stock edit and restores the ordering strategies of the saved recommendation.")
            st.html('<div class="rs-blurb">Saved for this store and date while this tab is open.</div>')


def _summary(frame):
    n = len(frame)
    changed = int((frame["status"] != "same").sum())
    up = int((frame["status"] == "up").sum())
    down = int((frame["status"] == "down").sum())
    totals = scenario.scenario_totals(frame)

    def stat(num, label, hot=False):
        return f'<div class="rs-stat{" hot" if hot else ""}"><div class="n">{num}</div><div class="l">{label}</div></div>'

    lines = []
    for unit, label in (("count", "Units"), ("kg", "Weight")):
        original, new = totals[unit]
        if original or new:
            lines.append(f"<b>{label}</b> {fmt_num(original)} → {fmt_num(new)} {UNIT_LABEL[unit]} "
                         f"({fmt_signed(new - original)})")
    if totals["mixed"]:
        lines.append(f"{totals['mixed']:,} mixed-unit products are not totalled")
    total_box = ('<div class="rs-stat"><div class="l"><b>Total ordered</b>, original → scenario<br>'
                 + "<br>".join(lines) + '</div></div>')
    st.html('<div class="rs-stats" role="group" aria-label="Scenario summary">'
            + stat(f'{changed}<span class="of"> of {n}</span>', "products with a different order", hot=changed > 0)
            + stat(f"▲ {up}", "orders increased")
            + stat(f"▼ {down}", "orders decreased")
            + total_box + '</div>')


def _edited_popover(container, full, sc, scope, baseline):
    edited = sorted(sc["stock"])
    with container.popover(f"Edited stock ({len(edited)})", icon=":material/edit_note:", width="stretch",
                           disabled=not edited, help="Products whose stock you changed"):
        lookup = full.set_index("item_nbr")
        for item in edited[:MAX_EDITED_LISTED]:
            col_text, col_button = st.columns([3, 1], vertical_alignment="center")
            col_text.markdown(f"**Item {item}** · {present.pretty_family(lookup.loc[item, 'family'])}  \n"
                              f"Stock {fmt_num(baseline[item])} → {fmt_num(sc['stock'][item])}")
            col_button.button("Reset", key=f"ri_{scope}_{item}_{sc['nonce']}", on_click=_reset_item,
                              args=(scope, item))
        if len(edited) > MAX_EDITED_LISTED:
            st.caption(f"Showing the first {MAX_EDITED_LISTED} of {len(edited):,} edited products.")


def _filters(full, sc, scope, baseline):
    """Draw the filter row and return (rows to show, whether any filter is on)."""
    col_search, col_kind, col_changed, col_edited = st.columns([2.4, 2.0, 1.8, 1.2], vertical_alignment="bottom")
    search = col_search.text_input("Search", key="whatif_search", placeholder="Item ID or product group",
                                   icon=":material/search:")
    kind = col_kind.segmented_control("Type", present.KIND_OPTIONS, key="whatif_kind", required=True)
    only_changed = col_changed.toggle("Show changed items only", key="whatif_changed",
                                      help="Hide products whose suggested order is the same as the original.")
    _edited_popover(col_edited, full, sc, scope, baseline)

    view = present.filter_orders(full, "all", search, (), kind)
    if only_changed:
        view = view[view["status"] != "same"]
    view = present.sort_orders(view, "group_item").reset_index(drop=True)
    return view, bool(str(search).strip()) or kind != "All" or only_changed


def _column_config():
    return {
        "item": st.column_config.TextColumn("Item ID", pinned=True, width="small"),
        "group": st.column_config.TextColumn("Product group", width="medium"),
        "unit": st.column_config.TextColumn("Unit", width="small"),
        "q50": st.column_config.NumberColumn("Expected demand", format="%.1f", width="small",
                                             help="Fixed forecast. Cannot be edited."),
        "stock_on_hand": st.column_config.NumberColumn(
            "Stock on hand", format="%g", min_value=0.0, required=True,
            width="small", help="Editable. Click a cell and type the stock you have. Must be 0 or more."),
        "basis": st.column_config.TextColumn("Ordering basis", width="small"),
        "original_order": st.column_config.NumberColumn("Original order", format="%g", width="small",
                                                        help="The recommendation on the Recommended orders page."),
        "new_order": st.column_config.NumberColumn("New order", format="%g", width="small"),
        "delta": st.column_config.NumberColumn("Difference", format="%g", width="small",
                                               help="New order minus original order. Negative = lower than the original; see Result."),
        "status": st.column_config.TextColumn("Result", width="small"),
    }


def _stock_editor(view, scope, sc, baseline):
    grid = present.whatif_table(view)
    ids = [int(i) for i in view["item_nbr"]]
    # Streamlit 1.68 identifies a fixed-size data_editor by its key plus the table schema and row count, and
    # keeps its edits when values change. Two different filtered row sets of equal size would therefore
    # share edit positions, so the key includes the item IDs shown. The nonce remounts the grid on resets.
    key = f"stock_editor_{scope}_{sc['nonce']}_{hash(tuple(ids))}"
    config = _column_config()
    st.data_editor(ui.tint_column(grid, "new_order"), key=key, hide_index=True, column_config=config,
                   column_order=list(config), disabled=[c for c in config if c != "stock_on_hand"],
                   row_height=36, height=min(1000, 38 * (len(grid) + 1) + 4), num_rows="fixed",
                   on_change=_on_edit, args=(scope, key, ids, baseline))


def render(ctx: PageContext) -> None:
    orders = ctx.orders
    scope = scenario.scope_key(ctx.store, ctx.date)
    base_policy = logic.saved_policy(orders)
    if base_policy is None:
        ui.notice("warning", "<b>The saved recommendations use mixed ordering strategies.</b> "
                             "The demonstration defaults are used as the original strategy here, so some products may "
                             "show a difference before you change anything.")
        base_policy = dict(logic.DEFAULT_POLICY)
    sc = scenario.get_scenario(_scenarios(), scope, base_policy)
    forecasts = logic.forecasts_of(orders)
    item_ids = [int(i) for i in forecasts["item_nbr"]]
    baseline = dict(zip(item_ids, orders["stock_on_hand"].astype(float)))

    ui.page_head("What-if planner", "Adjust your stock or ordering strategy and see how each suggested order changes. "
                 "Forecasts stay fixed, and the other page is never altered.")
    _controls(scope, sc)

    # Recompute from the saved forecasts. The only source of order quantities is recommend_orders.
    result, error = logic.run_whatif(forecasts, sc["policy"], scenario.stock_values(baseline, sc["stock"], item_ids))
    if error:
        ui.notice("danger", f"<b>The orders could not be recalculated.</b> {ui.esc(error)}")
        return
    comparison = scenario.compare_orders(orders, result)
    full = result.merge(comparison, on="item_nbr").assign(unit=lambda d: d["family"].map(present.unit_of))
    _summary(full)

    view, filters_on = _filters(full, sc, scope, baseline)

    for message in st.session_state.get("whatif_problems", []):
        ui.notice("danger", ui.esc(message))
    st.session_state["whatif_problems"] = []

    st.html(f'<div class="rs-sub" role="status">Showing <b>{len(view):,}</b> of {len(full):,} products'
            f'{" (filters on)" if filters_on else ""}. Edit the <b>Stock on hand</b> column; '
            f'edits stay with their product when you filter or sort.</div>')
    if view.empty:
        only_changed = st.session_state["whatif_changed"]
        ui.empty_state("No products to show",
                       "No products changed yet. Edit a stock value or an ordering strategy, or turn off 'Show changed items only'."
                       if only_changed else "No products match your search.")
        return
    rows, page_info = ui.page_slice(view, "whatif_pg", hash((scope, tuple(int(i) for i in view["item_nbr"]))))
    _stock_editor(rows, scope, sc, baseline)      # edits are keyed by item ID, so they stay when the page changes
    ui.pager("whatif_pg", page_info)
    if (orders["stock_source"] == "demo_zero").all():
        st.html('<div class="rs-fine">Starting stock is 0 for every product because stock is not measured yet.</div>')
