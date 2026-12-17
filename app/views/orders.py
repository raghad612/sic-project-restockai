"""Recommended orders: the manager's daily workspace. Reads saved outputs only; trains nothing."""
import copy

import streamlit as st

from app import logic, present, ui
from app.context import PageContext
from app.present import UNIT_LABEL, fmt_num

QUICK_LABEL = {
    "all": ("Products reviewed", "kpi_all"),
    "order": ("Suggested orders", "kpi_order"),
    "no_order": ("No order needed", "kpi_none"),
    "perishable_order": ("Perishable with an order", "kpi_perish"),
}


FILTER_DEFAULTS = {"orders_quick": "all", "orders_search": "", "orders_groups": [], "orders_kind": "All",
                   "orders_sort": "group"}


def keep_filters():
    """Streamlit drops a widget's value when its page is not shown. The shell calls this on every run, whatever
    page is open, which writes each filter back into session state and so keeps it when the user returns."""
    for key, default in FILTER_DEFAULTS.items():
        st.session_state[key] = st.session_state.get(key, copy.copy(default))


def _set_quick(value):
    st.session_state["orders_quick"] = value


def clear_filters():
    st.session_state.update({k: copy.copy(v) for k, v in FILTER_DEFAULTS.items() if k != "orders_sort"})


def _tiles(counts, quick):
    cols = st.columns(4)
    numbers = {"all": counts["total"], "order": counts["to_order"], "no_order": counts["no_order"],
               "perishable_order": counts["perishable_order"]}
    for col, key in zip(cols, present.QUICK_FILTERS):
        label, name = QUICK_LABEL[key]
        active = quick == key
        with col:
            # the key suffix is the CSS hook for the selected tile (see theme.css)
            st.button(f"**{numbers[key]:,}**  \n{label}", key=f"{name}{'_active' if active else ''}",
                      on_click=_set_quick, args=(key,), width="stretch",
                      help=("Showing these products. Click again on 'Products reviewed' to see everything." if active
                            else f"Show only: {label.lower()}"))


def _detail(row, orders_has_note):
    unit = UNIT_LABEL[present.unit_of(row["family"])]
    q = present.basis_of(row["rule_used"])
    assumed = row["stock_source"] == "demo_zero"
    perishable = "Perishable" if bool(row["perishable"]) else "Non-perishable"
    note = ""
    if orders_has_note and isinstance(row.get("explanation"), str) and row["explanation"].strip():
        note = (f'<div class="rs-sec">Saved note</div><div class="rs-why">{ui.esc(row["explanation"])}</div>')
    st.html(
        f'<div class="rs-panel" role="region" aria-label="Details for item {ui.esc(row["item_nbr"])}">'
        f'<h3>Item {ui.esc(row["item_nbr"])}</h3>'
        f'<div class="meta">{ui.esc(present.pretty_family(row["family"]))} &middot; {perishable}</div>'
        f'<div class="rs-bigorder"><span class="n">{fmt_num(row["order_qty"])}</span><span class="u">{unit} suggested</span></div>'
        f'<div class="rs-why">{ui.esc(present.explain(row))}</div>'
        f'<div class="rs-sec">Expected demand range ({unit})</div>'
        f'{ui.range_bar(row["q10"], row["q50"], row["q90"], unit)}'
        f'<div class="rs-fine">Low and High are the lower and upper ends of what we expect to sell. '
        f'Actual sales can fall outside this range.</div>'
        f'<div class="rs-sec">How this was calculated</div>'
        f'<dl class="rs-kv"><dt>Ordering basis</dt><dd>{present.BASIS_NAME[q]}</dd>'
        f'<dt>{"Stock (assumed, not measured)" if assumed else "Stock on hand"}</dt><dd>{fmt_num(row["stock_on_hand"])} {unit}</dd>'
        f'<dt>Rounding</dt><dd>{"Up to whole units" if present.unit_of(row["family"]) == "count" else "None"}</dd></dl>'
        f'{note}</div>')


def render(ctx: PageContext) -> None:
    orders = ctx.orders
    counts = present.summarize(orders)
    assumed = (orders["stock_source"] == "demo_zero").all()

    h1, h2 = st.columns([1.1, 3], vertical_alignment="center")
    with h1:
        ui.page_head("Recommended orders", f"{counts['groups']} product groups")
    with h2:
        if assumed:
            ui.notice("info", "<b>Stock is assumed, not measured.</b> Every product is treated as having 0 in stock, so "
                              "suggested orders cover the full estimated demand. Try your own stock levels in the "
                              "<b>What-if planner</b>.")

    _tiles(counts, st.session_state["orders_quick"])

    groups = sorted(orders["family"].astype(str).unique(), key=present.pretty_family)
    f1, f2, f3, f4, f5 = st.columns([2.2, 2.6, 2.0, 2.4, 0.9], vertical_alignment="bottom")
    search = f1.text_input("Search", key="orders_search", placeholder="Item ID or product group",
                           icon=":material/search:")
    chosen = f2.multiselect("Product group", groups, key="orders_groups", format_func=present.pretty_family,
                            placeholder="All product groups")
    kind = f3.segmented_control("Type", present.KIND_OPTIONS, key="orders_kind", required=True)
    sort = f4.selectbox("Sort by", list(present.SORT_OPTIONS), key="orders_sort", format_func=present.SORT_OPTIONS.get)
    f5.button("Clear", on_click=clear_filters, icon=":material/filter_alt_off:", width="stretch",
              help="Remove all filters")

    quick = st.session_state["orders_quick"]
    shown = present.sort_orders(present.filter_orders(orders, quick, search, chosen, kind), sort).reset_index(drop=True)
    active = quick != "all" or search or chosen or kind != "All"
    st.html(f'<div class="rs-sub" role="status">Showing <b>{len(shown):,}</b> of {len(orders):,} products'
            f'{" (filters on)" if active else ""}.{"" if shown.empty else " Select a row to see why it was suggested."}</div>')

    if shown.empty:
        ui.empty_state("No products match these filters", "Remove a filter or search for a different item.")
        return

    filters_sig = hash((ctx.store, str(ctx.date), quick, search, tuple(chosen), kind, sort))
    rows, page_info = ui.page_slice(shown, "orders_pg", filters_sig)     # display only: one page of rows
    styled = ui.tint_column(present.orders_table(rows), "order", bold=True)
    sig = hash((filters_sig, page_info["page"], page_info["size"]))
    stock_label = "Stock (assumed)" if assumed else "Stock on hand"
    config = {
        "item": st.column_config.TextColumn("Item ID", pinned=True, width="small"),
        "group": st.column_config.TextColumn("Product group", width="medium"),
        "order": st.column_config.NumberColumn("Suggested order", format="%g", width="small",
                                               help="What to order. Count items are rounded up to whole units."),
        "unit": st.column_config.TextColumn("Unit", width=60),
        "q50": st.column_config.NumberColumn("Expected demand", format="%.1f", width="medium"),
        "q10": st.column_config.NumberColumn("Low estimate", format="%.1f", width="small",
                                             help="Lower end of expected demand"),
        "q90": st.column_config.NumberColumn("High estimate", format="%.1f", width="small",
                                             help="Upper end of expected demand"),
        "stock": st.column_config.NumberColumn(stock_label, format="%g", width="small"),
        "basis": st.column_config.TextColumn("Ordering basis", width="medium"),
    }
    table_kwargs = dict(hide_index=True, column_config=config, column_order=list(config), key=f"orders_table_{sig}",
                        on_select="rerun", selection_mode="single-row", row_height=36,
                        height=min(1000, 38 * (len(rows) + 1) + 4),
                        alt="Recommended orders by product. Select a row for details.")
    left, right = None, None
    selected = None
    state = st.session_state.get(f"orders_table_{sig}")
    if state and state.get("selection", {}).get("rows"):
        selected = state["selection"]["rows"][0]
    if selected is not None and selected < len(rows):
        left, right = st.columns([2.5, 1], gap="medium")
        with left:
            # the range is shown in the panel, so these two columns make room for the rest
            table_kwargs["column_order"] = [c for c in config if c not in ("q10", "q90")]
            st.dataframe(styled, **table_kwargs)
        with right:
            _detail(rows.iloc[selected], logic.has_explanation(shown))
    else:
        st.dataframe(styled, **table_kwargs)
    ui.pager("orders_pg", page_info)
