"""Small reusable HTML components for ReStock AI (icons, notices, chips, the demand-range bar).

All text passed in is escaped. Colour classes come from app/theme.py. Icons are inline outline SVGs
(24px grid, 2px stroke) so no external asset or font is loaded.
"""
import html
import math
from urllib.parse import quote

import streamlit as st

from app import theme
from app.present import fmt_num

_ICONS = {
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "alert": '<path d="M12 3 2.5 20h19L12 3Z"/><path d="M12 10v4.5M12 17.5h.01"/>',
    "flask": '<path d="M9 3h6M10 3v6L4.5 19a1.5 1.5 0 0 0 1.3 2.2h12.4a1.5 1.5 0 0 0 1.3-2.2L14 9V3"/><path d="M7.5 15h9"/>',
    "database": '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
    "error": '<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6M15 9l-6 6"/>',
    # Lucide-style outline icons (same 24px grid, 2px stroke) for the start page
    "package": '<path d="m7.5 4.3 9 5.2M21 8a2 2 0 0 0-1-1.7l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.7l7 4a2 2 0 0 0 2 0l7-4a2 2 0 0 0 1-1.7Z"/><path d="M3.3 7 12 12l8.7-5M12 22V12"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M2 14h4M10 8h4M18 16h4"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
}


def icon(name, size=16):
    """Icons are CSS masks (see icon_css), because Streamlit's HTML sanitizer strips inline <svg>."""
    return f'<span class="rs-i rs-i-{name}" style="width:{size}px;height:{size}px" aria-hidden="true"></span>'


def icon_css():
    rules = [".rs-i{display:inline-block;flex:none;background:currentColor;-webkit-mask-size:contain;mask-size:contain;"
             "-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;-webkit-mask-position:center;mask-position:center}"]
    for name, body in _ICONS.items():
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" '
               f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>')
        url = f'url("data:image/svg+xml,{quote(svg)}")'
        rules.append(f".rs-i-{name}{{-webkit-mask-image:{url};mask-image:{url}}}")
    return "\n".join(rules)


def esc(text):
    return html.escape(str(text))


def inject_css():
    st.html(f"<style>{theme.stylesheet()}\n{icon_css()}</style>")


def notice(kind, body_html, icon_name=None):
    """kind: info | warning | danger | success. body_html must already be safe (use esc())."""
    icon_name = icon_name or {"info": "info", "warning": "alert", "danger": "error", "success": "check"}[kind]
    role = "alert" if kind == "danger" else "note"
    st.html(f'<div class="rs-notice rs-{kind}" role="{role}">{icon(icon_name)}<div>{body_html}</div></div>')


def chip(kind, text, icon_name=None):
    ic = icon(icon_name, 14) if icon_name else ""
    cls = f" rs-{kind}" if kind else ""
    return f'<span class="rs-chip{cls}">{ic}{esc(text)}</span>'


def page_head(title, *parts):
    """parts are trusted markup (static text or numbers), not user data."""
    sub = " &middot; ".join(parts)
    st.html(f'<div class="rs-page-head"><h1>{esc(title)}</h1><span class="rs-sub">{sub}</span></div>')


def empty_state(title, body):
    st.html(f'<div class="rs-empty"><b>{esc(title)}</b>{esc(body)}</div>')


def range_bar(low, expected, high, unit_label):
    """Compact demand range: the band spans Low..High on a 0..High scale, the line marks Expected.
    Includes a text alternative, and the three numbers are printed under the bar, so nothing depends on
    colour or on seeing the graphic."""
    top = max(float(high), 1e-9) * 1.05

    def pct(value):
        return max(0.0, min(100.0, float(value) / top * 100))

    alt = (f"Demand range: low estimate {fmt_num(low)}, expected {fmt_num(expected)}, "
           f"high estimate {fmt_num(high)} {unit_label}. Actual sales can fall outside this range.")
    return (f'<div role="img" aria-label="{esc(alt)}">'
            f'<div class="rs-range"><div class="band" style="left:{pct(low):.1f}%;width:{max(pct(high) - pct(low), 1):.1f}%"></div>'
            f'<div class="mark" style="left:{pct(expected):.1f}%"></div></div>'
            f'<div class="rs-rangelab"><span>Low<b>{fmt_num(low)}</b></span>'
            f'<span style="text-align:center">Expected<b>{fmt_num(expected)}</b></span>'
            f'<span style="text-align:right">High<b>{fmt_num(high)}</b></span></div></div>')


def tint_column(frame, column, bold=False):
    """Styler that gives one table column the brand tint (used for the order quantity columns)."""
    style = {"background-color": theme.color("brand_subtle"), "color": theme.color("brand")}
    if bold:
        style["font-weight"] = "600"
    return frame.style.set_properties(subset=[column], **style)


# ---------- pagination (display only: it chooses which rows are drawn, never changes them) ----------
PAGE_SIZES = [10, 25, 50, 100]
DEFAULT_PAGE_SIZE = 25


def _set_page(key, page):
    st.session_state[f"{key}_page"] = page


def _set_size(key):
    st.session_state[f"{key}_size"] = st.session_state[f"{key}_size_w"]
    st.session_state[f"{key}_page"] = 1


def page_slice(frame, key, signature):
    """Return (rows of the current page, info) for a table. The page goes back to 1 whenever `signature`
    (store, date, filters, sort...) changes, and is kept inside the valid range."""
    size = st.session_state.get(f"{key}_size", DEFAULT_PAGE_SIZE)
    if st.session_state.get(f"{key}_sig") != signature:
        st.session_state[f"{key}_sig"] = signature
        st.session_state[f"{key}_page"] = 1
    pages = max(1, math.ceil(len(frame) / size))
    page = min(max(1, st.session_state.get(f"{key}_page", 1)), pages)
    st.session_state[f"{key}_page"] = page
    start = (page - 1) * size
    return frame.iloc[start:start + size], {"page": page, "pages": pages, "start": start, "size": size, "total": len(frame)}


def pager(key, info):
    """Draw the controls under a table: rows shown, rows per page, previous / next and the page number.
    Nothing is drawn when every row already fits on the smallest page."""
    total, page, pages, start, size = info["total"], info["page"], info["pages"], info["start"], info["size"]
    if total <= PAGE_SIZES[0]:
        return
    end = min(start + size, total)
    box = st.container(key=f"rs_pager_{key}")
    col_info, col_size, col_prev, col_page, col_next = box.columns([4, 1.3, .9, 1.1, .9], vertical_alignment="center")
    col_info.html(f'<div class="rs-sub" role="status">Rows <b>{start + 1:,}&ndash;{end:,}</b> of {total:,}</div>')
    st.session_state[f"{key}_size_w"] = size
    col_size.selectbox("Rows per page", PAGE_SIZES, key=f"{key}_size_w", on_change=_set_size, args=(key,),
                       label_visibility="collapsed", format_func=lambda n: f"{n} per page")
    col_prev.button("Previous", key=f"{key}_prev", icon=":material/chevron_left:", width="stretch",
                    disabled=page <= 1, on_click=_set_page, args=(key, page - 1))
    col_page.html(f'<div class="rs-pageno">Page <b>{page}</b> of {pages}</div>')
    col_next.button("Next", key=f"{key}_next", icon=":material/chevron_right:", width="stretch",
                    disabled=page >= pages, on_click=_set_page, args=(key, page + 1))
