"""Small reusable HTML components for ReStock AI (icons, notices, chips, the demand-range bar).

All text passed in is escaped. Colour classes come from app/theme.py. Icons are inline outline SVGs
(24px grid, 2px stroke) so no external asset or font is loaded.
"""
import html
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
    style = {"background-color": theme.color("purple_subtle"), "color": theme.color("purple")}
    if bold:
        style["font-weight"] = "600"
    return frame.style.set_properties(subset=[column], **style)
