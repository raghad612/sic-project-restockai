"""ReStock AI design tokens and the one stylesheet. No Streamlit calls here (app/ui.py injects it).

The palette is fixed by the project brief. One colour means one thing:
purple = brand, selection, primary action; green = verified positive; amber = caution / review;
red = genuine error; blue = neutral information; greys = structure.
"""

from pathlib import Path

TOKENS = {
    # brand
    "purple": "#6B2191", "purple_interactive": "#7E2AA8", "purple_light": "#EFE3F6", "purple_subtle": "#F8F2FB",
    # text
    "text": "#1F2430", "text_secondary": "#3B4252", "text_supporting": "#667085", "text_disabled": "#98A2B3",
    # surfaces and borders
    "surface": "#FFFFFF", "muted": "#F7F8FA", "border": "#E4E7EC", "border_strong": "#CBD1DA",
    # status: (text, background, border)
    "success": ("#17713F", "#EDF8F1", "#B7E3C7"),
    "warning": ("#93560A", "#FFF8EB", "#F7D9A0"),
    "danger": ("#B42318", "#FEF3F2", "#FDC9C4"),
    "info": ("#175CD3", "#EFF6FF", "#C5DCFB"),
}

# Text/background pairs that carry information. tests/test_app.py checks every pair against WCAG AA (4.5:1).
# text_disabled is deliberately absent: it is only used for disabled controls, which WCAG exempts.
CONTRAST_PAIRS = [
    ("text", "surface"), ("text_secondary", "surface"), ("text_supporting", "surface"),
    ("text", "muted"), ("text_supporting", "muted"), ("purple", "surface"), ("purple", "purple_subtle"),
    ("purple", "purple_light"), ("surface", "purple"),
] + [(f"{k}.0", f"{k}.1") for k in ("success", "warning", "danger", "info")]


def color(name):
    """'purple' or 'success.1' (index into a status triple)."""
    base, _, idx = name.partition(".")
    value = TOKENS[base]
    return value[int(idx)] if idx else value


def _lin(c):
    c /= 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(fg, bg):
    """WCAG contrast ratio between two hex colours."""
    a, b = sorted((luminance(fg), luminance(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def _status_css():
    out = []
    for kind in ("success", "warning", "danger", "info"):
        t, bg, bd = TOKENS[kind]
        out.append(f".rs-{kind}{{color:{t};background:{bg};border-color:{bd};}}")
    return "\n".join(out)


def _root_css():
    T = TOKENS
    return f""":root {{
  --rs-purple:{T['purple']}; --rs-purple-i:{T['purple_interactive']}; --rs-purple-l:{T['purple_light']};
  --rs-purple-s:{T['purple_subtle']}; --rs-text:{T['text']}; --rs-text2:{T['text_secondary']};
  --rs-sup:{T['text_supporting']}; --rs-surface:{T['surface']};
  --rs-muted:{T['muted']}; --rs-border:{T['border']}; --rs-border-s:{T['border_strong']};
  --rs-radius:6px; --rs-radius-lg:8px;
}}
"""


def stylesheet():
    """Generated :root tokens + the static rules in assets/theme.css (which only use var(--rs-*))
    + the status colours, inserted where theme.css has the /*STATUS*/ marker."""
    static = (Path(__file__).parent / "assets" / "theme.css").read_text(encoding="utf8")
    return _root_css() + static.replace("/*STATUS*/", _status_css())
