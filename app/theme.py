"""ReStock AI design tokens and the one stylesheet. No Streamlit calls here (app/ui.py injects it).

Visual identity: premium fintech dashboard. Deep navy = brand, structure, selection; charcoal = text;
emerald = the single accent (primary action, active state); white cards on a cool light-grey canvas.
Status colours keep one meaning each: green = verified positive, amber = caution / review,
red = genuine error, blue = neutral information.
"""

from pathlib import Path

TOKENS = {
    # brand (navy) and accent (emerald)
    "brand": "#0B1F3A", "brand_interactive": "#1D3A66", "brand_light": "#E6ECF5", "brand_subtle": "#F3F6FA",
    "brand_deep": "#050E1F",
    "accent": "#047857", "accent_bright": "#10B981", "accent_light": "#E7F6EF",
    # text
    "text": "#0F172A", "text_secondary": "#334155", "text_supporting": "#556274", "text_disabled": "#94A3B8",
    # surfaces and borders
    "surface": "#FFFFFF", "canvas": "#FFFFFF", "muted": "#F7F8FA", "border": "#E2E8F0", "border_strong": "#CBD5E1",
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
    ("text", "muted"), ("text_supporting", "muted"), ("brand", "surface"), ("brand", "brand_subtle"),
    ("brand", "brand_light"), ("surface", "brand"), ("surface", "brand_deep"), ("text", "canvas"),
    ("accent", "surface"), ("accent", "accent_light"), ("surface", "accent"), ("text_secondary", "canvas"),
    ("text_supporting", "canvas"),
] + [(f"{k}.0", f"{k}.1") for k in ("success", "warning", "danger", "info")]


def color(name):
    """'brand' or 'success.1' (index into a status triple)."""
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
  --rs-brand:{T['brand']}; --rs-brand-i:{T['brand_interactive']}; --rs-brand-l:{T['brand_light']};
  --rs-brand-s:{T['brand_subtle']}; --rs-brand-d:{T['brand_deep']};
  --rs-accent:{T['accent']}; --rs-accent-b:{T['accent_bright']}; --rs-accent-l:{T['accent_light']};
  --rs-text:{T['text']}; --rs-text2:{T['text_secondary']}; --rs-sup:{T['text_supporting']};
  --rs-surface:{T['surface']}; --rs-canvas:{T['canvas']}; --rs-muted:{T['muted']};
  --rs-border:{T['border']}; --rs-border-s:{T['border_strong']};
  --rs-font:"Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --rs-radius:10px; --rs-radius-lg:16px;
  --rs-shadow:0 1px 2px rgba(15,23,42,.04), 0 2px 8px rgba(15,23,42,.04);
  --rs-shadow-md:0 1px 3px rgba(15,23,42,.06), 0 8px 24px rgba(15,23,42,.07);
  --rs-shadow-lg:0 4px 8px rgba(15,23,42,.05), 0 20px 48px rgba(15,23,42,.12);
  --rs-grad:linear-gradient(135deg, {T['brand_interactive']} 0%, {T['brand']} 55%, {T['brand_deep']} 100%);
  --rs-grad-accent:linear-gradient(135deg, #059669 0%, {T['accent']} 100%);
  --rs-ease:cubic-bezier(.2,.7,.2,1);
}}
"""


def stylesheet():
    """Generated :root tokens + the static rules in assets/theme.css (which only use var(--rs-*))
    + the status colours, inserted where theme.css has the /*STATUS*/ marker."""
    static = (Path(__file__).parent / "assets" / "theme.css").read_text(encoding="utf8")
    return _root_css() + static.replace("/*STATUS*/", _status_css())
