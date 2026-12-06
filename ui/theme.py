"""
Visual design system for the dashboard: CSS, page headers, KPI cards,
callouts and small reusable components. Every page uses these helpers so
spacing, typography and colours stay consistent.
"""

from __future__ import annotations

import html

import streamlit as st
from streamlit.errors import StreamlitAPIException

from src.visualization import SEGMENT_COLORS

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #0b1020; --surface: #111a2e; --surface-2: #16213a; --border: #1f2c4a;
  --text: #e6eaf2; --muted: #8a94a8; --accent: #5b8cff; --accent-2: #9887ef;
}
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1529 0%, #0b1020 100%);
  border-right: 1px solid var(--border); }
[data-testid="stSidebarNav"] a span { font-weight: 500; }
h1, h2, h3 { letter-spacing: -0.01em; }

/* Page header */
.page-header { margin-bottom: 1.4rem; padding: 1.4rem 1.6rem; border-radius: 16px;
  background: radial-gradient(1200px 200px at 0% 0%, rgba(91,140,255,0.16), transparent 60%),
              radial-gradient(800px 200px at 100% 0%, rgba(152,135,239,0.14), transparent 60%),
              var(--surface);
  border: 1px solid var(--border); }
.page-eyebrow { color: var(--accent); font-size: 0.75rem; font-weight: 600; letter-spacing: 0.12em;
  text-transform: uppercase; margin-bottom: 0.35rem; }
.page-title { color: var(--text); font-size: 1.85rem; font-weight: 700; line-height: 1.2; margin: 0; }
.page-subtitle { color: var(--muted); font-size: 0.98rem; margin-top: 0.45rem; max-width: 900px; }

/* Section titles */
.section-title { color: var(--text); font-size: 1.15rem; font-weight: 600; margin: 1.6rem 0 0.2rem 0; }
.section-caption { color: var(--muted); font-size: 0.9rem; margin-bottom: 0.8rem; }

/* KPI cards */
.kpi-grid { display: grid; gap: 14px; margin: 0.4rem 0 1rem 0; }
.kpi-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 1rem 1.1rem; position: relative; overflow: hidden; min-height: 108px; }
.kpi-card::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px;
  background: linear-gradient(90deg, var(--accent), var(--accent-2)); opacity: 0.85; }
.kpi-label { color: var(--muted); font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; display: flex; gap: 6px; align-items: center; }
.kpi-help { cursor: help; color: var(--muted); border: 1px solid var(--border); border-radius: 50%;
  width: 16px; height: 16px; display: inline-flex; align-items: center; justify-content: center;
  font-size: 0.65rem; }
.kpi-value { color: var(--text); font-size: 1.7rem; font-weight: 700; margin-top: 0.35rem;
  font-variant-numeric: tabular-nums; }
.kpi-sub { color: var(--muted); font-size: 0.82rem; margin-top: 0.2rem; }

/* Callouts */
.callout { border-radius: 12px; padding: 0.9rem 1.1rem; margin: 0.6rem 0 1rem 0;
  background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--accent);
  color: var(--text); font-size: 0.93rem; line-height: 1.55; }
.callout.violet { border-left-color: var(--accent-2); }
.callout.warn { border-left-color: #d28e05; }
.callout b { color: #ffffff; }

/* Insight cards */
.insight-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 1rem 1.1rem; height: 100%; }
.insight-cat { color: var(--accent-2); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; }
.insight-value { color: var(--text); font-size: 1.5rem; font-weight: 700; margin: 0.2rem 0; }
.insight-title { color: var(--text); font-weight: 600; font-size: 0.98rem; margin-bottom: 0.25rem; }
.insight-text { color: var(--muted); font-size: 0.88rem; line-height: 1.5; }

/* Segment cards */
.seg-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 1.1rem 1.2rem; margin-bottom: 14px; }
.seg-head { display: flex; align-items: center; gap: 10px; margin-bottom: 0.4rem; }
.seg-dot { width: 12px; height: 12px; border-radius: 4px; flex-shrink: 0; }
.seg-name { color: var(--text); font-weight: 700; font-size: 1.05rem; }
.seg-meta { color: var(--muted); font-size: 0.82rem; margin-left: auto; }
.seg-stats { display: flex; gap: 22px; flex-wrap: wrap; margin: 0.5rem 0 0.6rem 0; }
.seg-stat span { display: block; color: var(--muted); font-size: 0.72rem; text-transform: uppercase;
  letter-spacing: 0.06em; }
.seg-stat b { color: var(--text); font-size: 1.05rem; font-variant-numeric: tabular-nums; }
.seg-text { color: var(--muted); font-size: 0.9rem; line-height: 1.5; }
.seg-actions { margin: 0.5rem 0 0 0; padding-left: 1.1rem; color: var(--text); font-size: 0.88rem; }
.seg-actions li { margin-bottom: 0.2rem; }

.badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
  font-weight: 600; border: 1px solid var(--border); background: var(--surface-2); color: var(--text); }
.sidebar-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 0.8rem 0.9rem; font-size: 0.84rem; color: var(--muted); line-height: 1.6; }
.sidebar-card b { color: var(--text); }
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 10px; }
div[data-testid="stTabs"] button p { font-weight: 600; }
</style>
"""


def apply_theme() -> None:
    """Inject the global stylesheet (call once per run, from app.py)."""
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    """HTML-escape any value before placing it in custom markup."""
    return html.escape(str(text))


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""<div class="page-header"><div class="page-eyebrow">{esc(eyebrow)}</div>
        <div class="page-title">{esc(title)}</div>
        {'<div class="page-subtitle">' + esc(subtitle) + '</div>' if subtitle else ''}</div>""",
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    st.markdown(f'<div class="section-title">{esc(title)}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{esc(caption)}</div>', unsafe_allow_html=True)


def kpi_row(cards: list[dict]) -> None:
    """
    Render KPI cards in one responsive row.
    Each card: {"label", "value", "sub" (optional), "help" (optional tooltip)}.
    """
    parts = []
    for c in cards:
        help_icon = (f'<span class="kpi-help" title="{esc(c["help"])}">?</span>'
                     if c.get("help") else "")
        sub = f'<div class="kpi-sub">{esc(c["sub"])}</div>' if c.get("sub") else ""
        parts.append(
            f'<div class="kpi-card"><div class="kpi-label">{esc(c["label"])}{help_icon}</div>'
            f'<div class="kpi-value">{esc(c["value"])}</div>{sub}</div>'
        )
    cols = f"repeat(auto-fit, minmax({160 if len(cards) > 4 else 200}px, 1fr))"
    st.markdown(f'<div class="kpi-grid" style="grid-template-columns:{cols}">{"".join(parts)}</div>',
                unsafe_allow_html=True)


def callout(text_html: str, variant: str = "") -> None:
    """Highlighted explanation box. `text_html` may contain simple <b> tags (trusted, static)."""
    st.markdown(f'<div class="callout {variant}">{text_html}</div>', unsafe_allow_html=True)


def insight_cards(insights, columns: int = 3) -> None:
    """Grid of Insight objects (from src.insights)."""
    for start in range(0, len(insights), columns):
        cols = st.columns(columns)
        for col, ins in zip(cols, insights[start:start + columns]):
            with col:
                st.markdown(
                    f'<div class="insight-card"><div class="insight-cat">{esc(ins.category)}</div>'
                    f'<div class="insight-value">{esc(ins.value)}</div>'
                    f'<div class="insight-title">{esc(ins.title)}</div>'
                    f'<div class="insight-text">{esc(ins.text)}</div></div>',
                    unsafe_allow_html=True,
                )
        st.write("")


def segment_badge(name: str, color: str | None = None) -> str:
    color = color or SEGMENT_COLORS.get(name.split(" (")[0], "#5b8cff")
    return (f'<span class="badge" style="border-color:{color};">'
            f'<span style="color:{color}">●</span> {esc(name)}</span>')


def fmt_money(x: float, decimals: int = 0) -> str:
    if abs(x) >= 1_000_000:
        return f"£{x / 1_000_000:.2f}M"
    if abs(x) >= 10_000:
        return f"£{x / 1_000:.1f}K"
    return f"£{x:,.{decimals}f}"


def fmt_int(x) -> str:
    return f"{int(x):,}"


PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def plot(fig) -> None:
    """Render a Plotly figure with consistent settings."""
    # theme=None keeps our own dark Plotly template instead of Streamlit's default.
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG)


def page_link(path: str, label: str) -> None:
    """
    Link to another page of the app. If the page is run on its own (outside
    app.py's navigation), show a plain hint instead of failing.
    """
    try:
        st.page_link(path, label=label, icon=":material/arrow_forward:")
    except (StreamlitAPIException, KeyError):  # KeyError: older Streamlit versions
        st.caption(f"→ {label} (open it from the sidebar)")
