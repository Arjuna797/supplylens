"""Visual system: Plotly template, CSS, number formatting."""
from __future__ import annotations

import math

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src import config as C

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'


def register_plotly_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=FONT, size=12, color=C.TEXT_2),
        paper_bgcolor=C.SURFACE, plot_bgcolor=C.SURFACE,
        colorway=C.SERIES,
        margin=dict(l=10, r=14, t=10, b=10),
        xaxis=dict(gridcolor=C.GRID, linecolor=C.AXIS, zerolinecolor=C.AXIS, tickcolor=C.AXIS,
                   showgrid=False, ticks="", automargin=True, title=dict(font=dict(color=C.TEXT_2), standoff=8)),
        yaxis=dict(gridcolor=C.GRID, linecolor=C.AXIS, zerolinecolor=C.AXIS, showline=False,
                   gridwidth=1, ticks="", automargin=True, title=dict(font=dict(color=C.TEXT_2), standoff=8)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    font=dict(color=C.TEXT_2), bgcolor="rgba(0,0,0,0)", title=dict(text="")),
        hoverlabel=dict(bgcolor="#232323", bordercolor="#3a3a3a", font=dict(color=C.TEXT, family=FONT)),
        bargap=0.28, barcornerradius=4,
        colorscale=dict(sequential=[[i / (len(C.SEQ_BLUE) - 1), c] for i, c in enumerate(C.SEQ_BLUE)]),
    )
    pio.templates["mm_dark"] = t
    pio.templates.default = "mm_dark"


CSS = f"""
<style>
:root {{ --surface:{C.SURFACE}; --page:{C.PAGE}; --ink:{C.TEXT}; --ink2:{C.TEXT_2};
        --grid:{C.GRID}; --good:{C.GOOD_TEXT}; --bad:{C.BAD_TEXT}; --accent:{C.SERIES[0]}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
[class*="st-key-card"] {{ background: var(--surface); border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.07) !important; padding: 14px 16px 6px 16px; }}
.card-title {{ font-size: 0.95rem; font-weight: 600; color: var(--ink); margin: 0 0 2px 0; }}
.card-sub {{ font-size: 0.78rem; color: var(--ink2); margin: 0 0 6px 0; }}
.page-head {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px;
    margin-bottom: 14px; flex-wrap: wrap; }}
.page-head h1 {{ font-size: 1.65rem; margin: 0; padding: 0; color: var(--ink); }}
.page-head .sub {{ color: var(--ink2); font-size: 0.85rem; margin-top: 4px; }}
.pill {{ display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.72rem;
    border: 1px solid rgba(255,255,255,0.12); color: var(--ink2); margin-left: 6px; }}
.kpi-grid {{ display:grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: 12px;
    margin: 4px 0 16px 0; }}
@media (max-width: 1200px) {{ .kpi-grid {{ grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); }} }}
.kpi {{ background: var(--surface); border-radius: 14px; padding: 14px 16px 12px 16px;
    border: 1px solid rgba(255,255,255,0.07); display:flex; flex-direction:column; gap: 4px; min-height: 132px; }}
.kpi .lab {{ font-size: 0.78rem; color: var(--ink2); text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi .val {{ font-size: clamp(1.3rem, 1.9vw, 1.75rem); font-weight: 650; color: var(--ink); line-height: 1.15; }}
.kpi .row {{ display:flex; justify-content:space-between; align-items:flex-end; gap: 8px; margin-top:auto; }}
.kpi .cap {{ font-size: 0.76rem; color: var(--ink2); line-height: 1.35; }}
.kpi .delta {{ font-size: 0.8rem; font-weight: 600; }}
.kpi .delta.good {{ color: var(--good); }} .kpi .delta.bad {{ color: var(--bad); }}
.kpi .delta.neutral {{ color: var(--ink2); }}
.meter {{ height: 6px; background: var(--grid); border-radius: 4px; position: relative; margin: 6px 0 2px 0; }}
.meter > span {{ position:absolute; left:0; top:0; bottom:0; border-radius: 4px; background: var(--accent); }}
.meter > i {{ position:absolute; top:-3px; bottom:-3px; width:2px; background: var(--ink2); }}
.legend-dot {{ display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:5px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid rgba(255,255,255,0.06); }}
[data-testid="stSidebar"] .sb-brand {{ font-weight: 700; font-size: 1.05rem; color: var(--ink); }}
[data-testid="stSidebar"] .sb-sub {{ color: var(--ink2); font-size: 0.78rem; margin-bottom: 8px; }}
div[data-testid="stDataFrame"] {{ border-radius: 10px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- formatting
def inr(x: float, digits: int = 1) -> str:
    """Indian-style currency: ₹ 12.3 Cr / ₹ 4.5 L / ₹ 12,345."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    sign = "-" if x < 0 else ""
    a = abs(x)
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:,.{digits}f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:,.{digits}f} L"
    return f"{sign}₹{a:,.0f}"


def pct(x: float, digits: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.{digits}f}%"


def num(x: float) -> str:
    return f"{x:,.0f}"
