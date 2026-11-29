"""Reusable UI pieces: page header, KPI tiles with sparklines/meters, chart cards."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from html import escape
from typing import Iterable, Sequence

import plotly.graph_objects as go
import streamlit as st

from src import config as C

PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
                 "toImageButtonOptions": {"format": "png", "scale": 2}}


def page_header(title: str, subtitle: str, pills: Iterable[str] = ()) -> None:
    p = "".join(f'<span class="pill">{escape(x)}</span>' for x in pills)
    st.markdown(f'<div class="page-head"><div><h1>{escape(title)}</h1>'
                f'<div class="sub">{escape(subtitle)}</div></div><div>{p}</div></div>',
                unsafe_allow_html=True)


def sparkline_svg(values: Sequence[float], color: str = C.SERIES[0], w: int = 112, h: int = 34) -> str:
    v = [float(x) for x in values if x == x]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    rng = hi - lo or 1.0
    pts = [(i * (w - 6) / (len(v) - 1) + 3, h - 4 - (x - lo) / rng * (h - 8)) for i, x in enumerate(v)]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    lx, ly = pts[-1]
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true">'
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{color}" stroke="{C.SURFACE}" stroke-width="2"/></svg>')


def meter_html(share: float, target: float | None = None) -> str:
    s = max(0.0, min(1.0, share))
    t = f'<i style="left:{target * 100:.1f}%"></i>' if target is not None else ""
    return f'<div class="meter"><span style="width:{s * 100:.1f}%"></span>{t}</div>'


@dataclass
class Kpi:
    label: str
    value: str
    caption: str = ""
    delta: str | None = None
    delta_tone: str = "neutral"          # good | bad | neutral
    spark: Sequence[float] | None = None
    meter: float | None = None
    meter_target: float | None = None
    help: str = ""


def kpi_row(kpis: list[Kpi]) -> None:
    cards = []
    for k in kpis:
        arrow = ""
        if k.delta:
            arrow = f'<span class="delta {k.delta_tone}">{escape(k.delta)}</span>'
        visual = ""
        if k.spark is not None:
            visual = sparkline_svg(k.spark)
        meter = meter_html(k.meter, k.meter_target) if k.meter is not None else ""
        title = f' title="{escape(k.help)}"' if k.help else ""
        cards.append(
            f'<div class="kpi"{title}><div class="lab">{escape(k.label)}</div>'
            f'<div class="val">{escape(k.value)}</div>{meter}'
            f'<div class="row"><div class="cap">{arrow}{"<br>" if arrow and k.caption else ""}'
            f'{escape(k.caption)}</div>{visual}</div></div>')
    st.markdown(f'<div class="kpi-grid" style="--n:{len(cards)}">{"".join(cards)}</div>', unsafe_allow_html=True)


@contextmanager
def card(key: str, title: str, subtitle: str = ""):
    with st.container(border=False, key=f"card_{key}"):
        st.markdown(f'<div class="card-title">{escape(title)}</div>'
                    + (f'<div class="card-sub">{escape(subtitle)}</div>' if subtitle else ""),
                    unsafe_allow_html=True)
        yield


def chart(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, config=PLOTLY_CONFIG, key=key, theme=None)


def download(df, name: str, label: str = "Download CSV") -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv",
                       icon=":material/download:")


def tone(delta: float, higher_is_good: bool | None) -> str:
    if higher_is_good is None or delta == 0 or delta != delta:
        return "neutral"
    return "good" if (delta > 0) == higher_is_good else "bad"


def aging_table_view(tbl):
    """Vendor x aging bucket pivot, values converted to lakh with compact headers."""
    show = tbl.copy()
    ren = {b[2]: b[2].replace(" days", "") for b in C.AGING_BUCKETS}
    for c in list(ren) + ["Total"]:
        if c in show:
            show[c] = show[c] / 1e5
    return show.rename(columns=ren)


def aging_table_config(tbl):
    cols = [b[2].replace(" days", "") for b in C.AGING_BUCKETS]
    mx = float((tbl["Total"].max() if len(tbl) else 0) / 1e5 or 1)
    cfg = {c: st.column_config.NumberColumn(c, format="%.1f", width="small") for c in cols}
    cfg["Total"] = st.column_config.ProgressColumn("Total ₹ L", format="%.1f", min_value=0, max_value=mx)
    cfg["Invoices"] = st.column_config.NumberColumn("#", format="%d", width="small")
    cfg["Vendor"] = st.column_config.TextColumn("Vendor", width="medium")
    return cfg
