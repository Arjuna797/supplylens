"""Plotly chart builders. Every chart follows the same rules:
thin marks, 4 px rounded bar ends, 2 px lines, recessive grid, hover on every mark,
colour by role (categorical / sequential / status), values in INR crore."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src import config as C
from src.ui.theme import inr

CR = 1e7
SLOC_COLORS = dict(zip(C.STORAGE_LOCATIONS.values(), C.SERIES[:4]))
REASON_COLORS = {"Price variance": C.SERIES[0], "Quantity variance": C.SERIES[1],
                 "Price + Quantity": C.SERIES[2], "Manual block": C.SERIES[3]}


def _fig(height: int = 320, **layout) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(height=height, **layout)
    return fig


def _cr_axis(fig, axis="x", title="₹ crore"):
    getattr(fig, f"update_{axis}axes")(title_text=title, tickformat=",.0f", showgrid=True)


# --------------------------------------------------------------------------- inventory
def stock_by_plant_sloc(df: pd.DataFrame, height=320) -> go.Figure:
    fig = _fig(height, barmode="stack")
    order = df.groupby("PLANT")["VALUE"].sum().sort_values().index.tolist()
    for sloc, color in SLOC_COLORS.items():
        d = df[df["LGOBE"] == sloc].set_index("PLANT").reindex(order).fillna(0).reset_index()
        fig.add_bar(y=d["PLANT"], x=d["VALUE"] / CR, name=sloc, orientation="h",
                    marker=dict(color=color, line=dict(color=C.SURFACE, width=2)),
                    customdata=np.stack([d["VALUE"].map(inr), d["SKUS"]], axis=1),
                    hovertemplate="<b>%{y}</b> · " + sloc + "<br>%{customdata[0]} · %{customdata[1]} SKUs<extra></extra>")
    totals = df.groupby("PLANT")["VALUE"].sum().reindex(order)
    fig.add_scatter(y=order, x=totals / CR, mode="text", text=[inr(v) for v in totals], textposition="middle right",
                    textfont=dict(color=C.TEXT, size=12), showlegend=False, hoverinfo="skip")
    fig.update_xaxes(title_text="₹ crore", showgrid=True, range=[0, totals.max() / CR * 1.18])
    fig.update_layout(legend=dict(y=1.02))
    return fig


def stock_treemap(stock: pd.DataFrame, slow_mask: pd.Series, height=360) -> go.Figure:
    s = stock.assign(SLOW=np.where(slow_mask, stock["VALUE"], 0))
    g = s.groupby(["PLANT", "WGBEZ"], as_index=False).agg(VALUE=("VALUE", "sum"), SLOW=("SLOW", "sum"))
    g = g[g["VALUE"] > 0]
    p = g.groupby("PLANT", as_index=False)[["VALUE", "SLOW"]].sum()
    ids = list(p["PLANT"]) + list(g["PLANT"] + "/" + g["WGBEZ"])
    labels = list(p["PLANT"]) + list(g["WGBEZ"])
    parents = [""] * len(p) + list(g["PLANT"])
    values = list(p["VALUE"]) + list(g["VALUE"])
    share = list(p["SLOW"] / p["VALUE"]) + list(g["SLOW"] / g["VALUE"])
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        marker=dict(colors=share, colorscale=[[0, "#0e3d7e"], [0.5, "#338ced"], [1, "#cce3fd"]],
                    cmin=0, cmax=0.5, line=dict(color=C.SURFACE, width=2),
                    colorbar=dict(title=dict(text="Slow-moving<br>share", font=dict(size=11)),
                                  tickformat=".0%", thickness=10, len=0.8)),
        customdata=np.stack([[inr(v) for v in values], share], axis=1),
        texttemplate="<b>%{label}</b><br>%{customdata[0]}",
        hovertemplate="<b>%{label}</b><br>Stock %{customdata[0]}<br>Slow-moving %{customdata[1]:.1%}<extra></extra>",
        textfont=dict(color=C.TEXT), tiling=dict(pad=2), pathbar=dict(visible=False), root=dict(color="rgba(0,0,0,0)")))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0))
    return fig


def movement_buckets(df: pd.DataFrame, height=300) -> go.Figure:
    colors = ["#338ced", "#2370cd", C.STATUS["warning"], C.STATUS["serious"], C.STATUS["critical"]]
    fig = _fig(height)
    fig.add_bar(x=df["BUCKET"], y=df["VALUE"] / CR, marker=dict(color=colors[:len(df)]),
                text=[inr(v) for v in df["VALUE"]], textposition="outside", textfont=dict(color=C.TEXT),
                customdata=df["SKUS"],
                hovertemplate="<b>%{x}</b><br>%{text} · %{customdata} SKUs<extra></extra>", cliponaxis=False)
    fig.update_yaxes(title_text="₹ crore", showgrid=True)
    fig.update_xaxes(title_text="Days since last goods issue")
    return fig


def pareto(abc: pd.DataFrame, height=320) -> go.Figure:
    d = abc.sort_values("CONS_VAL", ascending=False).reset_index(drop=True)
    d["SKU_SHARE"] = (np.arange(len(d)) + 1) / len(d)
    fig = _fig(height)
    for cls in ["A", "B", "C"]:
        seg = d[d["ABC"] == cls]
        if seg.empty:
            continue
        # include the previous point so the segments join
        start = seg.index.min()
        seg = d.loc[max(start - 1, 0):seg.index.max()]
        n = (d["ABC"] == cls).sum()
        v = d.loc[d["ABC"] == cls, "CONS_VAL"].sum() / d["CONS_VAL"].sum()
        fig.add_scatter(x=seg["SKU_SHARE"] * 100, y=seg["CUM_SHARE"] * 100, mode="lines",
                        line=dict(color=C.ABC_COLORS[cls], width=2), fill="tozeroy",
                        fillcolor=_alpha(C.ABC_COLORS[cls], 0.22),
                        name=f"{cls} · {n} SKUs · {v:.0%} of value",
                        hovertemplate=f"Class {cls}<br>Top %{{x:.0f}}% of SKUs → %{{y:.1f}}% of value<extra></extra>")
    for th in C.ABC_THRESHOLDS:
        fig.add_hline(y=th * 100, line=dict(color=C.AXIS, width=1, dash="dot"))
    fig.update_xaxes(title_text="% of material-plant SKUs (ranked by 12-month consumption value)",
                     ticksuffix="%", range=[0, 100])
    fig.update_yaxes(title_text="Cumulative % of consumption value", ticksuffix="%", range=[0, 102], showgrid=True)
    fig.update_layout(hovermode="closest", legend=dict(y=1.02))
    return fig


def abc_xyz_heatmap(abc: pd.DataFrame, height=300) -> go.Figure:
    g = abc.groupby(["ABC", "XYZ"]).agg(V=("STOCK_VAL", "sum"), N=("MATNR", "size")).reset_index()
    rows, cols = ["A", "B", "C"], ["X", "Y", "Z"]
    z = np.zeros((3, 3))
    n = np.zeros((3, 3), dtype=int)
    for r in g.itertuples():
        z[rows.index(r.ABC), cols.index(r.XYZ)] = r.V / CR
        n[rows.index(r.ABC), cols.index(r.XYZ)] = r.N
    fig = _fig(height)
    xlab = ["X · stable", "Y · variable", "Z · erratic"]
    ylab = ["A · high value", "B · medium", "C · low value"]
    fig.add_heatmap(z=z, x=xlab, y=ylab, colorscale=[[0, "#0e3d7e"], [0.5, "#338ced"], [1, "#cce3fd"]],
                    xgap=3, ygap=3, showscale=False, customdata=n,
                    hovertemplate="<b>%{y} / %{x}</b><br>Stock ₹%{z:.1f} Cr · %{customdata} SKUs<extra></extra>")
    zmax = z.max() or 1
    for i in range(3):
        for j in range(3):
            dark = z[i, j] / zmax > 0.55
            fig.add_annotation(x=xlab[j], y=ylab[i], showarrow=False,
                               text=f"<b>₹{z[i, j]:.1f} Cr</b><br>{n[i, j]} SKUs",
                               font=dict(color="#0b0b0b" if dark else C.TEXT, size=12))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top")
    return fig


# --------------------------------------------------------------------------- generic
def _alpha(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{a})"


def hbar(df: pd.DataFrame, label: str, value: str, height=340, color=C.SERIES[0], money=True,
         xtitle="₹ crore", extra_hover: str = "") -> go.Figure:
    d = df.sort_values(value)
    x = d[value] / CR if money else d[value]
    text = [inr(v) for v in d[value]] if money else [f"{v:,.0f}" for v in d[value]]
    fig = _fig(height)
    fig.add_bar(y=d[label], x=x, orientation="h", marker=dict(color=color), text=text,
                textposition="outside", textfont=dict(color=C.TEXT, size=11), cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>%{text}" + extra_hover + "<extra></extra>",
                customdata=d.drop(columns=[label]).to_numpy() if extra_hover else None)
    fig.update_xaxes(title_text=xtitle, showgrid=True, range=[0, float(x.max()) * 1.22 if len(x) else 1])
    fig.update_yaxes(automargin=True)
    return fig


def line_trend(df: pd.DataFrame, x: str, y: str, height=280, color=C.SERIES[0], money=True,
               percent=False, target: float | None = None, target_label: str = "Target",
               name: str = "") -> go.Figure:
    fig = _fig(height, hovermode="x unified")
    yv = df[y] / CR if money else (df[y] * 100 if percent else df[y])
    fmt = "₹%{y:.1f} Cr" if money else ("%{y:.1f}%" if percent else "%{y:,.0f}")
    fig.add_scatter(x=df[x], y=yv, mode="lines+markers", line=dict(color=color, width=2),
                    marker=dict(size=8, color=color, line=dict(color=C.SURFACE, width=2)),
                    name=name or y, hovertemplate=fmt + "<extra></extra>", showlegend=False)
    if target is not None:
        fig.add_hline(y=target * 100 if percent else target, line=dict(color=C.TEXT_2, width=1, dash="dash"),
                      annotation_text=target_label, annotation_position="top left",
                      annotation_font=dict(color=C.TEXT_2, size=11))
    fig.update_xaxes(showspikes=True, spikecolor=C.AXIS, spikethickness=1, spikedash="solid", spikemode="across")
    fig.update_yaxes(showgrid=True, ticksuffix="%" if percent else "",
                     title_text="₹ crore" if money else "")
    return fig


def monthly_bars(df: pd.DataFrame, x: str, y: str, height=280, color=C.SERIES[0]) -> go.Figure:
    fig = _fig(height)
    fig.add_bar(x=df[x], y=df[y] / CR, marker=dict(color=color),
                customdata=[inr(v) for v in df[y]], hovertemplate="%{x|%b %Y}<br>%{customdata}<extra></extra>")
    fig.update_yaxes(title_text="₹ crore", showgrid=True)
    fig.update_xaxes(dtick="M1", tickformat="%b\n%y")
    return fig


# --------------------------------------------------------------------------- procurement
def delay_histogram(delays: pd.Series, height=280) -> go.Figure:
    bins = [(-999, -3, "Early >2 d"), (-2, -1, "Early 1-2 d"), (0, 0, "On date"), (1, 3, "Late 1-3 d"),
            (4, 7, "Late 4-7 d"), (8, 14, "Late 8-14 d"), (15, 30, "Late 15-30 d"), (31, 9999, "Late >30 d")]
    d = delays.round()
    counts = [int(((d >= lo) & (d <= hi)).sum()) for lo, hi, _ in bins]
    labels = [b[2] for b in bins]
    share = np.array(counts) / max(sum(counts), 1)
    fig = _fig(height)
    for name, color, idx in [("On time / early", C.SERIES[0], range(0, 3)), ("Late", C.SERIES[1], range(3, 8))]:
        fig.add_bar(x=[labels[i] for i in idx], y=[counts[i] for i in idx], name=name, marker=dict(color=color),
                    text=[f"{share[i]:.0%}" for i in idx], textposition="outside", textfont=dict(color=C.TEXT),
                    cliponaxis=False, hovertemplate="<b>%{x}</b><br>%{y:,} lines (%{text})<extra></extra>")
    fig.update_xaxes(title_text="First GR vs. PO delivery date", categoryorder="array", categoryarray=labels)
    fig.update_yaxes(title_text="PO lines", showgrid=True)
    fig.update_layout(legend=dict(y=1.02))
    return fig


def open_po_status(df: pd.DataFrame, height=280) -> go.Figure:
    colors = [C.STATUS["critical"], C.STATUS["serious"], C.STATUS["warning"], "#338ced", "#1b64be"]
    fig = _fig(height)
    fig.add_bar(x=df["STATUS"], y=df["VALUE"] / CR, marker=dict(color=colors),
                text=[inr(v) for v in df["VALUE"]], textposition="outside", textfont=dict(color=C.TEXT),
                customdata=df["LINES"], cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>%{text} · %{customdata} lines<extra></extra>")
    fig.update_yaxes(title_text="₹ crore", showgrid=True)
    return fig


def vendor_scatter(sc: pd.DataFrame, height=380) -> go.Figure:
    d = sc.dropna(subset=["OTD"]).copy()
    d = d[d["SPEND"] > 0]
    d["IMPORT"] = np.where(d["COUNTRY"] == "IN", "Domestic", "Import")
    fig = _fig(height, hovermode="closest")
    size_ref = max(d["OPEN_VAL"].max(), 1)
    for grp, color in [("Domestic", C.SERIES[0]), ("Import", C.SERIES[1])]:
        g = d[d["IMPORT"] == grp]
        fig.add_scatter(x=g["SPEND"] / CR, y=g["OTD"] * 100, mode="markers", name=grp,
                        marker=dict(color=color, size=10 + 26 * np.sqrt(g["OPEN_VAL"] / size_ref),
                                    opacity=0.85, line=dict(color=C.SURFACE, width=2)),
                        customdata=np.stack([g["VENDOR"], g["OPEN_VAL"].map(inr), g["AVG_DELAY"].round(1)], axis=1),
                        hovertemplate="<b>%{customdata[0]}</b><br>Spend ₹%{x:.1f} Cr · OTD %{y:.0f}%"
                                      "<br>Open PO %{customdata[1]} · avg delay %{customdata[2]} d<extra></extra>")
    worst = d.sort_values("OTD").head(4)
    for r in worst.itertuples():
        fig.add_annotation(x=r.SPEND / CR, y=r.OTD * 100, text=r.VENDOR.split(" ")[0] + " " + r.VENDOR.split(" ")[1],
                           showarrow=False, yshift=-16, font=dict(size=10, color=C.TEXT_2))
    fig.add_hline(y=90, line=dict(color=C.TEXT_2, width=1, dash="dash"), annotation_text="90% target",
                  annotation_position="top left", annotation_font=dict(color=C.TEXT_2, size=11))
    fig.update_xaxes(title_text="PO spend in period (₹ crore)", showgrid=True)
    fig.update_yaxes(title_text="On-time delivery %", ticksuffix="%", showgrid=True)
    fig.update_layout(legend=dict(y=1.02))
    return fig


# --------------------------------------------------------------------------- invoices
def aging_bars(df: pd.DataFrame, value="VALUE", count="COUNT", height=280) -> go.Figure:
    buckets = [b[2] for b in C.AGING_BUCKETS]
    d = df.groupby("AGING")[[value, count]].sum().reindex(buckets).fillna(0).reset_index()
    fig = _fig(height)
    fig.add_bar(x=d["AGING"], y=d[value] / CR, marker=dict(color=[C.AGING_COLORS[b] for b in buckets]),
                text=[inr(v) for v in d[value]], textposition="outside", textfont=dict(color=C.TEXT),
                customdata=d[count].astype(int), cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>%{text} · %{customdata} invoices<extra></extra>")
    fig.update_yaxes(title_text="₹ crore", showgrid=True)
    return fig


def aging_by_reason(df: pd.DataFrame, height=300) -> go.Figure:
    buckets = [b[2] for b in C.AGING_BUCKETS]
    fig = _fig(height, barmode="stack")
    for reason, color in REASON_COLORS.items():
        d = df[df["BLOCK_REASON"] == reason].set_index("AGING").reindex(buckets).fillna(0).reset_index()
        if d["VALUE"].sum() == 0:
            continue
        fig.add_bar(x=d["AGING"], y=d["VALUE"] / CR, name=reason,
                    marker=dict(color=color, line=dict(color=C.SURFACE, width=2)),
                    customdata=np.stack([d["VALUE"].map(inr), d["COUNT"].astype(int)], axis=1),
                    hovertemplate="<b>%{x}</b> · " + reason + "<br>%{customdata[0]} · %{customdata[1]} invoices<extra></extra>")
    fig.update_yaxes(title_text="₹ crore", showgrid=True)
    fig.update_layout(legend=dict(y=1.02))
    return fig


def grir_diverging(df: pd.DataFrame, height=300) -> go.Figure:
    buckets = [b[2] for b in C.AGING_BUCKETS]
    fig = _fig(height, barmode="relative")
    for typ, color in [("GR not invoiced", C.SERIES[0]), ("Invoiced, not received", "#eb6263")]:
        d = df[df["TYPE"] == typ].set_index("AGING").reindex(buckets).fillna(0).reset_index()
        fig.add_bar(x=d["AGING"], y=d["VALUE"] / CR, name=typ, marker=dict(color=color),
                    customdata=np.stack([d["VALUE"].map(inr), d["ITEMS"].astype(int)], axis=1),
                    hovertemplate="<b>%{x}</b> · " + typ + "<br>%{customdata[0]} · %{customdata[1]} PO items<extra></extra>")
    fig.add_hline(y=0, line=dict(color=C.AXIS, width=1))
    fig.update_yaxes(title_text="₹ crore (GR − IR)", showgrid=True)
    fig.update_layout(legend=dict(y=1.02))
    return fig


# --------------------------------------------------------------------------- ML
def forecast_chart(hist: pd.DataFrame, bt: pd.DataFrame, fc: pd.DataFrame, partial: tuple | None,
                   unit: str, height=360) -> go.Figure:
    fig = _fig(height, hovermode="x unified")
    band = pd.concat([fc[["MONTH", "P10", "P90"]]])
    fig.add_scatter(x=list(band["MONTH"]) + list(band["MONTH"][::-1]), y=list(band["P90"]) + list(band["P10"][::-1]),
                    fill="toself", fillcolor=_alpha(C.SERIES[1], 0.18), line=dict(width=0), mode="lines", name="80% interval",
                    hoverinfo="skip")
    fig.add_scatter(x=hist["MONTH"], y=hist["ACTUAL"], mode="lines+markers", name="Actual consumption",
                    line=dict(color=C.SERIES[0], width=2), marker=dict(size=7, color=C.SERIES[0]),
                    hovertemplate="Actual %{y:,.0f} " + unit + "<extra></extra>")
    if not bt.empty:
        fig.add_scatter(x=bt["MONTH"], y=bt["FORECAST"], mode="lines+markers", name="Back-test forecast",
                        line=dict(color=C.SERIES[2], width=2, dash="dot"), marker=dict(size=7, symbol="diamond"),
                        hovertemplate="Back-test %{y:,.0f} " + unit + "<extra></extra>")
    fig.add_scatter(x=fc["MONTH"], y=fc["FORECAST"], mode="lines+markers", name="Forecast",
                    line=dict(color=C.SERIES[1], width=2), marker=dict(size=8, color=C.SERIES[1]),
                    hovertemplate="Forecast %{y:,.0f} " + unit + "<extra></extra>")
    if partial:
        fig.add_scatter(x=[partial[0]], y=[partial[1]], mode="markers", name="Month-to-date actual",
                        marker=dict(size=10, color=C.SURFACE, line=dict(color=C.SERIES[0], width=2)),
                        hovertemplate="Month-to-date %{y:,.0f} " + unit + "<extra></extra>")
    fig.update_yaxes(title_text=f"Quantity ({unit})", showgrid=True, rangemode="tozero")
    fig.update_xaxes(showspikes=True, spikecolor=C.AXIS, spikethickness=1, spikemode="across")
    fig.update_layout(legend=dict(y=1.02))
    return fig


def wape_bars(metrics: dict, height=240) -> go.Figure:
    names = ["Gradient-boosted model"] + list(metrics["baselines"].keys())
    vals = [metrics["model_wape"]] + list(metrics["baselines"].values())
    colors = [C.SERIES[1]] + ["#474747"] * len(metrics["baselines"])
    d = sorted(zip(vals, names, colors), reverse=True)
    fig = _fig(height)
    fig.add_bar(y=[x[1] for x in d], x=[x[0] * 100 for x in d], orientation="h",
                marker=dict(color=[x[2] for x in d]), text=[f"{x[0]:.1%}" for x in d], textposition="outside",
                textfont=dict(color=C.TEXT), cliponaxis=False, hovertemplate="%{y}<br>WAPE %{x:.1f}%<extra></extra>")
    fig.update_xaxes(title_text="WAPE on 3-month holdout · lower is better", ticksuffix="%",
                     range=[0, max(vals) * 125], showgrid=True)
    return fig


def calibration(df: pd.DataFrame, height=280) -> go.Figure:
    fig = _fig(height, hovermode="closest")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=C.AXIS, dash="dash", width=1),
                    name="Perfect calibration", hoverinfo="skip")
    fig.add_scatter(x=df["predicted"], y=df["observed"], mode="lines+markers", name="Model",
                    line=dict(color=C.SERIES[0], width=2), marker=dict(size=9, line=dict(color=C.SURFACE, width=2)),
                    customdata=df["n"], hovertemplate="Predicted %{x:.0%} → observed %{y:.0%}<br>%{customdata} lines<extra></extra>")
    fig.update_xaxes(title_text="Predicted late probability", tickformat=".0%", range=[0, 0.85])
    fig.update_yaxes(title_text="Observed late rate", tickformat=".0%", range=[0, 0.85], showgrid=True)
    fig.update_layout(legend=dict(y=1.02))
    return fig


def anomaly_scatter(df: pd.DataFrame, height=360) -> go.Figure:
    fig = _fig(height, hovermode="closest")
    n = df[~df["IS_ANOMALY"]]
    a = df[df["IS_ANOMALY"]]
    y_n = (n["PRICE_VS_MEDIAN"].clip(-0.6, 2.0)) * 100
    y_a = (a["PRICE_VS_MEDIAN"].clip(-0.6, 2.0)) * 100
    fig.add_scattergl(x=n["BEDAT"], y=y_n, mode="markers", name="Normal PO line",
                      marker=dict(size=4, color="#5a6472", opacity=0.45), hoverinfo="skip")
    fig.add_scattergl(x=a["BEDAT"], y=y_a, mode="markers", name="Flagged by model",
                      marker=dict(size=9, color=C.STATUS["critical"], line=dict(color=C.SURFACE, width=1.5)),
                      customdata=np.stack([a["TXZ01"], a["VENDOR"], a["NETPR"].map(lambda v: f"₹{v:,.2f}"),
                                           a["EBELN"]], axis=1),
                      hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>PO %{customdata[3]} · "
                                    "price %{customdata[2]}<br>%{y:+.0f}% vs material median<extra></extra>")
    fig.update_yaxes(title_text="Price vs. material median (capped at +200%)", ticksuffix="%", showgrid=True)
    fig.update_xaxes(title_text="PO date")
    fig.update_layout(legend=dict(y=1.02))
    return fig
