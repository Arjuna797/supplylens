"""Procurement & vendor performance: spend, on-time delivery, open POs, scorecard."""
import pandas as pd
import streamlit as st

from src import config as C
from src.analytics import procurement as P
from src.ui import charts as ch
from src.ui import state
from src.ui.components import Kpi, card, chart, download, kpi_row, page_header, tone
from src.ui.theme import inr, pct

v = state.current_view()
m = state.get_model()
f, as_of = v.f, v.as_of

page_header("Procurement & vendors", "EKKO × EKPO × EKET × EKBE × LFA1",
            pills=[f"Period {f.date_from:%d %b %y} – {f.date_to:%d %b %y}", f"OTD tolerance {f.otd_tolerance} d"])

pp = v.po_period[v.po_period["LOEKZ"] == ""]
period = f.date_to - f.date_from
prev = v.po[(v.po["BEDAT"] >= f.date_from - period) & (v.po["BEDAT"] < f.date_from) & (v.po["LOEKZ"] == "")]
spend, spend_prev = pp["NETWR"].sum(), prev["NETWR"].sum()
o = P.otd(v.po, f.date_from, f.date_to, as_of, f.otd_tolerance)
op = P.open_po_kpis(v.po)
sm = P.spend_monthly(v.po_period)
om = P.otd_monthly(v.po[(v.po["EINDT"] >= f.date_from) & (v.po["EINDT"] <= f.date_to)], as_of, f.otd_tolerance)
d_sp = (spend / spend_prev - 1) if spend_prev else float("nan")

kpi_row([
    Kpi("PO spend", inr(spend), caption=f"{pp['EBELN'].nunique():,} POs · {len(pp):,} lines",
        delta=(f"{'▲' if d_sp >= 0 else '▼'} {abs(d_sp):.1%} vs prior period" if d_sp == d_sp else None),
        spark=sm["NETWR"].tolist()),
    Kpi("Active vendors", f"{pp['LIFNR'].nunique()}", caption=f"{(pp.groupby('VENDOR')['NETWR'].sum().nlargest(10).sum() / max(spend, 1)):.0%} of spend with top 10"),
    Kpi("On-time delivery", pct(o["otd"]), caption=f"{o['lines']:,} due lines · target 90%",
        meter=o["otd"] if o["otd"] == o["otd"] else 0, meter_target=0.9, spark=om["OTD"].tolist()),
    Kpi("Avg delay (late lines)", f"{o['avg_delay']:.1f} d", caption=f"{o['late']:,} late lines"),
    Kpi("Open PO value", inr(op["open_value"]), caption=f"{op['open_pos']} POs · {op['open_lines']} lines"),
    Kpi("Overdue open POs", inr(op["overdue_value"]), caption=f"{op['overdue_lines']} lines past delivery date",
        delta_tone="bad"),
])

c1, c2 = st.columns(2, gap="medium")
with c1, card("pr_spend_m", "Monthly PO spend", "Net PO value by PO creation month"):
    chart(ch.monthly_bars(sm, "MONTH", "NETWR", height=290))
with c2, card("pr_otd_m", "On-time delivery by month", "By delivery due month (EKET-EINDT) · dashed line = 90% target"):
    chart(ch.line_trend(om, "EINDT_MONTH", "OTD", money=False, percent=True, target=0.9,
                        target_label="Target 90%", height=290))

c3, c4 = st.columns(2, gap="medium")
with c3, card("pr_vendor", "Spend by vendor", "Top 15 vendors in the period"):
    chart(ch.hbar(P.spend_by(v.po_period, "VENDOR", top=15), "VENDOR", "SPEND", height=430))
with c4, card("pr_group", "Spend by material group", "All material groups in the filter"):
    chart(ch.hbar(P.spend_by(v.po_period, "WGBEZ"), "WGBEZ", "SPEND", height=430, color=C.SERIES[2]))

c5, c6 = st.columns(2, gap="medium")
with c5, card("pr_delay", "Delivery delay distribution", "First GR date minus PO delivery date, received lines"):
    chart(ch.delay_histogram(P.delay_distribution(v.po, f.date_from, f.date_to, as_of), height=290))
with c6, card("pr_open", "Open PO value by delivery status", "Open quantity × net price as of today"):
    chart(ch.open_po_status(P.open_po_status(v.po), height=290))

sc = P.vendor_scorecard(v.po, v.po_period, v.invoice_items, f.date_from, f.date_to, as_of, f.otd_tolerance)
with card("pr_scatter", "Vendor performance map", "Spend vs on-time delivery · bubble size = open PO value · labelled: lowest OTD"):
    chart(ch.vendor_scatter(sc, height=420))

with card("pr_score", "Vendor scorecard", "Sort any column · price variance = invoice price vs PO price (MIRO)"):
    show = sc[["VENDOR", "COUNTRY", "SPEND", "LINES", "DUE_LINES", "OTD", "AVG_DELAY", "PV_RATE", "PRICE_VAR",
               "OPEN_VAL"]].copy()
    show["OTD"] = show["OTD"] * 100
    show["PV_RATE"] = show["PV_RATE"] * 100
    for c in ["SPEND", "PRICE_VAR", "OPEN_VAL"]:
        show[c] = show[c] / 1e5
    st.dataframe(show, hide_index=True, width="stretch", height=420, column_config={
        "VENDOR": "Vendor", "COUNTRY": "Ctry",
        "SPEND": st.column_config.NumberColumn("Spend ₹ L", format="%.1f"),
        "LINES": st.column_config.NumberColumn("PO lines", format="%d"),
        "DUE_LINES": st.column_config.NumberColumn("Due lines", format="%d"),
        "OTD": st.column_config.ProgressColumn("OTD %", format="%.0f%%", min_value=0, max_value=100),
        "AVG_DELAY": st.column_config.NumberColumn("Avg delay d", format="%.1f"),
        "PV_RATE": st.column_config.NumberColumn("Inv. w/ price var %", format="%.0f%%"),
        "PRICE_VAR": st.column_config.NumberColumn("Price var ₹ L", format="%.2f"),
        "OPEN_VAL": st.column_config.NumberColumn("Open PO ₹ L", format="%.1f")})
    download(sc, "vendor_scorecard.csv")

with st.expander("Open purchase order lines", icon=":material/list_alt:"):
    o_lines = v.po[v.po["OPEN_VAL"] > 0][["EBELN", "EBELP", "VENDOR", "TXZ01", "PLANT", "BEDAT", "EINDT",
                                          "MENGE", "GR_QTY", "OPEN_QTY", "MEINS", "NETPR", "OPEN_VAL",
                                          "DAYS_OVERDUE"]].sort_values("DAYS_OVERDUE", ascending=False)
    o_lines = o_lines.assign(BEDAT=o_lines["BEDAT"].dt.date, EINDT=o_lines["EINDT"].dt.date)
    st.dataframe(o_lines, hide_index=True, width="stretch", height=360)
    download(o_lines, "open_po_lines.csv")
