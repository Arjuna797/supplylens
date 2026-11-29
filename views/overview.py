"""Executive overview - the one-page MM cockpit (KPI tiles + the four core visuals)."""
import pandas as pd
import streamlit as st

from src import config as C
from src.analytics import inventory as I
from src.analytics import invoices as V
from src.analytics import procurement as P
from src.ui import charts as ch
from src.ui import state
from src.ui.components import Kpi, aging_table_config, aging_table_view, card, chart, kpi_row, page_header, tone
from src.ui.theme import inr, pct

v = state.current_view()
m = state.get_model()
f, as_of = v.f, v.as_of
ekbe = m.tables["EKBE"]

page_header("Inventory & Procurement Cockpit",
            f"{C.COMPANY_NAME} · Company code {C.COMPANY_CODE} · all values in {C.CURRENCY}",
            pills=[f"As of {as_of:%d %b %Y}", f"Period {f.date_from:%d %b %y} – {f.date_to:%d %b %y}",
                   f"{len(f.plants)} plant(s)"])

# ------------------------------------------------------------------ KPIs
sk = I.stock_kpis(v.stock, f.slow_days)
sh = I.stock_value_history(v.stock, v.movements, as_of)
period = f.date_to - f.date_from
o_now = P.otd(v.po, f.date_from, f.date_to, as_of, f.otd_tolerance)
o_prev = P.otd(v.po, f.date_from - period, f.date_from - pd.Timedelta(days=1), as_of, f.otd_tolerance)
otd_m = P.otd_monthly(v.po, as_of, f.otd_tolerance).tail(12)
op = P.open_po_kpis(v.po)
oph = P.open_po_history(v.po, ekbe, as_of)
gk = V.grir_kpis(v.grir)
gh = V.grir_history(v.po, ekbe, as_of)

d_stock = sh["VALUE"].iloc[-1] - sh["VALUE"].iloc[-2] if len(sh) > 1 else 0
d_otd = (o_now["otd"] - o_prev["otd"]) if o_prev["lines"] else float("nan")
d_open = oph["VALUE"].iloc[-1] - oph["VALUE"].iloc[-2] if len(oph) > 1 else 0
d_grir = gh["VALUE"].iloc[-1] - gh["VALUE"].iloc[-2] if len(gh) > 1 else 0
prev_me = sh["DATE"].iloc[-2] if len(sh) > 1 else as_of

kpi_row([
    Kpi("Total stock value", inr(sk["total_value"]),
        caption=f"{sk['sku_count']:,} SKUs on hand · 12-month trend",
        delta=f"{'▲' if d_stock >= 0 else '▼'} {inr(abs(d_stock))} vs {prev_me:%b}",
        delta_tone=tone(d_stock, False), spark=sh["VALUE"].tolist(),
        help="Σ (unrestricted + quality inspection + blocked qty) × MBEW price (MARD × MBEW)"),
    Kpi("Slow-moving stock", pct(sk["slow_pct"]),
        caption=f"{inr(sk['slow_value'])} · {sk['slow_count']} SKUs with no issue in {f.slow_days} d · target ≤ 10%",
        meter=sk["slow_pct"], meter_target=0.10,
        delta_tone="bad" if sk["slow_pct"] > 0.10 else "good",
        help="Stock value with no goods issue (mvt 261/201/601) within the threshold ÷ total stock value"),
    Kpi("Vendor on-time delivery", pct(o_now["otd"]),
        caption=f"{o_now['lines']:,} due PO lines · monthly trend",
        delta=(f"{'▲' if d_otd >= 0 else '▼'} {abs(d_otd) * 100:.1f} pp vs prior period" if d_otd == d_otd else None),
        delta_tone=tone(d_otd, True), spark=otd_m["OTD"].tolist(),
        help="First GR date (EKBE) ≤ delivery date (EKET-EINDT) + tolerance; due but unreceived lines count as late"),
    Kpi("Open PO value", inr(op["open_value"]),
        caption=f"{op['open_lines']:,} lines · {inr(op['overdue_value'])} overdue",
        delta=f"{'▲' if d_open >= 0 else '▼'} {inr(abs(d_open))} vs {prev_me:%b}", delta_tone="neutral",
        spark=oph["VALUE"].tolist(), help="Σ (PO qty − GR qty) × net price for items not delivery-completed / deleted"),
    Kpi("GR/IR balance", inr(gk["net"]),
        caption=f"{gk['items']:,} open items · {inr(gk['over_90'])} older than 90 d",
        delta=f"{'▲' if d_grir >= 0 else '▼'} {inr(abs(d_grir))} vs {prev_me:%b}",
        delta_tone=tone(d_grir, False), spark=gh["VALUE"].tolist(),
        help="Σ GR value − Σ IR value per PO item (EKBE VGABE 1 vs 2)"),
])

# ------------------------------------------------------------------ row 1
c1, c2 = st.columns(2, gap="medium")
with c1, card("ov_stock", "Stock by plant and storage location", "Valuated stock (unrestricted + QI + blocked)"):
    chart(ch.stock_by_plant_sloc(I.by_plant_sloc(v.stock)))
with c2, card("ov_abc", "ABC analysis", "Pareto of 12-month consumption value · A = top 80%, B = next 15%, C = last 5%"):
    abc = I.abc_xyz(v.stock, v.movements, as_of)
    chart(ch.pareto(abc))

# ------------------------------------------------------------------ row 2
c3, c4 = st.columns(2, gap="medium")
with c3, card("ov_spend", "PO spend by vendor", f"Top 10 vendors · PO value created {f.date_from:%d %b %y} – {f.date_to:%d %b %y}"):
    sp = P.spend_by(v.po_period, "VENDOR", top=10)
    chart(ch.hbar(sp, "VENDOR", "SPEND", height=470))
with c4, card("ov_blocked", "Blocked invoices – aging", "Invoices with payment block (RBKP-ZLSPR), aged from invoice date"):
    bk = V.blocked_kpis(v.invoices)
    chart(ch.aging_bars(V.blocked_aging_by_reason(v.invoices), height=200))
    tbl = V.blocked_aging_table(v.invoices).head(6)
    st.dataframe(aging_table_view(tbl), hide_index=True, width="stretch", height=250,
                 column_config=aging_table_config(tbl), column_order=["Vendor", "0-30", ">90", "Total", "Invoices"])

# ------------------------------------------------------------------ action items
art = state.get_artefacts()
ro = art["reorder"]
ro = ro[ro["WERKS"].astype(str).isin(f.plants) & ro["MATKL"].isin(f.matkls)]
risk = art["po_risk"]
risk = risk[risk["PLANT"].isin([C.PLANTS[p] for p in f.plants])]
with card("ov_actions", "Action items from the ML models", "Generated by the trained models - open the pages for detail"):
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Materials to expedite", f"{(ro['ACTION'] == 'Critical - expedite').sum()}",
              help="Forecast demand over lead time exceeds available stock")
    a1.page_link("views/ml_forecast.py", label="Reorder list", icon=":material/arrow_forward:")
    hi = risk[(risk["STATUS"] == "Not yet due") & (risk["RISK"] >= 0.4)]
    a2.metric("Open PO lines at high late risk", f"{len(hi)}", help="Predicted late probability ≥ 40%")
    a2.page_link("views/ml_delivery_risk.py", label="Risk list", icon=":material/arrow_forward:")
    a3.metric("Blocked > 90 days", inr(bk["over_90"]), help="Blocked invoice value older than 90 days")
    a3.page_link("views/invoices.py", label="Invoice aging", icon=":material/arrow_forward:")
    pa = art["price_anomalies"]
    a4.metric("PO price anomalies", f"{int(pa['IS_ANOMALY'].sum())}", help="PO lines flagged by Isolation Forest")
    a4.page_link("views/ml_price_anomaly.py", label="Review lines", icon=":material/arrow_forward:")
