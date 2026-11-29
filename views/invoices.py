"""Invoice verification: blocked invoices aging and GR/IR clearing account."""
import streamlit as st

from src import config as C
from src.analytics import invoices as V
from src.ui import charts as ch
from src.ui import state
from src.ui.components import (Kpi, aging_table_config, aging_table_view, card, chart, download, kpi_row,
                               page_header, tone)
from src.ui.theme import inr

v = state.current_view()
m = state.get_model()
as_of = v.as_of

page_header("Invoices & GR/IR", "RBKP × RSEG (MIRO) and EKBE PO history",
            pills=[f"As of {as_of:%d %b %Y}", f"Price tolerance {C.INVOICE_PRICE_TOLERANCE:.0%}"])

bk = V.blocked_kpis(v.invoices)
gk = V.grir_kpis(v.grir)
gh = V.grir_history(v.po, m.tables["EKBE"], as_of)
d_g = gh["VALUE"].iloc[-1] - gh["VALUE"].iloc[-2]

kpi_row([
    Kpi("Blocked invoices", inr(bk["value"]), caption=f"{bk['count']} invoices · {bk['vendors']} vendors"),
    Kpi("Blocked > 90 days", inr(bk["over_90"]), caption="Escalate with purchasing / vendor",
        meter=bk["over_90"] / max(bk["value"], 1)),
    Kpi("Blocked & past due date", inr(bk["past_due_value"]), caption="Payment term already exceeded",
        meter=bk["past_due_value"] / max(bk["value"], 1)),
    Kpi("GR/IR net balance", inr(gk["net"]), caption=f"{gk['items']} open PO items",
        delta=f"{'▲' if d_g >= 0 else '▼'} {inr(abs(d_g))} vs {gh['DATE'].iloc[-2]:%b}", delta_tone=tone(d_g, False),
        spark=gh["VALUE"].tolist()),
    Kpi("GR not invoiced", inr(gk["gr_not_ir"]), caption="Goods received, invoice pending"),
    Kpi("Invoiced, not received", inr(abs(gk["ir_not_gr"])), caption="Invoice posted before / without GR"),
])

c1, c2 = st.columns([2, 3], gap="medium")
with c1, card("iv_reason", "Blocked invoices by age and block reason", "RSEG blocking indicators: price (SPGRG), quantity (SPGRM), manual (SPGRQ)"):
    chart(ch.aging_by_reason(V.blocked_aging_by_reason(v.invoices), height=320))
with c2, card("iv_table", "Aging table – blocked invoices by vendor", "₹ lakh per aging bucket"):
    tbl = V.blocked_aging_table(v.invoices)
    st.dataframe(aging_table_view(tbl), hide_index=True, width="stretch", height=330,
                 column_config=aging_table_config(tbl))

with card("iv_list", "Blocked invoice worklist", "Oldest first · release in SAP with MRBR after resolving the variance"):
    bl = V.blocked_list(v.invoices)
    st.dataframe(bl, hide_index=True, width="stretch", height=330, column_config={
        "BELNR": "Invoice doc", "XBLNR": "Vendor ref", "VENDOR": "Vendor", "PLANT": "Plant", "EBELN": "PO",
        "BLDAT": "Invoice date", "DUE_DATE": "Due date",
        "RMWWR": st.column_config.NumberColumn("Gross amount ₹", format="%.0f"),
        "BLOCK_REASON": "Block reason", "ZLSPR": "Pmt block", "AGE_DAYS": st.column_config.NumberColumn("Age d", format="%d"),
        "AGING": "Bucket"})
    download(bl, "blocked_invoices.csv")

c3, c4 = st.columns(2, gap="medium")
with c3, card("iv_grir", "GR/IR balance by age", "Above zero: GR not yet invoiced · below zero: invoiced but not received"):
    chart(ch.grir_diverging(V.grir_aging(v.grir), height=310))
with c4, card("iv_grir_trend", "GR/IR net balance – month-ends", "Σ GR value − Σ IR value (EKBE)"):
    chart(ch.line_trend(gh, "DATE", "VALUE", height=310))

with card("iv_grir_v", "GR/IR by vendor", "Absolute open balance, top 12 vendors"):
    gv = (v.grir.assign(ABS=v.grir["BALANCE"].abs()).groupby("VENDOR", as_index=False)
          .agg(ABS=("ABS", "sum"), ITEMS=("EBELN", "count")).nlargest(12, "ABS"))
    chart(ch.hbar(gv[["VENDOR", "ABS"]], "VENDOR", "ABS", height=360, color=C.SERIES[6]))
    with st.expander("GR/IR open items", icon=":material/list_alt:"):
        gi = v.grir.sort_values("AGE_DAYS", ascending=False)[
            ["EBELN", "EBELP", "VENDOR", "TXZ01", "PLANT", "GR_QTY", "IR_QTY", "GR_VAL", "IR_VAL", "BALANCE",
             "TYPE", "AGE_DAYS", "AGING"]]
        st.dataframe(gi, hide_index=True, width="stretch", height=340)
        download(gi, "grir_open_items.csv")
