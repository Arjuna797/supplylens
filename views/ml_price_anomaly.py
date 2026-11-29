"""PO price anomaly detection (Isolation Forest)."""
import streamlit as st

from src import config as C
from src.ui import charts as ch
from src.ui import state
from src.ui.components import Kpi, card, chart, download, kpi_row, page_header
from src.ui.theme import inr

v = state.current_view()
art = state.get_artefacts()
mt = art["metrics"]["price_anomaly"]
f = v.f

page_header("PO price anomalies", "Isolation Forest on price vs. material history, vs. the vendor's last price, and order size",
            pills=[f"{mt['lines_scored']:,} PO lines scored", f"Contamination {mt['contamination']:.1%}"])

pa = art["price_anomalies"]
pa = pa[pa["PLANT"].isin([C.PLANTS[p] for p in f.plants])]
pa = pa[(pa["BEDAT"] >= f.date_from) & (pa["BEDAT"] <= f.date_to)]
flag = pa[pa["IS_ANOMALY"]]
over = flag[flag["EXCESS_VALUE"] > 0]

kpi_row([
    Kpi("Lines flagged", f"{len(flag)}", caption=f"of {len(pa):,} PO lines in the period"),
    Kpi("Value of flagged lines", inr(flag["NETWR"].sum())),
    Kpi("Potential overpayment", inr(over["EXCESS_VALUE"].sum()), caption="(PO price − material median) × qty",
        delta_tone="bad"),
    Kpi("Overpriced vs. underpriced", f"{len(over)} / {len(flag) - len(over)}",
        caption="Under-priced lines are often unit-of-measure errors"),
])

with card("pa_scatter", "Every PO line against its material's median price",
          "Red = flagged by the model. Hover a red point for PO, vendor and price."):
    chart(ch.anomaly_scatter(pa, height=420))

with card("pa_list", "Flagged PO lines", "Check against contract / info record (ME13) before goods receipt and invoice"):
    show = flag.assign(BEDAT=flag["BEDAT"].dt.date, PRICE_VS_MEDIAN=flag["PRICE_VS_MEDIAN"] * 100)
    cols = ["EBELN", "EBELP", "BEDAT", "VENDOR", "MATNR", "TXZ01", "PLANT", "MENGE", "MEINS", "NETPR",
            "PRICE_VS_MEDIAN", "EXCESS_VALUE", "ANOMALY_SCORE"]
    st.dataframe(show[cols], hide_index=True, width="stretch", height=420, column_config={
        "EBELN": "PO", "EBELP": "Item", "BEDAT": "PO date", "VENDOR": "Vendor", "MATNR": "Material",
        "TXZ01": "Description", "PLANT": "Plant", "MENGE": st.column_config.NumberColumn("Qty", format="%.0f"),
        "MEINS": "UoM", "NETPR": st.column_config.NumberColumn("Net price ₹", format="%.2f"),
        "PRICE_VS_MEDIAN": st.column_config.NumberColumn("vs median", format="%+.0f%%"),
        "EXCESS_VALUE": st.column_config.NumberColumn("Excess ₹", format="%.0f"),
        "ANOMALY_SCORE": st.column_config.ProgressColumn("Anomaly score", format="%.2f", min_value=0.3, max_value=0.85)})
    download(show[cols], "po_price_anomalies.csv")
