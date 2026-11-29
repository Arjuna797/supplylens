"""Inventory analysis: stock structure, slow-moving, ABC/XYZ."""
import numpy as np
import streamlit as st

from src.analytics import inventory as I
from src.ui import charts as ch
from src.ui import state
from src.ui.components import Kpi, card, chart, download, kpi_row, page_header, tone
from src.ui.theme import inr, pct

v = state.current_view()
f, as_of = v.f, v.as_of
s = v.stock

page_header("Inventory", "Stock structure, movement and classification · MARD × MBEW × MSEG",
            pills=[f"As of {as_of:%d %b %Y}", f"Slow-moving = no issue in {f.slow_days} d"])

k = I.stock_kpis(s, f.slow_days)
hist = I.stock_value_history(s, v.movements, as_of)
cover = s.loc[(s["QTY_TOTAL"] > 0) & np.isfinite(s["DAYS_OF_COVER"]), ["DAYS_OF_COVER", "VALUE"]]
w_cover = (cover["DAYS_OF_COVER"].clip(upper=720) * cover["VALUE"]).sum() / max(cover["VALUE"].sum(), 1)
d12 = hist["VALUE"].iloc[-1] - hist["VALUE"].iloc[0]

kpi_row([
    Kpi("Total stock value", inr(k["total_value"]), caption=f"{k['sku_count']:,} SKUs · 12-month trend",
        delta=f"{'▲' if d12 >= 0 else '▼'} {inr(abs(d12))} in 12 months", delta_tone=tone(d12, False),
        spark=hist["VALUE"].tolist()),
    Kpi("Unrestricted", inr(k["unrestricted"]), caption=f"{k['unrestricted'] / max(k['total_value'], 1):.1%} of stock",
        meter=k["unrestricted"] / max(k["total_value"], 1)),
    Kpi("Quality inspection", inr(k["quality"]), caption="INSME · awaiting usage decision",
        meter=k["quality"] / max(k["total_value"], 1)),
    Kpi("Blocked stock", inr(k["blocked"]), caption="SPEME · needs disposition",
        meter=k["blocked"] / max(k["total_value"], 1)),
    Kpi("Slow-moving", pct(k["slow_pct"]), caption=f"{inr(k['slow_value'])} · {k['slow_count']} SKUs · target ≤ 10%",
        meter=k["slow_pct"], meter_target=0.10),
    Kpi("Days of cover", f"{w_cover:,.0f} d", caption="Value-weighted, stock ÷ avg daily issue (12 m)"),
])

c1, c2 = st.columns([1, 1], gap="medium")
with c1, card("inv_plant", "Stock by plant and storage location", "Hover a segment for value and SKU count"):
    chart(ch.stock_by_plant_sloc(I.by_plant_sloc(s), height=340))
with c2, card("inv_tree", "Where the stock sits", "Plant → material group · size = stock value · colour = slow-moving share"):
    chart(ch.stock_treemap(s, I.slow_moving_mask(s, f.slow_days), height=340))

c3, c4 = st.columns([1, 1], gap="medium")
with c3, card("inv_trend", "Stock value – last 12 month-ends", "Rolled back from current stock through MSEG (MB5B logic) at current price"):
    chart(ch.line_trend(hist, "DATE", "VALUE", height=300))
with c4, card("inv_move", "Stock by days since last goods issue", "The tail on the right is the slow-moving / dead-stock risk"):
    chart(ch.movement_buckets(I.movement_buckets(s), height=300))

abc = I.abc_xyz(s, v.movements, as_of)
c5, c6 = st.columns([3, 2], gap="medium")
with c5, card("inv_pareto", "ABC analysis (Pareto)", "Ranked by 12-month consumption value"):
    chart(ch.pareto(abc, height=330))
with c6, card("inv_abcxyz", "ABC × XYZ matrix", "Stock value in each cell · XYZ by coefficient of variation of monthly demand"):
    chart(ch.abc_xyz_heatmap(abc, height=330))

with card("inv_slow", "Top slow-moving materials", f"Highest stock value with no goods issue for more than {f.slow_days} days"):
    top = I.top_slow_movers(s, f.slow_days, n=50)
    top["VALUE"] = top["VALUE"] / 1e5
    st.dataframe(top, hide_index=True, width="stretch", height=380, column_config={
        "MATNR": "Material", "MAKTX": "Description", "PLANT": "Plant", "LGOBE": "Storage location",
        "MTART": "Type", "QTY_TOTAL": st.column_config.NumberColumn("Qty", format="%.0f"), "MEINS": "UoM",
        "VALUE": st.column_config.ProgressColumn("Stock value ₹ L", format="%.1f", min_value=0,
                                                 max_value=float(top["VALUE"].max() if len(top) else 1)),
        "LAST_GI": "Last issue", "DAYS_SINCE_GI": st.column_config.NumberColumn("Days idle", format="%.0f")})
    download(top, "slow_moving_materials.csv")
