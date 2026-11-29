"""Demand forecasting (global gradient-boosted model) and forecast-driven reorder list."""
import pandas as pd
import streamlit as st

from src import config as C
from src.ui import charts as ch
from src.ui import state
from src.ui.components import Kpi, card, chart, download, kpi_row, page_header
from src.ui.theme import inr

v = state.current_view()
art = state.get_artefacts()
mt = art["metrics"]["forecast"]
f, as_of = v.f, v.as_of

page_header("Demand forecast & reorder", "Global HistGradientBoosting model on monthly goods issues · median forecast with P10–P90 interval",
            pills=[f"Trained on data as of {art['metrics']['as_of']}", f"{mt['series']:,} material-plant series"])

best_name, best = min(mt["baselines"].items(), key=lambda x: x[1])
kpi_row([
    Kpi("Model WAPE (holdout)", f"{mt['model_wape']:.1%}", caption=f"Holdout {mt['holdout_months'][0]} – {mt['holdout_months'][-1]}"),
    Kpi("Best baseline WAPE", f"{best:.1%}", caption=best_name),
    Kpi("Error reduction", f"{1 - mt['model_wape'] / best:.0%}", caption="vs best naive baseline", delta_tone="good"),
    Kpi("Interval coverage", f"{mt['interval_coverage']:.0%}", caption="Actuals inside P10–P90 (target 80%)",
        meter=mt["interval_coverage"], meter_target=0.8),
    Kpi("Training rows", f"{mt['train_rows']:,}", caption="Series × months, value-weighted"),
])

c1, c2 = st.columns([2, 3], gap="medium")
with c1, card("fc_wape", "Model vs. naive baselines", "Value-weighted WAPE: Σ|actual − forecast| × price ÷ Σ actual × price"):
    chart(ch.wape_bars(mt, height=250))
    st.caption("Point forecast = median head. Features: lags 1/2/3/6, rolling mean, volatility & 3-vs-6-month trend, share of months with demand, seasonality "
               "(month sin/cos), material group, material type, plant. Series are scaled by their own mean so "
               "one model learns across 1,000+ materials.")

series = art["forecast"].merge(v.stock[["MATNR", "WERKS", "MAKTX", "PLANT", "MEINS", "CONS_VAL_12M"]]
                               .drop_duplicates(["MATNR", "WERKS"]), on=["MATNR", "WERKS"])
nz = (art["forecast_history"].assign(NZ=lambda d: d["ACTUAL"] > 0)
      .groupby(["MATNR", "WERKS"], as_index=False)["NZ"].sum())
opts = (series.drop_duplicates(["MATNR", "WERKS"]).merge(nz, on=["MATNR", "WERKS"], how="left")
        .assign(REGULAR=lambda d: d["NZ"] >= 20)
        .sort_values(["REGULAR", "CONS_VAL_12M"], ascending=[False, False]))  # regular movers first
with c2, card("fc_chart", "Forecast for a material", "Actual consumption, back-test on the holdout, and the next months with the 80% interval"):
    if opts.empty:
        st.info("No series match the current filters.")
    else:
        labels = {f"{r.MATNR}|{r.WERKS}": f"{r.MATNR} · {r.MAKTX} · {r.PLANT}" for r in opts.itertuples()}
        sel = st.selectbox("Material / plant (regular movers first, by consumption value)", list(labels), format_func=labels.get,
                           label_visibility="collapsed")
        mat, wk = sel.split("|")
        unit = opts.loc[(opts["MATNR"] == mat) & (opts["WERKS"] == wk), "MEINS"].iloc[0]
        h = art["forecast_history"]
        h = h[(h["MATNR"] == mat) & (h["WERKS"] == wk)]
        bt = art["forecast_backtest"]
        bt = bt[(bt["MATNR"] == mat) & (bt["WERKS"] == wk)]
        fc = art["forecast"]
        fc = fc[(fc["MATNR"] == mat) & (fc["WERKS"] == wk)]
        cur = as_of.to_period("M").to_timestamp()
        mv = v.movements
        mtd = mv[(mv["MATNR"] == mat) & (mv["WERKS"] == wk) & mv["IS_ISSUE"] & (mv["MONTH"] == cur)]["MENGE"].sum()
        chart(ch.forecast_chart(h, bt, fc, (cur, mtd), unit, height=330), key="fc_line")

ro = art["reorder"]
ro = ro[ro["WERKS"].astype(str).isin(f.plants) & ro["MATKL"].isin(f.matkls) & ro["MTART"].isin(f.mtarts)]
crit, reo = ro[ro["ACTION"] == "Critical - expedite"], ro[ro["ACTION"] == "Reorder now"]
with card("fc_reorder", "Forecast-driven reorder list (purchased materials)",
          "Reorder point = forecast daily demand × lead time + safety stock (95% service, σ from the P10–P90 spread). "
          "Available = unrestricted stock + open PO qty."):
    a, b, c = st.columns(3)
    a.metric("Critical – expedite", f"{len(crit)}", help="Unrestricted stock covers < half the lead time")
    b.metric("Reorder now", f"{len(reo)}", help="Available stock below reorder point")
    c.metric("Suggested order value", inr((crit["SUGGESTED_VALUE"].sum() + reo["SUGGESTED_VALUE"].sum())))
    action = st.segmented_control("Show", ["Critical - expedite", "Reorder now", "OK"],
                                  default="Critical - expedite", key="ro_filter")
    show = ro[ro["ACTION"] == action] if action else ro
    show = show[["ACTION", "MATNR", "MAKTX", "PLANT", "MEINS", "LABST", "OPEN_PO_QTY", "FC_MONTH", "LEAD_TIME",
                 "SAFETY_STOCK", "REORDER_POINT", "DAYS_OF_SUPPLY", "SUGGESTED_QTY", "SUGGESTED_VALUE"]]
    st.dataframe(show, hide_index=True, width="stretch", height=380, column_config={
        "ACTION": "Action", "MATNR": "Material", "MAKTX": "Description", "PLANT": "Plant", "MEINS": "UoM",
        "LABST": st.column_config.NumberColumn("Unrestricted", format="%.0f"),
        "OPEN_PO_QTY": st.column_config.NumberColumn("On order", format="%.0f"),
        "FC_MONTH": st.column_config.NumberColumn("Forecast / month", format="%.0f"),
        "LEAD_TIME": st.column_config.NumberColumn("Lead time d", format="%.0f"),
        "SAFETY_STOCK": st.column_config.NumberColumn("Safety stock", format="%.0f"),
        "REORDER_POINT": st.column_config.NumberColumn("Reorder point", format="%.0f"),
        "DAYS_OF_SUPPLY": st.column_config.NumberColumn("Days of supply", format="%.0f"),
        "SUGGESTED_QTY": st.column_config.NumberColumn("Suggested qty", format="%.0f"),
        "SUGGESTED_VALUE": st.column_config.NumberColumn("Suggested value ₹", format="%.0f")})
    download(show, "reorder_recommendations.csv")
