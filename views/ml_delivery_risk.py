"""Late-delivery risk model: evaluation and scored open PO lines."""
import streamlit as st

from src import config as C
from src.ui import charts as ch
from src.ui import state
from src.ui.components import Kpi, card, chart, download, kpi_row, page_header
from src.ui.theme import inr

v = state.current_view()
art = state.get_artefacts()
mt = art["metrics"]["delivery_risk"]
f = v.f

page_header("Late-delivery risk", "HistGradientBoosting classifier · features known at PO creation (no leakage) · time-based validation",
            pills=[f"Test window {mt['test_window']}", f"{mt['train_rows']:,} train / {mt['test_rows']:,} test lines"])

risk = art["po_risk"]
risk = risk[risk["PLANT"].isin([C.PLANTS[p] for p in f.plants])]
upcoming = risk[risk["STATUS"] == "Not yet due"]

kpi_row([
    Kpi("ROC AUC (test)", f"{mt['roc_auc']:.3f}", caption=f"Vendor-history-only baseline {mt['baseline_auc_vendor_rate']:.3f}"),
    Kpi("Precision @ top 20%", f"{mt['precision_top20pct']:.0%}", caption=f"vs {mt['late_rate_test']:.0%} base late rate",
        meter=mt["precision_top20pct"], meter_target=mt["late_rate_test"]),
    Kpi("PR AUC", f"{mt['pr_auc']:.3f}", caption=f"Brier score {mt['brier']:.3f}"),
    Kpi("Open lines not yet due", f"{len(upcoming)}", caption=f"{(upcoming['RISK'] >= 0.4).sum()} at ≥ 40% risk"),
    Kpi("Expected value late", inr(upcoming["VALUE_AT_RISK"].sum()),
        caption=f"of {inr(upcoming['OPEN_VAL'].sum())} open, risk-weighted"),
])

c1, c2 = st.columns(2, gap="medium")
with c1, card("dr_imp", "What drives late deliveries", "Permutation importance on the test set (drop in ROC AUC when a feature is shuffled)"):
    imp = art["po_risk_importance"].head(10).copy()
    imp["importance"] = imp["importance"].clip(lower=0)
    chart(ch.hbar(imp[["label", "importance"]], "label", "importance", money=False, height=340,
                  xtitle="Δ ROC AUC").update_traces(text=[f"{x:.3f}" for x in imp.sort_values("importance")["importance"]]))
with c2, card("dr_cal", "Calibration", "Deciles of predicted risk vs. the share that actually arrived late"):
    chart(ch.calibration(art["po_risk_calibration"], height=340))

with card("dr_vendor", "Risk-weighted open value by vendor", "Σ open value × predicted late probability, lines not yet due"):
    rv = (upcoming.groupby("VENDOR", as_index=False).agg(VAR=("VALUE_AT_RISK", "sum")).nlargest(12, "VAR"))
    chart(ch.hbar(rv, "VENDOR", "VAR", height=360, color=C.SERIES[1]))

with card("dr_list", "Open PO lines ranked by predicted risk", "Expedite or confirm dates with the vendor for the top of this list"):
    status = st.segmented_control("Status", ["Not yet due", "Already overdue"], default="Not yet due", key="dr_status")
    show = risk[risk["STATUS"] == status] if status else risk
    show = show.assign(BEDAT=show["BEDAT"].dt.date, EINDT=show["EINDT"].dt.date, RISK=show["RISK"] * 100,
                       vendor_late_rate=show["vendor_late_rate"] * 100)
    cols = ["EBELN", "EBELP", "VENDOR", "LAND1", "TXZ01", "PLANT", "BEDAT", "EINDT", "OPEN_QTY", "MEINS",
            "OPEN_VAL", "RISK", "vendor_late_rate", "planned_lt"]
    st.dataframe(show[cols], hide_index=True, width="stretch", height=400, column_config={
        "EBELN": "PO", "EBELP": "Item", "VENDOR": "Vendor", "LAND1": "Ctry", "TXZ01": "Material",
        "PLANT": "Plant", "BEDAT": "PO date", "EINDT": "Delivery date",
        "OPEN_QTY": st.column_config.NumberColumn("Open qty", format="%.0f"), "MEINS": "UoM",
        "OPEN_VAL": st.column_config.NumberColumn("Open value ₹", format="%.0f"),
        "RISK": st.column_config.ProgressColumn("Late risk", format="%.0f%%", min_value=0, max_value=100),
        "vendor_late_rate": st.column_config.NumberColumn("Vendor late rate", format="%.0f%%"),
        "planned_lt": st.column_config.NumberColumn("Lead time d", format="%.0f")})
    download(show[cols], "po_late_risk.csv")
