"""SAP MM Inventory & Procurement Analytics - Streamlit entry point.

Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="SAP MM · Inventory & Procurement", page_icon=":material/inventory_2:",
                   layout="wide", initial_sidebar_state="expanded")

from src.ui import state, theme  # noqa: E402  (set_page_config must run first)

theme.inject_css()
theme.register_plotly_template()

model = state.get_model()

pages = {
    "Dashboard": [
        st.Page("views/overview.py", title="Executive overview", icon=":material/dashboard:", default=True),
    ],
    "Analysis": [
        st.Page("views/inventory.py", title="Inventory", icon=":material/warehouse:"),
        st.Page("views/procurement.py", title="Procurement & vendors", icon=":material/local_shipping:"),
        st.Page("views/invoices.py", title="Invoices & GR/IR", icon=":material/receipt_long:"),
    ],
    "Machine learning": [
        st.Page("views/ml_forecast.py", title="Demand forecast & reorder", icon=":material/insights:"),
        st.Page("views/ml_delivery_risk.py", title="Late-delivery risk", icon=":material/warning:"),
        st.Page("views/ml_price_anomaly.py", title="PO price anomalies", icon=":material/troubleshoot:"),
    ],
    "Data": [
        st.Page("views/data_model.py", title="SAP data model", icon=":material/schema:"),
    ],
}
nav = st.navigation(pages)
st.session_state["filters"] = state.sidebar_filters(model)
nav.run()
