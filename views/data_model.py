"""SAP data model: table catalogue, joins, KPI definitions, table explorer, admin actions."""
from datetime import date

import pandas as pd
import streamlit as st

from src import config as C
from src.ui import state
from src.ui.components import card, download, page_header

m = state.get_model()
t = m.tables

page_header("SAP data model", "Source tables (SAP field names), how they join, and how each KPI is calculated",
            pills=[f"Generated {m.meta.get('GENERATED', '')[:10]}", f"Seed {m.meta.get('SEED')}"])

CATALOG = [
    ("T001W", "Plants", "WERKS", "Org"), ("T001L", "Storage locations", "WERKS, LGORT", "Org"),
    ("T023T", "Material group texts", "MATKL", "Org"), ("T024", "Purchasing groups", "EKGRP", "Org"),
    ("LFA1", "Vendor master (general)", "LIFNR", "Master"), ("LFB1", "Vendor master (company code)", "LIFNR, BUKRS", "Master"),
    ("MARA", "Material master (general)", "MATNR", "Master"), ("MAKT", "Material descriptions", "MATNR, SPRAS", "Master"),
    ("MARC", "Material plant data", "MATNR, WERKS", "Master"), ("MBEW", "Material valuation (price)", "MATNR, BWKEY", "Master"),
    ("MARD", "Storage-location stock", "MATNR, WERKS, LGORT", "Stock"),
    ("MSEG", "Material document items (GR / GI)", "MBLNR, MJAHR, ZEILE", "Movements"),
    ("EKKO", "Purchasing document header", "EBELN", "Purchasing"), ("EKPO", "Purchasing document item", "EBELN, EBELP", "Purchasing"),
    ("EKET", "PO schedule lines (delivery date)", "EBELN, EBELP, ETENR", "Purchasing"),
    ("EKBE", "PO history (GR = VGABE 1, IR = VGABE 2)", "EBELN, EBELP, BELNR", "Purchasing"),
    ("RBKP", "Invoice document header (MIRO)", "BELNR, GJAHR", "Invoices"),
    ("RSEG", "Invoice document item", "BELNR, GJAHR, BUZEI", "Invoices"),
]
cat = pd.DataFrame(CATALOG, columns=["Table", "Description", "Key", "Area"])
cat["Rows"] = cat["Table"].map(lambda x: len(t[x]))

c1, c2 = st.columns([3, 2], gap="medium")
with c1, card("dm_graph", "Model joins", "How the raw tables combine into the five fact tables used by the dashboard"):
    dot = """digraph G { rankdir=LR; bgcolor="transparent"; pad=0.2;
      node [shape=box style="rounded,filled" fillcolor="#232323" color="#3a3a3a" fontcolor="#efefef" fontname="Helvetica" fontsize=11];
      graph [nodesep=0.08 ranksep=1.1]; edge [color="#6a6a6a" fontcolor="#9c9c9c" fontsize=9 fontname="Helvetica"];
      subgraph cluster_f { label="Fact tables"; fontcolor="#9c9c9c"; color="#303030";
        node [fillcolor="#1b64be" color="#338ced"]; stock [label="stock"]; po [label="po"]; inv [label="invoices"]; grir [label="grir"]; mv [label="movements"]; }
      MARD -> stock [label="MATNR, WERKS, LGORT"]; MBEW -> stock [label="price"]; MARA -> stock; MAKT -> stock; T001L -> stock;
      MSEG -> mv; MSEG -> stock [label="last GI, 12m consumption"];
      EKPO -> po; EKKO -> po [label="EBELN"]; EKET -> po [label="EINDT"]; EKBE -> po [label="GR / IR"]; LFA1 -> po [label="LIFNR"];
      EKBE -> grir [label="GR − IR"]; RBKP -> inv; RSEG -> inv [label="block reasons"]; LFA1 -> inv;
    }"""
    st.graphviz_chart(dot, width="stretch")
with c2, card("dm_cat", "Table catalogue", "Field names follow SAP ECC / S/4HANA, so a real SE16N or CDS extract drops in"):
    st.dataframe(cat, hide_index=True, width="stretch", height=470,
                 column_config={"Rows": st.column_config.NumberColumn(format="%d")})

with card("dm_kpi", "KPI definitions (calculated measures)", "The same logic you would model as calculated measures in SAC"):
    st.dataframe(pd.DataFrame([
        ("Total stock value", "Σ (LABST + INSME + SPEME) × price", "MARD, MBEW (VPRSV S → STPRS, V → VERPR) ÷ PEINH"),
        ("Slow-moving %", "Value of stock with no GI in N days ÷ total stock value", "MSEG BWART 261/201/601, threshold in sidebar"),
        ("Vendor on-time delivery %", "Due lines with first GR ≤ EINDT + tolerance ÷ due lines", "EKET-EINDT, EKBE VGABE 1; unreceived due lines = late"),
        ("Open PO value", "Σ (MENGE − GR qty) × NETPR ÷ PEINH", "EKPO where ELIKZ = '' and LOEKZ = ''"),
        ("GR/IR balance", "Σ GR value − Σ IR value per PO item", "EKBE VGABE 1 vs 2"),
        ("ABC class", "Cumulative share of 12-month consumption value: A ≤ 80%, B ≤ 95%, C rest", "MSEG goods issues × price"),
        ("XYZ class", "Coefficient of variation of monthly issue qty: X ≤ 0.5, Y ≤ 1.0, Z > 1.0", "MSEG, last 12 full months"),
        ("Blocked invoice aging", "Days since invoice date (BLDAT) for invoices with ZLSPR ≠ ''", "RBKP, RSEG SPGRG/SPGRM/SPGRQ"),
    ], columns=["KPI", "Formula", "Source"]), hide_index=True, width="stretch")

with card("dm_explore", "Table explorer", "Browse or download any source table"):
    name = st.selectbox("Table", cat["Table"].tolist(), index=cat["Table"].tolist().index("EKPO"))
    st.dataframe(t[name].head(1000), width="stretch", height=360, hide_index=True)
    download(t[name], f"{name}.csv", label=f"Download {name}.csv ({len(t[name]):,} rows)")

with card("dm_admin", "Refresh", "Regenerate the synthetic dataset for today's date and retrain every model"):
    a, b = st.columns(2)
    if a.button("Regenerate data (as of today) + retrain", icon=":material/refresh:", type="primary"):
        from src.data.generator import generate, save
        from src.ml.train import train_all
        from src.data.loader import load_model
        with st.spinner("Generating SAP tables…"):
            save(generate(date.today()), C.RAW_DIR)
        with st.spinner("Training models…"):
            train_all(load_model(), verbose=False)
        state.reset_caches()
        st.rerun()
    if b.button("Retrain models only", icon=":material/model_training:"):
        from src.ml.train import train_all
        with st.spinner("Training models…"):
            train_all(m, verbose=False)
        state.reset_caches()
        st.rerun()
