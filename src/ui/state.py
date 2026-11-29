"""Session-level state: cached data model, ML artefacts and the global sidebar filters."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src import config as C
from src.analytics.filters import Filters, View, apply
from src.data.loader import MMModel, ensure_data, load_model
from src.ml.train import artefacts_ready, train_all


@st.cache_resource(show_spinner="Loading SAP MM tables and building the data model…")
def get_model() -> MMModel:
    ensure_data()
    return load_model()


@st.cache_resource(show_spinner="Training ML models (first run only, ~15 s)…")
def get_artefacts() -> dict:
    if not artefacts_ready():
        train_all(get_model(), verbose=False)
    p = C.PROCESSED_DIR
    dates = {"forecast.csv": ["MONTH"], "forecast_history.csv": ["MONTH"], "forecast_backtest.csv": ["MONTH"],
             "po_risk.csv": ["BEDAT", "EINDT"], "price_anomalies.csv": ["BEDAT"]}
    out = {}
    for f in ["forecast.csv", "forecast_history.csv", "forecast_backtest.csv", "reorder.csv", "po_risk.csv",
              "po_risk_importance.csv", "po_risk_calibration.csv", "price_anomalies.csv"]:
        out[f.removesuffix(".csv")] = pd.read_csv(p / f, parse_dates=dates.get(f, []),
                                                  dtype={"MATNR": str, "WERKS": str, "EBELN": str})
    out["metrics"] = json.loads((C.MODELS_DIR / "metrics.json").read_text())
    return out


def reset_caches() -> None:
    get_model.clear()
    get_artefacts.clear()


def sidebar_filters(m: MMModel) -> Filters:
    sb = st.sidebar
    sb.markdown(f'<div class="sb-brand">MM Analytics</div>'
                f'<div class="sb-sub">{C.COMPANY_NAME} · CoCd {C.COMPANY_CODE}<br>'
                f'Data as of {m.as_of:%d %b %Y}</div>', unsafe_allow_html=True)
    plant_opts = list(C.PLANTS)
    mt_opts = list(C.MATERIAL_TYPES)
    grp = m.material.drop_duplicates("MATKL").set_index("MATKL")["WGBEZ"].to_dict()

    with sb.expander("Filters", expanded=True, icon=":material/filter_alt:"):
        plants = st.multiselect("Plant", plant_opts, default=plant_opts, key="f_plants",
                                format_func=lambda w: f"{w} · {C.PLANTS[w]}")
        mtarts = st.multiselect("Material type", mt_opts, default=mt_opts, key="f_mtart",
                                format_func=lambda t: f"{t} · {C.MATERIAL_TYPES[t]}")
        valid_groups = sorted(m.material.loc[m.material["MTART"].isin(mtarts or mt_opts), "MATKL"].unique())
        groups = st.multiselect("Material group", valid_groups, default=[], key="f_matkl",
                                placeholder="All material groups", format_func=lambda g: grp.get(g, g))
        default_from = (m.as_of - pd.DateOffset(months=12)).date()
        dr = st.date_input("Period (PO date / delivery date)", value=(default_from, m.as_of.date()),
                           min_value=(m.as_of - pd.DateOffset(months=C.HISTORY_MONTHS)).date(),
                           max_value=m.as_of.date(), key="f_dates")
    with sb.expander("KPI settings", expanded=False, icon=":material/tune:"):
        slow = st.select_slider("Slow-moving threshold (days without issue)", [90, 180, 270, 365],
                                value=C.SLOW_MOVING_DAYS_DEFAULT, key="f_slow")
        tol = st.slider("On-time tolerance (days late allowed)", 0, 7, 0, key="f_tol")

    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        d_from, d_to = pd.Timestamp(dr[0]), pd.Timestamp(dr[1])
    else:
        d_from, d_to = pd.Timestamp(default_from), m.as_of
    return Filters(plants=tuple(plants or plant_opts), mtarts=tuple(mtarts or mt_opts),
                   matkls=tuple(groups or valid_groups), date_from=d_from, date_to=d_to,
                   slow_days=int(slow), otd_tolerance=int(tol))


def current_view() -> View:
    m = get_model()
    f = st.session_state.get("filters")
    if f is None:
        f = Filters(tuple(C.PLANTS), tuple(C.MATERIAL_TYPES), tuple(m.material["MATKL"].unique()),
                    m.as_of - pd.DateOffset(months=12), m.as_of)
    return apply(m, f)
