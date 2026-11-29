"""Unsupervised PO price-anomaly detection (Isolation Forest).

Each PO line is compared with the material's own price history (all vendors) and with
the same vendor's previous price for that material. Lines that sit far outside the
normal pattern (keying errors, unit-of-measure slips, off-contract prices) are flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["log_ratio_material", "log_ratio_vendor_prev", "log_qty_ratio", "abs_log_ratio"]


def build_features(po: pd.DataFrame) -> pd.DataFrame:
    x = po[po["LOEKZ"] == ""].sort_values("BEDAT").copy()
    med = x.groupby("MATNR")["NETPR"].transform("median")
    x["log_ratio_material"] = np.log(x["NETPR"] / med)
    prev = x.groupby(["MATNR", "LIFNR"])["NETPR"].shift(1)
    x["log_ratio_vendor_prev"] = np.log(x["NETPR"] / prev).fillna(0)
    q_med = x.groupby(["MATNR", "WERKS"])["MENGE"].transform("median")
    x["log_qty_ratio"] = np.log(x["MENGE"] / q_med.replace(0, np.nan)).fillna(0)
    x["abs_log_ratio"] = x["log_ratio_material"].abs()
    return x


def train(po: pd.DataFrame, contamination: float = 0.008, seed: int = 42):
    x = build_features(po)
    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    model.fit(x[FEATURES])
    x["ANOMALY_SCORE"] = -model.score_samples(x[FEATURES])
    x["IS_ANOMALY"] = model.predict(x[FEATURES]) == -1
    x["PRICE_VS_MEDIAN"] = np.exp(x["log_ratio_material"]) - 1
    x["EXCESS_VALUE"] = (x["NETPR"] - x.groupby("MATNR")["NETPR"].transform("median")) * x["MENGE"]
    cols = ["EBELN", "EBELP", "BEDAT", "VENDOR", "MATNR", "TXZ01", "PLANT", "MENGE", "MEINS", "NETPR",
            "NETWR", "PRICE_VS_MEDIAN", "EXCESS_VALUE", "ANOMALY_SCORE", "IS_ANOMALY"]
    out = x[cols].sort_values("ANOMALY_SCORE", ascending=False).reset_index(drop=True)
    metrics = {"lines_scored": int(len(x)), "flagged": int(x["IS_ANOMALY"].sum()),
               "flagged_value": float(x.loc[x["IS_ANOMALY"], "NETWR"].sum()),
               "contamination": contamination}
    return {"model": model, "metrics": metrics, "scored": out}
