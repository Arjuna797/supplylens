"""Late-delivery risk classifier for open purchase-order items.

Features are computed *as known at PO creation date* (vendor track record uses only
deliveries completed before the order was placed), so the model is free of leakage
and can score today's open POs. Evaluation uses a time-based split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

FEATURES = ["vendor_late_rate", "vendor_late_rate_90d", "vendor_avg_delay", "vendor_history_n",
            "planned_lt", "log_value", "items_in_po", "qty_vs_typical", "eindt_month", "bedat_month",
            "is_import", "LAND1", "MATKL", "WERKS"]
CATS = ["LAND1", "MATKL", "WERKS"]
LABELS = {"vendor_late_rate": "Vendor late rate (all history)",
          "vendor_late_rate_90d": "Vendor late rate (last 90 days)",
          "vendor_avg_delay": "Vendor avg delay when late", "vendor_history_n": "Vendor delivery count",
          "planned_lt": "Planned lead time", "log_value": "PO line value", "items_in_po": "Lines in PO",
          "qty_vs_typical": "Qty vs typical order", "eindt_month": "Delivery month (season)",
          "bedat_month": "Order month", "is_import": "Import vendor", "LAND1": "Vendor country",
          "MATKL": "Material group", "WERKS": "Plant"}


def _vendor_history(po: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Per-vendor cumulative delivery outcomes indexed by the date the outcome became known."""
    d = po[po["DUE"]].copy()
    d["LATE"] = ~(d["FIRST_GR"].notna() & (d["DELAY_DAYS"] <= 0))
    # outcome known at first GR, or at the due date for still-missing deliveries
    d["KNOWN"] = d["FIRST_GR"].fillna(d["EINDT"] + pd.Timedelta(days=1))
    d["DLY"] = np.where(d["LATE"], d["DELAY_DAYS"].fillna((as_of - d["EINDT"]).dt.days), 0)
    d = d.sort_values("KNOWN")
    g = d.groupby("LIFNR")
    d["CUM_N"] = g.cumcount() + 1
    d["CUM_LATE"] = g["LATE"].cumsum()
    d["CUM_DLY"] = g["DLY"].cumsum()
    return d[["LIFNR", "KNOWN", "CUM_N", "CUM_LATE", "CUM_DLY"]]


def _asof(items, hist, date_col, suffix):
    left = items[["_row", "LIFNR", date_col]].sort_values(date_col)
    m = pd.merge_asof(left, hist.sort_values("KNOWN"), left_on=date_col, right_on="KNOWN", by="LIFNR",
                      allow_exact_matches=False)
    return m.set_index("_row")[["CUM_N", "CUM_LATE", "CUM_DLY"]].add_suffix(suffix)


def build_features(po: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    x = po[po["LOEKZ"] == ""].copy().reset_index(drop=True)
    x["_row"] = x.index
    hist = _vendor_history(po, as_of)
    x["_BEDAT_90"] = x["BEDAT"] - pd.Timedelta(days=90)
    now = _asof(x, hist, "BEDAT", "")
    past = _asof(x, hist, "_BEDAT_90", "_90")
    x = x.join(now, on="_row").join(past, on="_row")
    for c in ["CUM_N", "CUM_LATE", "CUM_DLY", "CUM_N_90", "CUM_LATE_90", "CUM_DLY_90"]:
        x[c] = x[c].fillna(0)
    prior = 0.25                                                        # Bayesian smoothing toward prior
    x["vendor_late_rate"] = (x["CUM_LATE"] + prior * 5) / (x["CUM_N"] + 5)
    n90 = x["CUM_N"] - x["CUM_N_90"]
    x["vendor_late_rate_90d"] = (x["CUM_LATE"] - x["CUM_LATE_90"] + prior * 3) / (n90 + 3)
    x["vendor_avg_delay"] = x["CUM_DLY"] / x["CUM_LATE"].replace(0, np.nan)
    x["vendor_avg_delay"] = x["vendor_avg_delay"].fillna(0)
    x["vendor_history_n"] = x["CUM_N"]
    x["planned_lt"] = x["PLANNED_LT"]
    x["log_value"] = np.log1p(x["NETWR"])
    x["items_in_po"] = x.groupby("EBELN")["EBELP"].transform("size")
    typical = x.groupby(["MATNR", "WERKS"])["MENGE"].transform("median")
    x["qty_vs_typical"] = x["MENGE"] / typical.replace(0, np.nan)
    x["eindt_month"] = x["EINDT"].dt.month
    x["bedat_month"] = x["BEDAT"].dt.month
    x["is_import"] = x["IMPORT"].astype(int)
    x["LATE"] = ~(x["FIRST_GR"].notna() & (x["DELAY_DAYS"] <= 0))
    for c in CATS:
        x[c] = pd.Categorical(x[c].astype(str))
    return x


def _clf(seed=42):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          categorical_features="from_dtype", random_state=seed)


def train(po: pd.DataFrame, as_of: pd.Timestamp, test_days: int = 120, seed: int = 42):
    x = build_features(po, as_of)
    labelled = x[x["DUE"] & (x["vendor_history_n"] > 0)]
    cut = as_of - pd.Timedelta(days=test_days)
    tr, te = labelled[labelled["EINDT"] < cut], labelled[labelled["EINDT"] >= cut]
    model = _clf(seed).fit(tr[FEATURES], tr["LATE"])
    p = model.predict_proba(te[FEATURES])[:, 1]
    y = te["LATE"].to_numpy()
    base = te["vendor_late_rate"].to_numpy()
    k = max(1, int(len(p) * 0.2))
    top = np.argsort(-p)[:k]
    metrics = {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
               "brier": float(brier_score_loss(y, p)), "baseline_auc_vendor_rate": float(roc_auc_score(y, base)),
               "late_rate_test": float(y.mean()), "precision_top20pct": float(y[top].mean()),
               "train_rows": int(len(tr)), "test_rows": int(len(te)),
               "test_window": f"{cut.date()} to {as_of.date()}"}
    pi = permutation_importance(model, te[FEATURES], y, scoring="roc_auc", n_repeats=5, random_state=seed)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std})
                  .assign(label=lambda d: d["feature"].map(LABELS))
                  .sort_values("importance", ascending=False))
    # reliability curve on the test set
    bins = pd.qcut(p, q=10, duplicates="drop")
    calib = (pd.DataFrame({"p": p, "y": y, "bin": bins}).groupby("bin", observed=True)
             .agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True))

    # refit on everything labelled, then score open items
    final = _clf(seed).fit(labelled[FEATURES], labelled["LATE"])
    open_ = x[x["OPEN_QTY"] > 0].copy()
    open_["RISK"] = final.predict_proba(open_[FEATURES])[:, 1]
    open_["STATUS"] = np.where(open_["EINDT"] < as_of, "Already overdue", "Not yet due")
    open_["VALUE_AT_RISK"] = open_["RISK"] * open_["OPEN_VAL"]
    cols = ["EBELN", "EBELP", "VENDOR", "LAND1", "TXZ01", "PLANT", "BEDAT", "EINDT", "OPEN_QTY", "MEINS",
            "OPEN_VAL", "RISK", "VALUE_AT_RISK", "STATUS", "vendor_late_rate", "vendor_late_rate_90d",
            "planned_lt"]
    scored = open_[cols].sort_values("RISK", ascending=False).reset_index(drop=True)
    return {"model": final, "metrics": metrics, "importance": importance, "calibration": calib,
            "scored": scored}
