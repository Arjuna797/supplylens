"""Procurement KPIs: on-time delivery, spend, open POs, vendor scorecard."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _due_lines(po: pd.DataFrame, start, end, as_of) -> pd.DataFrame:
    d = po[po["DUE"] & (po["EINDT"] >= start) & (po["EINDT"] <= min(end, as_of))]
    return d


def otd(po: pd.DataFrame, start, end, as_of, tolerance: int = 0) -> dict:
    """Vendor on-time delivery: share of due schedule lines whose first GR <= delivery date + tolerance.
    Lines that are due but not yet received count as late."""
    d = _due_lines(po, start, end, as_of)
    if d.empty:
        return {"otd": np.nan, "lines": 0, "late": 0, "avg_delay": np.nan}
    on_time = d["FIRST_GR"].notna() & (d["DELAY_DAYS"] <= tolerance)
    late = d[~on_time]
    delay = np.where(late["FIRST_GR"].notna(), late["DELAY_DAYS"], (as_of - late["EINDT"]).dt.days)
    return {"otd": on_time.mean(), "lines": len(d), "late": int((~on_time).sum()),
            "avg_delay": float(np.mean(delay)) if len(delay) else 0.0}


def otd_monthly(po: pd.DataFrame, as_of, tolerance: int = 0, group: str | None = None) -> pd.DataFrame:
    d = po[po["DUE"]].copy()
    d["ON_TIME"] = d["FIRST_GR"].notna() & (d["DELAY_DAYS"] <= tolerance)
    keys = ["EINDT_MONTH"] + ([group] if group else [])
    out = d.groupby(keys, as_index=False).agg(OTD=("ON_TIME", "mean"), LINES=("ON_TIME", "size"))
    cur = as_of.to_period("M").to_timestamp()
    return out[out["EINDT_MONTH"] < cur]


def spend_monthly(po_period: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    p = po_period[po_period["LOEKZ"] == ""]
    keys = ["MONTH"] + ([group] if group else [])
    return p.groupby(keys, as_index=False)["NETWR"].sum()


def spend_by(po_period: pd.DataFrame, col: str, top: int | None = None) -> pd.DataFrame:
    p = po_period[po_period["LOEKZ"] == ""]
    out = p.groupby(col, as_index=False).agg(SPEND=("NETWR", "sum"), LINES=("EBELP", "size"))
    out = out.sort_values("SPEND", ascending=False)
    out["SHARE"] = out["SPEND"] / out["SPEND"].sum()
    return out.head(top) if top else out


def open_po_kpis(po: pd.DataFrame) -> dict:
    o = po[po["OPEN_VAL"] > 0]
    overdue = o[o["DAYS_OVERDUE"] > 0]
    return {"open_value": o["OPEN_VAL"].sum(), "open_lines": len(o), "open_pos": o["EBELN"].nunique(),
            "overdue_value": overdue["OPEN_VAL"].sum(), "overdue_lines": len(overdue)}


def open_po_status(po: pd.DataFrame) -> pd.DataFrame:
    o = po[po["OPEN_VAL"] > 0].copy()
    d = o["DAYS_OVERDUE"]
    labels = ["Overdue >30 d", "Overdue 1-30 d", "Due in 0-7 d", "Due in 8-30 d", "Due >30 d"]
    o["STATUS"] = np.select([d > 30, d > 0, d > -8, d > -31], labels[:4], default=labels[4])
    out = o.groupby("STATUS").agg(VALUE=("OPEN_VAL", "sum"), LINES=("EBELP", "size")).reindex(labels)
    return out.fillna(0).reset_index()


def open_po_history(po: pd.DataFrame, ekbe: pd.DataFrame, as_of, months: int = 12) -> pd.DataFrame:
    """Month-end open PO value reconstructed from PO dates and GR postings."""
    p = po[po["LOEKZ"] == ""][["EBELN", "EBELP", "BEDAT", "MENGE", "NETPR"]]
    grs = ekbe[ekbe["VGABE"] == "1"].merge(p[["EBELN", "EBELP"]], on=["EBELN", "EBELP"])
    ends = [as_of] + [(as_of.to_period("M") - k).to_timestamp(how="end").normalize() for k in range(1, months)]
    rows = []
    for e in ends:
        live = p[p["BEDAT"] <= e]
        rec = grs[grs["BUDAT"] <= e].groupby(["EBELN", "EBELP"])["MENGE"].sum().rename("REC").reset_index()
        x = live.merge(rec, on=["EBELN", "EBELP"], how="left").fillna({"REC": 0})
        rows.append((e, ((x["MENGE"] - x["REC"]).clip(lower=0) * x["NETPR"]).sum()))
    return pd.DataFrame(rows, columns=["DATE", "VALUE"]).sort_values("DATE").reset_index(drop=True)


def vendor_scorecard(po: pd.DataFrame, po_period: pd.DataFrame, inv_items: pd.DataFrame,
                     start, end, as_of, tolerance: int = 0) -> pd.DataFrame:
    spend = spend_by(po_period, "VENDOR")[["VENDOR", "SPEND", "LINES"]]
    d = _due_lines(po, start, end, as_of).copy()
    d["OT"] = d["FIRST_GR"].notna() & (d["DELAY_DAYS"] <= tolerance)
    d["DLY"] = np.where(d["FIRST_GR"].notna(), d["DELAY_DAYS"].clip(lower=0),
                        (as_of - d["EINDT"]).dt.days)
    perf = d.groupby("VENDOR", as_index=False).agg(OTD=("OT", "mean"), AVG_DELAY=("DLY", "mean"),
                                                   DUE_LINES=("OT", "size"),
                                                   COUNTRY=("LAND1", "first"))
    ii = inv_items.merge(po[["EBELN", "EBELP", "VENDOR"]], on=["EBELN", "EBELP"])
    pv = ii.groupby("VENDOR", as_index=False).agg(
        PRICE_VAR=("PRICE_VAR_VAL", "sum"),
        PV_RATE=("PRICE_VAR_PCT", lambda s: (s.abs() > 0.002).mean()))
    open_ = po[po["OPEN_VAL"] > 0].groupby("VENDOR", as_index=False)["OPEN_VAL"].sum()
    sc = (spend.merge(perf, on="VENDOR", how="outer").merge(pv, on="VENDOR", how="left")
          .merge(open_, on="VENDOR", how="left"))
    sc = sc.fillna({"SPEND": 0, "OPEN_VAL": 0, "PRICE_VAR": 0, "LINES": 0})
    return sc.sort_values("SPEND", ascending=False)


def delay_distribution(po: pd.DataFrame, start, end, as_of) -> pd.Series:
    d = _due_lines(po, start, end, as_of)
    return d.loc[d["FIRST_GR"].notna(), "DELAY_DAYS"].clip(-10, 45)
