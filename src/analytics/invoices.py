"""Invoice verification KPIs: blocked invoices aging and GR/IR clearing account."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C

BUCKETS = [b[2] for b in C.AGING_BUCKETS]


def blocked_kpis(inv: pd.DataFrame) -> dict:
    b = inv[inv["BLOCKED"]]
    return {"count": len(b), "value": b["RMWWR"].sum(),
            "over_90": b.loc[b["AGE_DAYS"] > 90, "RMWWR"].sum(),
            "past_due_value": b.loc[b["PAST_DUE"], "RMWWR"].sum(),
            "vendors": b["LIFNR"].nunique()}


def blocked_aging_by_reason(inv: pd.DataFrame) -> pd.DataFrame:
    b = inv[inv["BLOCKED"]]
    return (b.groupby(["AGING", "BLOCK_REASON"], as_index=False)
            .agg(VALUE=("RMWWR", "sum"), COUNT=("BELNR", "count")))


def blocked_aging_table(inv: pd.DataFrame) -> pd.DataFrame:
    """Vendor x aging-bucket pivot of blocked invoice value (the classic SAC aging table)."""
    b = inv[inv["BLOCKED"]]
    if b.empty:
        return pd.DataFrame(columns=["Vendor"] + BUCKETS + ["Total", "Invoices"])
    pv = b.pivot_table(index="VENDOR", columns="AGING", values="RMWWR", aggfunc="sum", fill_value=0)
    pv = pv.reindex(columns=BUCKETS, fill_value=0)
    pv["Total"] = pv.sum(axis=1)
    pv["Invoices"] = b.groupby("VENDOR")["BELNR"].count()
    return pv.sort_values("Total", ascending=False).reset_index().rename(columns={"VENDOR": "Vendor"})


def blocked_list(inv: pd.DataFrame) -> pd.DataFrame:
    b = inv[inv["BLOCKED"]].sort_values("AGE_DAYS", ascending=False)
    out = b[["BELNR", "XBLNR", "VENDOR", "PLANT", "EBELN", "BLDAT", "DUE_DATE", "RMWWR", "BLOCK_REASON",
             "ZLSPR", "AGE_DAYS", "AGING"]].copy()
    out["BLDAT"] = out["BLDAT"].dt.date
    out["DUE_DATE"] = out["DUE_DATE"].dt.date
    return out


def grir_kpis(grir: pd.DataFrame) -> dict:
    pos = grir.loc[grir["BALANCE"] > 0, "BALANCE"].sum()
    neg = grir.loc[grir["BALANCE"] < 0, "BALANCE"].sum()
    return {"net": pos + neg, "gr_not_ir": pos, "ir_not_gr": neg, "items": len(grir),
            "over_90": grir.loc[grir["AGE_DAYS"] > 90, "BALANCE"].abs().sum()}


def grir_aging(grir: pd.DataFrame) -> pd.DataFrame:
    return (grir.groupby(["AGING", "TYPE"], as_index=False)
            .agg(VALUE=("BALANCE", "sum"), ITEMS=("EBELN", "count")))


def grir_history(po: pd.DataFrame, ekbe: pd.DataFrame, as_of, months: int = 12) -> pd.DataFrame:
    keys = po[["EBELN", "EBELP"]].drop_duplicates()
    e = ekbe.merge(keys, on=["EBELN", "EBELP"])
    e = e.assign(SIGNED=np.where(e["VGABE"] == "1", e["DMBTR"], -e["DMBTR"]))
    ends = [as_of] + [(as_of.to_period("M") - k).to_timestamp(how="end").normalize() for k in range(1, months)]
    rows = [(d, e.loc[e["BUDAT"] <= d, "SIGNED"].sum()) for d in ends]
    return pd.DataFrame(rows, columns=["DATE", "VALUE"]).sort_values("DATE").reset_index(drop=True)


def blocked_history(inv: pd.DataFrame, months: int = 12) -> pd.DataFrame:
    """Blocked invoice value by invoice month (current status)."""
    b = inv[inv["BLOCKED"]]
    return b.groupby("MONTH", as_index=False)["RMWWR"].sum().tail(months)
