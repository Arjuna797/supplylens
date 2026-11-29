"""Inventory KPIs: stock value, slow-moving, ABC/XYZ, stock history."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C


def stock_kpis(stock: pd.DataFrame, slow_days: int) -> dict:
    total = stock["VALUE"].sum()
    slow_mask = slow_moving_mask(stock, slow_days)
    slow_val = stock.loc[slow_mask, "VALUE"].sum()
    return {
        "total_value": total,
        "unrestricted": stock["VAL_UNRESTRICTED"].sum(),
        "quality": stock["VAL_QI"].sum(),
        "blocked": stock["VAL_BLOCKED"].sum(),
        "slow_value": slow_val,
        "slow_pct": slow_val / total if total else 0.0,
        "slow_count": int(slow_mask.sum()),
        "sku_count": int((stock["QTY_TOTAL"] > 0).sum()),
    }


def slow_moving_mask(stock: pd.DataFrame, slow_days: int) -> pd.Series:
    """Stock on hand with no goods issue (261/201/601) in the last ``slow_days`` days."""
    no_recent = stock["DAYS_SINCE_GI"].isna() | (stock["DAYS_SINCE_GI"] > slow_days)
    return (stock["QTY_TOTAL"] > 0) & no_recent


def movement_buckets(stock: pd.DataFrame) -> pd.DataFrame:
    """Stock value by days since last goods issue."""
    labels = ["0-90 days", "91-180 days", "181-365 days", ">365 days", "No issue (24m)"]
    d = stock["DAYS_SINCE_GI"]
    b = np.select([d <= 90, d <= 180, d <= 365, d > 365], labels[:4], default=labels[4])
    out = (stock.assign(BUCKET=b).groupby("BUCKET")
           .agg(VALUE=("VALUE", "sum"), SKUS=("MATNR", "count")).reindex(labels).fillna(0).reset_index())
    return out


def by_plant_sloc(stock: pd.DataFrame) -> pd.DataFrame:
    return (stock.groupby(["WERKS", "PLANT", "LGORT", "LGOBE"], as_index=False)
            .agg(VALUE=("VALUE", "sum"), UNRESTRICTED=("VAL_UNRESTRICTED", "sum"),
                 QUALITY=("VAL_QI", "sum"), BLOCKED=("VAL_BLOCKED", "sum"), SKUS=("MATNR", "nunique")))


def abc_xyz(stock: pd.DataFrame, movements: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """ABC on 12-month consumption value, XYZ on coefficient of variation of monthly qty."""
    a, b = C.ABC_THRESHOLDS
    df = stock.groupby(["MATNR", "WERKS"], as_index=False).agg(
        MAKTX=("MAKTX", "first"), MATKL=("MATKL", "first"), PLANT=("PLANT", "first"),
        CONS_VAL=("CONS_VAL_12M", "sum"), STOCK_VAL=("VALUE", "sum"))
    df = df.sort_values("CONS_VAL", ascending=False).reset_index(drop=True)
    tot = df["CONS_VAL"].sum()
    df["CUM_SHARE"] = df["CONS_VAL"].cumsum() / tot if tot else 0
    prev = df["CUM_SHARE"].shift(fill_value=0)
    df["ABC"] = np.where(prev < a, "A", np.where(prev < b, "B", "C"))
    df.loc[df["CONS_VAL"] <= 0, "ABC"] = "C"

    start = (as_of - pd.DateOffset(months=12)).to_period("M").to_timestamp()
    end = as_of.to_period("M").to_timestamp()           # exclude the partial current month
    mi = movements[movements["IS_ISSUE"] & (movements["MONTH"] >= start) & (movements["MONTH"] < end)]
    monthly = mi.pivot_table(index=["MATNR", "WERKS"], columns="MONTH", values="MENGE",
                             aggfunc="sum", fill_value=0)
    months = pd.date_range(start, end, freq="MS", inclusive="left")
    monthly = monthly.reindex(columns=months, fill_value=0)
    cv = (monthly.std(axis=1) / monthly.mean(axis=1).replace(0, np.nan)).rename("CV").reset_index()
    df = df.merge(cv, on=["MATNR", "WERKS"], how="left")
    x, y = C.XYZ_THRESHOLDS
    df["XYZ"] = np.where(df["CV"] <= x, "X", np.where(df["CV"] <= y, "Y", "Z"))
    return df


def stock_value_history(stock: pd.DataFrame, movements: pd.DataFrame, as_of: pd.Timestamp,
                        months: int = 12) -> pd.DataFrame:
    """Roll current stock back through MSEG (MB5B-style) to month-end values at current price."""
    key = ["MATNR", "WERKS"]
    cur = stock.groupby(key, as_index=False).agg(QTY=("QTY_TOTAL", "sum"), PRICE=("PRICE", "first"))
    mv = movements[movements["IS_ISSUE"] | movements["IS_RECEIPT"]].copy()
    mv["SIGNED"] = np.where(mv["IS_RECEIPT"], mv["MENGE"], -mv["MENGE"])
    ends = [as_of] + [(as_of.to_period("M") - k).to_timestamp(how="end").normalize() for k in range(1, months)]
    rows = []
    for e in ends:
        after = mv[mv["BUDAT_MKPF"] > e].groupby(key)["SIGNED"].sum().rename("NET_AFTER").reset_index()
        q = cur.merge(after, on=key, how="left").fillna({"NET_AFTER": 0})
        val = ((q["QTY"] - q["NET_AFTER"]).clip(lower=0) * q["PRICE"]).sum()
        rows.append((e, val))
    return pd.DataFrame(rows, columns=["DATE", "VALUE"]).sort_values("DATE").reset_index(drop=True)


def top_slow_movers(stock: pd.DataFrame, slow_days: int, n: int = 25) -> pd.DataFrame:
    s = stock[slow_moving_mask(stock, slow_days)].copy()
    s["LAST_GI"] = s["LAST_GI"].dt.date
    cols = ["MATNR", "MAKTX", "PLANT", "LGOBE", "MTART", "QTY_TOTAL", "MEINS", "VALUE", "LAST_GI",
            "DAYS_SINCE_GI"]
    return s.sort_values("VALUE", ascending=False)[cols].head(n)
