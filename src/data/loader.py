"""Load SAP-table CSVs and build the analytic 'model' (the SAC-model equivalent).

The raw tables are joined once into a handful of wide fact tables:

* ``stock``     MARD x MBEW x MARA x MAKT        -> one row per material / plant / sloc
* ``movements`` MSEG                              -> goods receipts & issues with valuation
* ``po``        EKPO x EKKO x EKET x EKBE x LFA1  -> one row per PO item with delivery KPIs
* ``invoices``  RBKP x RSEG x LFA1                -> one row per invoice with block reason & age
* ``grir``      EKBE aggregated                   -> GR value vs IR value per PO item
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

NUMERIC = {"LABST", "INSME", "SPEME", "VERPR", "STPRS", "PEINH", "MENGE", "DMBTR", "NETPR", "NETWR",
           "WEMNG", "RMWWR", "WRBTR", "ZBD1T", "EISBE", "PLIFZ", "EBELP", "BUZEI", "ZEILE", "ETENR",
           "MJAHR", "GJAHR"}
DATES = {"BEDAT", "EINDT", "BUDAT", "BUDAT_MKPF", "BLDAT", "ERSDA"}
TABLES = ["T001W", "T001L", "T023T", "T024", "LFA1", "LFB1", "MARA", "MAKT", "MARC", "MBEW", "MARD",
          "MSEG", "EKKO", "EKPO", "EKET", "EKBE", "RBKP", "RSEG", "_META"]


def read_tables(raw_dir: Path = C.RAW_DIR) -> dict[str, pd.DataFrame]:
    out = {}
    for name in TABLES:
        df = pd.read_csv(raw_dir / f"{name}.csv", dtype=str, keep_default_na=False)
        for col in df.columns:
            if col in NUMERIC:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif col in DATES:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        out[name] = df
    return out


def aging_bucket(days: pd.Series) -> pd.Series:
    labels = [b[2] for b in C.AGING_BUCKETS]
    edges = [-10_000] + [b[1] for b in C.AGING_BUCKETS]
    return pd.cut(days, bins=edges, labels=labels).astype(str)


@dataclass
class MMModel:
    as_of: pd.Timestamp
    tables: dict[str, pd.DataFrame]
    material: pd.DataFrame
    stock: pd.DataFrame
    movements: pd.DataFrame
    po: pd.DataFrame
    invoices: pd.DataFrame
    invoice_items: pd.DataFrame
    grir: pd.DataFrame
    vendors: pd.DataFrame
    meta: dict = field(default_factory=dict)


def build_model(t: dict[str, pd.DataFrame]) -> MMModel:
    meta = dict(zip(t["_META"]["KEY"], t["_META"]["VALUE"]))
    as_of = pd.Timestamp(meta["AS_OF"])

    material = (t["MARA"].merge(t["MAKT"][["MATNR", "MAKTX"]], on="MATNR")
                .merge(t["T023T"], on="MATKL", how="left"))
    material["MTART_TXT"] = material["MTART"].map(C.MATERIAL_TYPES)

    price = t["MBEW"].assign(PRICE=lambda d: np.where(d["VPRSV"] == "S", d["STPRS"], d["VERPR"]) / d["PEINH"])
    price = price.rename(columns={"BWKEY": "WERKS"})[["MATNR", "WERKS", "VPRSV", "PRICE"]]

    # ------------------------------------------------------------------ stock
    stock = (t["MARD"].merge(price, on=["MATNR", "WERKS"], how="left")
             .merge(material, on="MATNR", how="left")
             .merge(t["T001L"], on=["WERKS", "LGORT"], how="left"))
    stock["PLANT"] = stock["WERKS"].map(C.PLANTS)
    stock["QTY_TOTAL"] = stock[["LABST", "INSME", "SPEME"]].sum(axis=1)
    stock["VAL_UNRESTRICTED"] = stock["LABST"] * stock["PRICE"]
    stock["VAL_QI"] = stock["INSME"] * stock["PRICE"]
    stock["VAL_BLOCKED"] = stock["SPEME"] * stock["PRICE"]
    stock["VALUE"] = stock["QTY_TOTAL"] * stock["PRICE"]

    # ------------------------------------------------------------------ movements
    mv = t["MSEG"].merge(material[["MATNR", "MAKTX", "MTART", "MATKL"]], on="MATNR", how="left")
    mv["IS_ISSUE"] = mv["BWART"].isin(C.ISSUE_MOVEMENT_TYPES)
    mv["IS_RECEIPT"] = mv["BWART"].isin(C.GR_MOVEMENT_TYPES)
    mv["MONTH"] = mv["BUDAT_MKPF"].dt.to_period("M").dt.to_timestamp()
    last_gi = (mv[mv["IS_ISSUE"]].groupby(["MATNR", "WERKS"])["BUDAT_MKPF"].max()
               .rename("LAST_GI").reset_index())
    stock = stock.merge(last_gi, on=["MATNR", "WERKS"], how="left")
    stock["DAYS_SINCE_GI"] = (as_of - stock["LAST_GI"]).dt.days
    cons12 = (mv[mv["IS_ISSUE"] & (mv["BUDAT_MKPF"] > as_of - pd.Timedelta(days=365))]
              .groupby(["MATNR", "WERKS"]).agg(CONS_QTY_12M=("MENGE", "sum"), CONS_VAL_12M=("DMBTR", "sum"))
              .reset_index())
    stock = stock.merge(cons12, on=["MATNR", "WERKS"], how="left").fillna({"CONS_QTY_12M": 0, "CONS_VAL_12M": 0})
    daily = stock["CONS_QTY_12M"] / 365
    stock["DAYS_OF_COVER"] = np.where(daily > 0, stock["QTY_TOTAL"] / daily.replace(0, np.nan), np.inf)

    # ------------------------------------------------------------------ vendors
    vendors = t["LFA1"].merge(t["LFB1"][["LIFNR", "ZTERM"]], on="LIFNR", how="left")
    vendors["VENDOR"] = vendors["NAME1"]
    vendors["IMPORT"] = vendors["LAND1"] != "IN"

    # ------------------------------------------------------------------ purchase orders
    ekbe = t["EKBE"]
    gr = ekbe[ekbe["VGABE"] == "1"].groupby(["EBELN", "EBELP"]).agg(
        FIRST_GR=("BUDAT", "min"), LAST_GR=("BUDAT", "max"), GR_QTY=("MENGE", "sum"),
        GR_VAL=("DMBTR", "sum"), N_GR=("BELNR", "count")).reset_index()
    ir = ekbe[ekbe["VGABE"] == "2"].groupby(["EBELN", "EBELP"]).agg(
        FIRST_IR=("BUDAT", "min"), IR_QTY=("MENGE", "sum"), IR_VAL=("DMBTR", "sum")).reset_index()
    po = (t["EKPO"].merge(t["EKKO"][["EBELN", "BSART", "LIFNR", "EKGRP", "BEDAT"]], on="EBELN")
          .merge(t["EKET"][["EBELN", "EBELP", "EINDT"]], on=["EBELN", "EBELP"])
          .merge(gr, on=["EBELN", "EBELP"], how="left")
          .merge(ir, on=["EBELN", "EBELP"], how="left")
          .merge(vendors[["LIFNR", "VENDOR", "LAND1", "IMPORT", "ORT01"]], on="LIFNR", how="left")
          .merge(material[["MATNR", "MTART", "WGBEZ"]], on="MATNR", how="left"))
    for c in ["GR_QTY", "GR_VAL", "IR_QTY", "IR_VAL", "N_GR"]:
        po[c] = po[c].fillna(0)
    po["PLANT"] = po["WERKS"].map(C.PLANTS)
    po["OPEN_QTY"] = np.where((po["LOEKZ"] == "") & (po["ELIKZ"] == ""),
                              (po["MENGE"] - po["GR_QTY"]).clip(lower=0), 0)
    po["OPEN_VAL"] = po["OPEN_QTY"] * po["NETPR"] / po["PEINH"]
    po["DELAY_DAYS"] = (po["FIRST_GR"] - po["EINDT"]).dt.days
    po["DUE"] = (po["EINDT"] <= as_of) & (po["LOEKZ"] == "")
    po["ON_TIME"] = po["DUE"] & po["FIRST_GR"].notna() & (po["DELAY_DAYS"] <= 0)
    po["PLANNED_LT"] = (po["EINDT"] - po["BEDAT"]).dt.days
    po["MONTH"] = po["BEDAT"].dt.to_period("M").dt.to_timestamp()
    po["EINDT_MONTH"] = po["EINDT"].dt.to_period("M").dt.to_timestamp()
    po["DAYS_OVERDUE"] = np.where(po["OPEN_QTY"] > 0, (as_of - po["EINDT"]).dt.days, np.nan)

    # ------------------------------------------------------------------ GR/IR
    grir = po[["EBELN", "EBELP", "LIFNR", "VENDOR", "MATNR", "TXZ01", "WERKS", "PLANT", "MATKL",
               "GR_QTY", "IR_QTY", "GR_VAL", "IR_VAL", "LAST_GR", "FIRST_IR", "BEDAT"]].copy()
    grir["BALANCE"] = (grir["GR_VAL"] - grir["IR_VAL"]).round(2)
    grir = grir[grir["BALANCE"].abs() > 1].copy()
    grir["TYPE"] = np.where(grir["BALANCE"] > 0, "GR not invoiced", "Invoiced, not received")
    ref = grir["LAST_GR"].where(grir["BALANCE"] > 0, grir["FIRST_IR"]).fillna(grir["BEDAT"])
    grir["AGE_DAYS"] = (as_of - ref).dt.days
    grir["AGING"] = aging_bucket(grir["AGE_DAYS"])

    # ------------------------------------------------------------------ invoices
    rseg = t["RSEG"].merge(material[["MATNR", "MAKTX", "MATKL"]], on="MATNR", how="left")
    reasons = rseg.groupby("BELNR").agg(
        WERKS=("WERKS", "first"), EBELN=("EBELN", "first"), N_ITEMS=("BUZEI", "count"),
        PRICE_BLOCK=("SPGRG", lambda s: (s == "X").any()),
        QTY_BLOCK=("SPGRM", lambda s: (s == "X").any()),
        MANUAL_BLOCK=("SPGRQ", lambda s: (s == "X").any())).reset_index()
    inv = (t["RBKP"].merge(reasons, on="BELNR", how="left")
           .merge(vendors[["LIFNR", "VENDOR", "LAND1"]], on="LIFNR", how="left"))
    inv["PLANT"] = inv["WERKS"].map(C.PLANTS)
    inv["BLOCKED"] = inv["ZLSPR"] != ""
    inv["BLOCK_REASON"] = np.select(
        [inv["PRICE_BLOCK"] & inv["QTY_BLOCK"], inv["PRICE_BLOCK"], inv["QTY_BLOCK"], inv["MANUAL_BLOCK"]],
        ["Price + Quantity", "Price variance", "Quantity variance", "Manual block"], default="")
    inv.loc[inv["BLOCKED"] & (inv["BLOCK_REASON"] == ""), "BLOCK_REASON"] = "Manual block"
    inv["AGE_DAYS"] = (as_of - inv["BLDAT"]).dt.days
    inv["AGING"] = aging_bucket(inv["AGE_DAYS"])
    inv["DUE_DATE"] = inv["BLDAT"] + pd.to_timedelta(inv["ZBD1T"], unit="D")
    inv["PAST_DUE"] = inv["DUE_DATE"] < as_of
    inv["MONTH"] = inv["BLDAT"].dt.to_period("M").dt.to_timestamp()

    # price variance per invoice item (invoice price vs PO price)
    items = rseg.merge(t["EKPO"][["EBELN", "EBELP", "NETPR"]], on=["EBELN", "EBELP"], how="left")
    items["INV_PRICE"] = items["WRBTR"] / items["MENGE"].replace(0, np.nan)
    items["PRICE_VAR_PCT"] = items["INV_PRICE"] / items["NETPR"] - 1
    items["PRICE_VAR_VAL"] = items["WRBTR"] - items["MENGE"] * items["NETPR"]

    return MMModel(as_of=as_of, tables=t, material=material, stock=stock, movements=mv, po=po,
                   invoices=inv, invoice_items=items, grir=grir, vendors=vendors, meta=meta)


def ensure_data(raw_dir: Path = C.RAW_DIR) -> None:
    """Generate the synthetic dataset on first run (keeps the repo free of large CSVs)."""
    if not (raw_dir / "_META.csv").exists():
        from src.data.generator import generate, save
        save(generate(), raw_dir)


def load_model(raw_dir: Path = C.RAW_DIR) -> MMModel:
    ensure_data(raw_dir)
    return build_model(read_tables(raw_dir))
