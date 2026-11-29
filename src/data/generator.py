"""Synthetic SAP MM data generator.

Produces CSVs that mirror the field names of standard SAP ECC / S/4HANA tables, so
the analytics layer can later be pointed at a real extract (SE16N / CDS / OData)
without code changes.

Tables produced
---------------
Org / master : T001W, T001L, T023T, T024, LFA1, LFB1, MARA, MAKT, MARC, MBEW
Stock        : MARD
Movements    : MSEG          (101 GR, 261/201/601 goods issues)
Purchasing   : EKKO, EKPO, EKET, EKBE  (VGABE 1 = GR, 2 = IR)
Invoices     : RBKP, RSEG    (ZLSPR payment block, SPGR* blocking reasons)

Behaviour baked in (so dashboards and ML have real signal to find)
-----------------------------------------------------------------
* Pareto-shaped consumption -> natural ABC split; stable / erratic / lumpy demand -> XYZ
* Phase-outs -> genuine slow-moving & dead stock
* Pump-season (Mar-May) peak, Diwali dip, fiscal-year-end push
* Vendor-specific reliability, drift over time, monsoon delays for domestic
  suppliers, Chinese-New-Year delays for CN imports, large-order effect
* Price variances & quantity mismatches -> MIRO payment blocks; invoices posted
  before GR -> negative GR/IR; un-invoiced GRs -> positive GR/IR
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

# --------------------------------------------------------------------------- catalogue
# (MATKL, text, MTART, MEINS, purchasing group, (price_lo, price_hi), count, templates)
GROUPS = [
    ("STEEL", "Steel & Alloys", "ROH", "KG", "P01", (62, 190), 45,
     ["HR Coil {t}mm IS2062", "CR Sheet {t}mm IS513", "MS Round Bar {d}mm EN8",
      "SS304 Sheet {t}mm", "Alloy Steel Bar {d}mm EN19", "MS Plate {t}mm E250"]),
    ("CASTING", "Castings & Forgings", "ROH", "EA", "P01", (850, 14000), 40,
     ["Pump Casing Casting CI-{n}", "Impeller Casting CF8-{n}", "Valve Body Forging A105-{n}",
      "Bearing Housing Casting {n}", "Bonnet Casting WCB-{n}"]),
    ("POLYMER", "Polymers & Rubber", "ROH", "KG", "P02", (110, 480), 35,
     ["PP Granules Grade H{n}", "HDPE Resin {n}", "Nitrile Rubber Compound N{n}",
      "PTFE Rod {d}mm", "EPDM Compound E{n}"]),
    ("CHEM", "Chemicals & Coatings", "ROH", "L", "P02", (140, 920), 25,
     ["Epoxy Primer RAL{n}", "PU Topcoat RAL{n}", "Degreasing Solvent DS-{n}",
      "Phosphating Chemical PC-{n}"]),
    ("ELECTR", "Electrical Components", "ROH", "EA", "P03", (45, 26000), 60,
     ["Induction Motor {kw}kW 4P IE3", "Contactor {a}A AC3", "Terminal Block {a}A",
      "MCB {a}A C-Curve", "Capacitor {n}uF 440V", "Cable Gland PG{n}"]),
    ("BEARING", "Bearings", "ERSA", "EA", "P04", (160, 8500), 55,
     ["Ball Bearing 62{n} 2RS", "Taper Roller Bearing 302{n}", "Cyl Roller Bearing NU2{n}",
      "Angular Contact Bearing 73{n}B"]),
    ("SEAL", "Mech. Seals & Gaskets", "ERSA", "EA", "P04", (220, 16000), 35,
     ["Mechanical Seal {d}mm Type-{n}", "Spiral Wound Gasket {d}NB", "O-Ring Kit OR-{n}",
      "Gland Packing {d}mm"]),
    ("SPARES", "Machine Spares", "ERSA", "EA", "P04", (300, 22000), 60,
     ["V-Belt B{n}", "Hydraulic Filter HF-{n}", "Coupling Spider L{n}", "CNC Tool Holder BT40-{n}",
      "Proximity Sensor M{d}", "Solenoid Valve SV-{n}"]),
    ("FASTNR", "Fasteners", "HIBE", "EA", "P05", (2, 65), 60,
     ["Hex Bolt M{m}x{l} 8.8", "Hex Nut M{m} Gr8", "Plain Washer M{m}", "Allen Screw M{m}x{l} 12.9",
      "Stud M{m}x{l} B7"]),
    ("LUBRIC", "Lubricants", "HIBE", "L", "P05", (180, 680), 20,
     ["Gear Oil ISO VG {v}", "Hydraulic Oil HLP {v}", "EP Grease Grade {n}", "Cutting Oil CO-{n}"]),
    ("PACK", "Packaging", "HIBE", "EA", "P05", (14, 950), 30,
     ["Corrugated Box {s}", "Wooden Pallet {s}", "Stretch Film {d}mm Roll", "VCI Bag {s}"]),
    ("SAFETY", "Safety & Consumables", "HIBE", "EA", "P05", (28, 1600), 35,
     ["Safety Gloves Size-{n}", "Welding Electrode E6013 {t}mm Pkt", "Grinding Disc {d}in",
      "Safety Goggles SG-{n}", "Cutting Wheel {d}in"]),
    ("SUBASSY", "Sub-Assemblies", "HALB", "EA", None, (2200, 42000), 40,
     ["Rotor Assembly R-{n}", "Machined Shaft S-{n}", "Machined Impeller I-{n}", "Stator Assembly ST-{n}"]),
    ("FG-PUMP", "Pumps", "FERT", "EA", None, (24000, 460000), 30,
     ["Centrifugal Pump CP-{n}", "Monoblock Pump MB-{n}", "Submersible Pump SP-{n}",
      "Split Case Pump SC-{n}"]),
    ("FG-VALVE", "Valves", "FERT", "EA", None, (3200, 155000), 30,
     ["Gate Valve {d}NB PN16", "Ball Valve {d}NB Class150", "Check Valve {d}NB", "Butterfly Valve {d}NB"]),
]
PUMP_LINKED = {"STEEL", "CASTING", "ELECTR", "SUBASSY", "FG-PUMP", "PACK", "POLYMER"}

DOMESTIC_PREFIX = ["Shree", "Apex", "Vardhman", "Sai", "Kaveri", "Deccan", "Western", "Precision",
                   "Unity", "Sterling", "Supreme", "Indus", "Narmada", "Trident", "Allied", "Royal",
                   "Pioneer", "Sunrise", "Coastal", "Sahyadri", "Metro", "Ganga", "Vishwa", "Nilgiri",
                   "Konkan", "Aravali", "Mahalaxmi", "Jyoti", "Tapti", "Everest"]
DOMAIN_WORDS = {
    "P01": ["Steels", "Metals", "Alloys", "Castings", "Forgings"],
    "P02": ["Polymers", "Plastics", "Rubber Works", "Chemicals", "Coatings"],
    "P03": ["Electricals", "Electro Systems", "Motors", "Switchgear"],
    "P04": ["Bearings", "Engineering", "Hydraulics", "Seals", "Industrial Spares"],
    "P05": ["Packaging", "Industrial Stores", "Safety Products", "Lubricants", "Fasteners"],
}
SUFFIX = ["Pvt Ltd", "Ltd", "Industries", "Enterprises", "& Co"]
CITIES = ["Mumbai", "Pune", "Chennai", "Bengaluru", "Ahmedabad", "Rajkot", "Coimbatore", "Ludhiana",
          "Faridabad", "Nashik", "Aurangabad", "Hosur", "Vadodara", "Kolkata", "Jamshedpur"]
IMPORT_VENDORS = [  # fictional names
    ("Nordtal Antriebe GmbH", "Stuttgart", "DE", "P03"),
    ("Hanse Dichtungstechnik GmbH", "Hamburg", "DE", "P04"),
    ("Zhejiang Tianrui Bearing Co", "Ningbo", "CN", "P04"),
    ("Suzhou Brightway Electric Co", "Suzhou", "CN", "P03"),
    ("Qingdao Bluesea Polymer Co", "Qingdao", "CN", "P02"),
    ("Kansai Fine Motion KK", "Osaka", "JP", "P04"),
    ("Great Lakes Seal Corp", "Cleveland", "US", "P04"),
    ("Lombardia Componenti SpA", "Brescia", "IT", "P03"),
]


@dataclass
class _Ctx:
    rng: np.random.Generator
    as_of: pd.Timestamp
    start: pd.Timestamp
    months: pd.PeriodIndex


def _fill(template: str, rng: np.random.Generator) -> str:
    return template.format(
        t=rng.choice(["1.2", "1.6", "2.0", "2.5", "3.0", "4.0", "5.0", "6.0", "8.0", "10", "12"]),
        d=int(rng.choice([15, 20, 25, 32, 40, 50, 65, 80, 100, 125, 150, 200])),
        n=int(rng.integers(1, 99)) if "{n}" in template and "62{n}" not in template else
        f"{int(rng.integers(1, 20)):02d}",
        kw=rng.choice(["0.75", "1.5", "2.2", "3.7", "5.5", "7.5", "11", "15", "22", "37"]),
        a=int(rng.choice([6, 10, 16, 25, 32, 40, 63, 100])),
        m=int(rng.choice([6, 8, 10, 12, 16, 20, 24])),
        l=int(rng.choice([20, 25, 30, 40, 50, 60, 80, 100])),
        v=int(rng.choice([32, 46, 68, 100, 150, 220, 320])),
        s=rng.choice(["600x400x400", "800x600x500", "1000x800", "1200x1000", "S", "M", "L"]),
    )


# --------------------------------------------------------------------------- masters
def _org_tables() -> dict[str, pd.DataFrame]:
    t001w = pd.DataFrame({"WERKS": list(C.PLANTS), "NAME1": [f"Plant {v}" for v in C.PLANTS.values()],
                          "ORT01": list(C.PLANTS.values()), "BUKRS": C.COMPANY_CODE, "LAND1": "IN"})
    t001l = pd.DataFrame([(w, l, t) for w in C.PLANTS for l, t in C.STORAGE_LOCATIONS.items()],
                         columns=["WERKS", "LGORT", "LGOBE"])
    t023t = pd.DataFrame([(g[0], g[1]) for g in GROUPS], columns=["MATKL", "WGBEZ"])
    t024 = pd.DataFrame(list(C.PURCHASING_GROUPS.items()), columns=["EKGRP", "EKNAM"])
    return {"T001W": t001w, "T001L": t001l, "T023T": t023t, "T024": t024}


def _vendors(ctx: _Ctx) -> pd.DataFrame:
    rng = ctx.rng
    rows, used = [], set()
    n_dom = {"P01": 9, "P02": 7, "P03": 6, "P04": 8, "P05": 10}
    for ekgrp, n in n_dom.items():
        for _ in range(n):
            while True:
                name = f"{rng.choice(DOMESTIC_PREFIX)} {rng.choice(DOMAIN_WORDS[ekgrp])} {rng.choice(SUFFIX)}"
                if name not in used:
                    used.add(name)
                    break
            rows.append((name, str(rng.choice(CITIES)), "IN", ekgrp))
    rows += IMPORT_VENDORS
    df = pd.DataFrame(rows, columns=["NAME1", "ORT01", "LAND1", "EKGRP_SERVED"])
    df.insert(0, "LIFNR", [f"{100001 + i:010d}" for i in range(len(df))])
    df["KTOKK"] = np.where(df["LAND1"] == "IN", "ZDOM", "ZIMP")
    imp = df["LAND1"] != "IN"
    n = len(df)
    # hidden behavioural parameters (prefixed with _, dropped before saving)
    df["h_late_base"] = np.clip(rng.beta(2, 9, n) + np.where(imp, 0.04, 0), 0.02, 0.55)
    df.loc[rng.choice(n, 4, replace=False), "h_late_base"] += 0.22           # a few poor performers
    df["h_delay_scale"] = rng.uniform(1.5, 7.5, n) * np.where(imp, 1.8, 1.0)
    df["h_lead_time"] = np.where(imp, rng.integers(35, 62, n), rng.integers(6, 24, n))
    df["h_drift"] = rng.choice([0.0, 0.0, 0.0, 0.18, -0.10], n)               # worsening / improving
    df["h_price_factor"] = rng.uniform(0.95, 1.07, n)
    df["h_pv_prob"] = rng.beta(1.5, 12, n)                                    # invoice price variance tendency
    df["h_inv_lag"] = rng.uniform(2, 18, n)
    df["h_weight"] = rng.lognormal(0, 0.7, n)
    df["ZTERM"] = rng.choice(["Z030", "Z045", "Z060"], n, p=[0.35, 0.4, 0.25])
    return df


def _materials(ctx: _Ctx) -> pd.DataFrame:
    rng = ctx.rng
    prefix = {"ROH": 10, "HALB": 20, "FERT": 30, "ERSA": 40, "HIBE": 50}
    counters = {k: 0 for k in prefix}
    rows, seen = [], set()
    for matkl, _, mtart, meins, ekgrp, (plo, phi), count, templates in GROUPS:
        for _ in range(count):
            for _try in range(30):
                txt = _fill(str(rng.choice(templates)), rng)
                if txt not in seen:
                    break
            else:
                txt = f"{txt} V{counters[mtart]}"
            seen.add(txt)
            counters[mtart] += 1
            matnr = f"{prefix[mtart]}{counters[mtart]:06d}"
            price = float(np.exp(rng.uniform(np.log(plo), np.log(phi))))
            unit = meins
            if "Roll" in txt or "Pkt" in txt:
                unit = "EA"
            rows.append((matnr, txt[:40], mtart, matkl, unit, ekgrp, round(price, 2)))
    return pd.DataFrame(rows, columns=["MATNR", "MAKTX", "MTART", "MATKL", "MEINS", "EKGRP", "h_price"])


def _season(matkl: str, month: int) -> float:
    s = 1.0
    if matkl in PUMP_LINKED:
        s *= 1 + 0.28 * np.cos(2 * np.pi * (month - 4) / 12)        # summer irrigation peak
    elif matkl == "FG-VALVE":
        s *= 1 + 0.08 * np.cos(2 * np.pi * (month - 3) / 12)
    if month in (10, 11):
        s *= 0.88                                                     # Diwali shutdown dip
    if month == 3:
        s *= 1.08                                                     # fiscal year-end push
    return s


def _material_plants(ctx: _Ctx, mara: pd.DataFrame) -> pd.DataFrame:
    rng = ctx.rng
    plants = list(C.PLANTS)
    pw = np.array([0.36, 0.25, 0.21, 0.18])
    rows = []
    for m in mara.itertuples(index=False):
        k = rng.choice([1, 2, 3], p=[0.45, 0.38, 0.17])
        for w in rng.choice(plants, size=k, replace=False, p=pw):
            rows.append((m.MATNR, w))
    mp = pd.DataFrame(rows, columns=["MATNR", "WERKS"]).merge(mara, on="MATNR")
    n = len(mp)
    scale = mp["WERKS"].map(dict(zip(plants, [1.25, 1.0, 0.9, 0.8]))).to_numpy()
    mp["h_month_value"] = rng.lognormal(np.log(140_000), 1.45, n) * scale
    mp.loc[mp["MTART"] == "FERT", "h_month_value"] *= 2.2
    mp["h_base_qty"] = mp["h_month_value"] / mp["h_price"]
    mp["h_xyz"] = rng.choice(["X", "Y", "Z"], n, p=[0.5, 0.32, 0.18])
    mp["h_trend"] = rng.normal(0.03, 0.12, n)
    life = rng.choice(["active", "phaseout", "slowing"], n, p=[0.86, 0.07, 0.07])
    stop = pd.Series(pd.NaT, index=mp.index, dtype="datetime64[ns]")
    po = life == "phaseout"
    stop[po] = [ctx.as_of - pd.Timedelta(days=int(d)) for d in rng.integers(200, 640, po.sum())]
    sl = life == "slowing"
    stop[sl] = [ctx.as_of - pd.Timedelta(days=int(d)) for d in rng.integers(95, 185, sl.sum())]
    mp["h_stop"] = stop
    lg = {"ROH": "0001", "HALB": "0004", "FERT": "0002", "ERSA": "0003", "HIBE": "0003"}
    mp["LGORT"] = mp["MTART"].map(lg)
    return mp


# --------------------------------------------------------------------------- demand & issues
def _demand(ctx: _Ctx, mp: pd.DataFrame) -> np.ndarray:
    """Monthly consumption quantity matrix [material-plant x month]."""
    rng = ctx.rng
    nm = len(ctx.months)
    qty = np.zeros((len(mp), nm))
    last = ctx.months[-1]
    frac_last = ctx.as_of.day / last.days_in_month
    noise_sd = {"X": 0.12, "Y": 0.42, "Z": 0.6}
    for i, r in enumerate(mp.itertuples(index=False)):
        for j, per in enumerate(ctx.months):
            if pd.notna(r.h_stop) and per.start_time > r.h_stop:
                continue
            mult = (1 + r.h_trend * j / 12) * _season(r.MATKL, per.month)
            mult *= rng.lognormal(0, noise_sd[r.h_xyz])
            if r.h_xyz == "Z":
                mult = mult / 0.35 if rng.random() < 0.35 else 0.0
            q = max(r.h_base_qty * mult, 0)
            if per == last:
                q *= frac_last
            qty[i, j] = rng.poisson(q) if r.MEINS == "EA" else round(q, 1)
    return qty


def _issues(ctx: _Ctx, mp: pd.DataFrame, qty: np.ndarray) -> pd.DataFrame:
    rng = ctx.rng
    bwart = {"ROH": "261", "HALB": "261", "FERT": "601", "ERSA": "201", "HIBE": "201"}
    out = []
    for i, r in enumerate(mp.itertuples(index=False)):
        for j, per in enumerate(ctx.months):
            q = qty[i, j]
            if q <= 0:
                continue
            k = int(np.clip(rng.poisson(2.2), 1, 6))
            if r.MEINS == "EA":
                k = min(k, int(q))
                parts = rng.multinomial(int(q), np.ones(k) / k)
            else:
                parts = np.round(rng.dirichlet(np.ones(k)) * q, 1)
            last_day = per.days_in_month if per != ctx.months[-1] else ctx.as_of.day
            for p in parts:
                if p <= 0:
                    continue
                d = per.start_time + pd.Timedelta(days=int(rng.integers(0, last_day)))
                out.append((bwart[r.MTART], r.MATNR, r.WERKS, r.LGORT, float(p), r.MEINS,
                            round(float(p) * r.h_price, 2), "H", d))
    df = pd.DataFrame(out, columns=["BWART", "MATNR", "WERKS", "LGORT", "MENGE", "MEINS",
                                    "DMBTR", "SHKZG", "BUDAT_MKPF"])
    return df


def _production_receipts(ctx: _Ctx, mp: pd.DataFrame, qty: np.ndarray) -> pd.DataFrame:
    rng = ctx.rng
    out = []
    made = mp["MTART"].isin(["HALB", "FERT"]).to_numpy()
    for i in np.where(made)[0]:
        r = mp.iloc[i]
        for j, per in enumerate(ctx.months):
            q = qty[i, j] * rng.uniform(0.88, 1.04)
            if q < 1:
                continue
            d = per.start_time + pd.Timedelta(days=int(rng.integers(0, 25)))
            if d > ctx.as_of:
                continue
            q = float(round(q))
            out.append(("101", r.MATNR, r.WERKS, r.LGORT, q, r.MEINS, round(q * r.h_price, 2), "S", d,
                        f"{1000000 + int(rng.integers(0, 899999)):012d}"))
    return pd.DataFrame(out, columns=["BWART", "MATNR", "WERKS", "LGORT", "MENGE", "MEINS", "DMBTR",
                                      "SHKZG", "BUDAT_MKPF", "AUFNR"])


# --------------------------------------------------------------------------- stock
def _stock(ctx: _Ctx, mp: pd.DataFrame, qty: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = ctx.rng
    n = len(mp)
    full = qty[:, -4:-1]
    rate = full.mean(axis=1)
    hist_rate = np.where(qty.sum(axis=1) > 0, qty.sum(axis=1) / np.maximum((qty > 0).sum(axis=1), 1), 0)
    dead = mp["h_stop"].notna().to_numpy()
    rate = np.where(dead | (rate == 0), np.maximum(hist_rate, mp["h_base_qty"] * 0.5), rate)
    cover = rng.lognormal(np.log(1.75), 0.5, n)
    cover = np.where(dead, cover * rng.uniform(0.5, 1.4, n), cover)
    cover = np.where(mp["MTART"] == "FERT", cover * 0.7, cover)
    labst = rate * cover
    labst[rng.random(n) < 0.04] = 0                                    # stock-outs
    ea = (mp["MEINS"] == "EA").to_numpy()
    labst = np.where(ea, np.round(labst), np.round(labst, 1))
    insme = np.where(rng.random(n) < 0.07, labst * rng.uniform(0.05, 0.3, n), 0)
    speme = np.where(rng.random(n) < 0.035, labst * rng.uniform(0.05, 0.4, n), 0)
    insme = np.where(ea, np.round(insme), np.round(insme, 1))
    speme = np.where(ea, np.round(speme), np.round(speme, 1))
    mard = pd.DataFrame({"MATNR": mp["MATNR"], "WERKS": mp["WERKS"], "LGORT": mp["LGORT"],
                         "LABST": labst, "INSME": insme, "SPEME": speme,
                         "LGPBE": [f"{rng.choice(list('ABCDEFG'))}-{rng.integers(1, 40):02d}-{rng.integers(1, 6)}"
                                   for _ in range(n)]})
    std = mp["MTART"].isin(["HALB", "FERT"]).to_numpy()
    p = mp["h_price"].to_numpy() * rng.uniform(0.97, 1.03, n)
    mbew = pd.DataFrame({"MATNR": mp["MATNR"], "BWKEY": mp["WERKS"],
                         "VPRSV": np.where(std, "S", "V"),
                         "VERPR": np.round(np.where(std, 0, p), 2),
                         "STPRS": np.round(np.where(std, p, 0), 2),
                         "PEINH": 1})
    # MARC: plant data with planned delivery time & MRP type
    marc = pd.DataFrame({"MATNR": mp["MATNR"], "WERKS": mp["WERKS"],
                         "DISMM": np.where(mp["MTART"].isin(["ERSA", "HIBE"]), "VB", "PD"),
                         "BESKZ": np.where(std, "E", "F"),
                         "EKGRP": mp["EKGRP"].fillna(""),
                         "PLIFZ": 0, "EISBE": np.round(rate * 0.25)})
    return mard, mbew, marc


# --------------------------------------------------------------------------- purchasing
def _purchasing(ctx: _Ctx, mp: pd.DataFrame, qty: np.ndarray, lfa1: pd.DataFrame):
    rng = ctx.rng
    as_of = ctx.as_of
    mrp_day = {"P01": 0, "P02": 1, "P03": 2, "P04": 3, "P05": 4}
    vend_by_grp = {g: lfa1[lfa1["EKGRP_SERVED"] == g] for g in C.PURCHASING_GROUPS}
    bought = mp[mp["MTART"].isin(["ROH", "ERSA", "HIBE"])].index
    items = []
    for i in bought:
        r = mp.loc[i]
        pool = vend_by_grp[r.EKGRP]
        k = min(len(pool), int(rng.choice([1, 2, 3], p=[0.45, 0.4, 0.15])))
        vids = rng.choice(pool.index, size=k, replace=False, p=(pool["h_weight"] / pool["h_weight"].sum()))
        share = rng.dirichlet(np.ones(k) * 2)
        mv = r.h_month_value
        interval = 14 if mv > 1e6 else 30 if mv > 2e5 else 45 if mv > 5e4 else int(rng.choice([60, 90]))
        d = ctx.start + pd.Timedelta(days=int(rng.integers(0, interval)))
        while d <= as_of:
            if pd.notna(r.h_stop) and d > r.h_stop + pd.Timedelta(days=20):
                break
            mo = min(max((d.to_period("M") - ctx.months[0]).n, 0), len(ctx.months) - 1)
            monthly = qty[i, max(mo - 1, 0):mo + 1].mean()
            if monthly <= 0:
                monthly = r.h_base_qty * 0.6
            q = monthly / 30 * interval * rng.uniform(0.8, 1.12)
            q = max(1.0, np.ceil(q)) if r.MEINS == "EA" else max(1.0, round(q / 5) * 5 or 5)
            # snap order date back to the purchasing group's MRP run day
            bedat = d - pd.Timedelta(days=(d.weekday() - mrp_day[r.EKGRP]) % 7)
            if bedat < ctx.start:
                bedat = d
            v = lfa1.loc[rng.choice(vids, p=share)]
            years = (bedat - ctx.start).days / 365
            netpr = r.h_price * v.h_price_factor * (1 + 0.06 * years) * rng.normal(1, 0.015)
            items.append((v.LIFNR, r.WERKS, bedat, r.MATNR, r.MAKTX, r.MATKL, r.LGORT, r.EKGRP,
                          float(q), r.MEINS, round(float(netpr), 2)))
            d += pd.Timedelta(days=int(interval * rng.uniform(0.8, 1.2)))
    it = pd.DataFrame(items, columns=["LIFNR", "WERKS", "BEDAT", "MATNR", "TXZ01", "MATKL", "LGORT",
                                      "EKGRP", "MENGE", "MEINS", "NETPR"])
    it = it.sort_values(["BEDAT", "LIFNR", "WERKS"]).reset_index(drop=True)
    hdr = it[["LIFNR", "WERKS", "BEDAT", "EKGRP"]].drop_duplicates(["LIFNR", "WERKS", "BEDAT"]).reset_index(drop=True)
    hdr["EBELN"] = [f"{4500000001 + i}" for i in range(len(hdr))]
    it = it.merge(hdr[["LIFNR", "WERKS", "BEDAT", "EBELN"]], on=["LIFNR", "WERKS", "BEDAT"])
    it["EBELP"] = (it.groupby("EBELN").cumcount() + 1) * 10
    # ~0.6 % keying errors / off-contract prices (what the anomaly model should catch)
    bad = rng.random(len(it)) < 0.006
    it.loc[bad, "NETPR"] = (it.loc[bad, "NETPR"] * rng.choice([1.25, 1.4, 1.65, 0.62, 10.0], bad.sum())).round(2)
    it["NETWR"] = (it["MENGE"] * it["NETPR"]).round(2)
    it["PEINH"] = 1
    lf = lfa1.set_index("LIFNR")
    imp = it["LIFNR"].map(lf["LAND1"]) != "IN"
    ekko = hdr.assign(BUKRS=C.COMPANY_CODE, BSTYP="F",
                      BSART=np.where(hdr["LIFNR"].map(lf["LAND1"]) != "IN", "ZIMP", "NB"),
                      EKORG=C.PURCH_ORG, WAERS=C.CURRENCY,
                      ERNAM=rng.choice(["PURCH_AK", "PURCH_SM", "PURCH_RV", "PURCH_NJ"], len(hdr)))
    ekko = ekko[["EBELN", "BUKRS", "BSTYP", "BSART", "LIFNR", "EKORG", "EKGRP", "BEDAT", "WAERS", "ERNAM"]]

    # ---------------------------------------------------------------- delivery behaviour
    n = len(it)
    lt = (it["LIFNR"].map(lf["h_lead_time"]).to_numpy() + rng.integers(-2, 3, n)
          + np.where(imp, 0, rng.choice([0, 0, 7, 14, 21], n)))       # forward-scheduled deliveries
    eindt = it["BEDAT"] + pd.to_timedelta(lt, unit="D")
    month = it["BEDAT"].dt.month.to_numpy()
    eind_month = eindt.dt.month.to_numpy()
    t_rel = ((it["BEDAT"] - (as_of - pd.Timedelta(days=240))).dt.days.clip(lower=0) / 240).to_numpy()
    p_late = (it["LIFNR"].map(lf["h_late_base"]).to_numpy()
              + it["LIFNR"].map(lf["h_drift"]).to_numpy() * t_rel
              + np.where(~imp & np.isin(eind_month, [7, 8, 9]), 0.13, 0)           # monsoon
              + np.where((it["LIFNR"].map(lf["LAND1"]) == "CN") & np.isin(eind_month, [1, 2]), 0.25, 0)
              + np.where(it["NETWR"] > it["NETWR"].quantile(0.9), 0.08, 0)
              + np.where(lt < 10, 0.05, 0)
              + np.where(month == 3, 0.05, 0))                                    # year-end rush
    late = rng.random(n) < np.clip(p_late, 0.01, 0.95)
    delay = np.where(late, 1 + rng.gamma(1.6, it["LIFNR"].map(lf["h_delay_scale"]).to_numpy()),
                     np.where(rng.random(n) < 0.3, -rng.integers(0, 5, n), 0)).round().astype(int)
    gr1 = eindt + pd.to_timedelta(delay, unit="D")
    partial = rng.random(n) < 0.12
    q1 = np.where(partial, it["MENGE"] * rng.uniform(0.55, 0.9, n), it["MENGE"])
    q1 = np.where(it["MEINS"] == "EA", np.floor(q1).clip(min=1), np.round(q1, 1))
    gr2 = gr1 + pd.to_timedelta(rng.integers(5, 25, n), unit="D")
    loekz = rng.random(n) < 0.008

    gr_rows = []
    for k in range(n):
        if loekz[k]:
            continue
        if gr1.iloc[k] <= as_of:
            gr_rows.append((k, gr1.iloc[k], float(q1[k])))
            rest = it["MENGE"].iat[k] - q1[k]
            if partial[k] and rest > 0 and gr2.iloc[k] <= as_of:
                gr_rows.append((k, gr2.iloc[k], float(round(rest, 1))))
    gr = pd.DataFrame(gr_rows, columns=["h_k", "BUDAT", "MENGE"])
    wemng = gr.groupby("h_k")["MENGE"].sum().reindex(range(n), fill_value=0).to_numpy()

    ekpo = it.assign(LOEKZ=np.where(loekz, "L", ""),
                     ELIKZ=np.where(wemng >= it["MENGE"] - 1e-6, "X", ""),
                     BUKRS=C.COMPANY_CODE)
    ekpo = ekpo[["EBELN", "EBELP", "LOEKZ", "TXZ01", "MATNR", "BUKRS", "WERKS", "LGORT", "MATKL",
                 "MENGE", "MEINS", "NETPR", "PEINH", "NETWR", "ELIKZ"]]
    eket = pd.DataFrame({"EBELN": it["EBELN"], "EBELP": it["EBELP"], "ETENR": 1, "EINDT": eindt,
                         "MENGE": it["MENGE"], "WEMNG": wemng})

    # ---------------------------------------------------------------- GR documents
    g = gr.join(it[["EBELN", "EBELP", "MATNR", "WERKS", "LGORT", "MEINS", "NETPR", "LIFNR"]], on="h_k")
    g["DMBTR"] = (g["MENGE"] * g["NETPR"]).round(2)
    g = g.sort_values("BUDAT").reset_index(drop=True)

    # ---------------------------------------------------------------- invoices (MIRO)
    g["h_lag"] = rng.gamma(2.0, g["LIFNR"].map(lf["h_inv_lag"]).to_numpy() / 2)
    pre = rng.random(len(g)) < 0.05
    g.loc[pre, "h_lag"] = -rng.integers(1, 8, pre.sum())
    g["h_inv_date"] = (g["BUDAT"] + pd.to_timedelta(g["h_lag"].round().astype(int), unit="D"))
    lost = rng.random(len(g)) < 0.005                                         # never invoiced
    inv = g[~lost & (g["h_inv_date"] <= as_of)].copy()
    inv["h_inv_key"] = inv["EBELN"] + "|" + inv["h_inv_date"].dt.strftime("%Y%m%d")
    keys = inv.drop_duplicates("h_inv_key")[["h_inv_key", "LIFNR", "h_inv_date"]].sort_values("h_inv_date")
    keys["BELNR"] = [f"{5105600001 + i}" for i in range(len(keys))]
    inv = inv.merge(keys[["h_inv_key", "BELNR"]], on="h_inv_key")

    m = len(inv)
    pv_prob = inv["LIFNR"].map(lf["h_pv_prob"]).to_numpy()
    has_pv = rng.random(m) < pv_prob
    pv = np.where(has_pv, rng.uniform(0.004, 0.09, m) * np.where(rng.random(m) < 0.75, 1, -1), 0.0)
    qty_excess = rng.random(m) < 0.02
    inv_qty = np.where(qty_excess, inv["MENGE"] * rng.uniform(1.04, 1.15, m), inv["MENGE"])
    inv_qty = np.where(inv["MEINS"] == "EA", np.ceil(inv_qty), np.round(inv_qty, 1))
    inv["RSEG_MENGE"] = inv_qty
    inv["WRBTR"] = (inv_qty * inv["NETPR"] * (1 + pv)).round(2)
    inv["SPGRG"] = np.where(pv > C.INVOICE_PRICE_TOLERANCE, "X", "")
    inv["SPGRM"] = np.where(qty_excess | (inv["h_inv_date"] < inv["BUDAT"]), "X", "")
    inv["SPGRQ"] = np.where(rng.random(m) < 0.015, "X", "")

    # release simulation: blocks are cleared via MRBR after a resolution time
    blocked_any = (inv["SPGRG"] == "X") | (inv["SPGRM"] == "X") | (inv["SPGRQ"] == "X")
    res_days = np.where(rng.random(m) < 0.10, rng.exponential(140, m), rng.exponential(18, m))
    release = inv["h_inv_date"] + pd.to_timedelta(res_days.round().astype(int) + 1, unit="D")
    only_pre = (inv["h_inv_date"] < inv["BUDAT"]) & (inv["SPGRG"] == "") & ~qty_excess & (inv["SPGRQ"] == "")
    release = release.where(~only_pre, inv["BUDAT"] + pd.Timedelta(days=2))
    still = blocked_any & (release > as_of)
    for col in ["SPGRG", "SPGRM", "SPGRQ"]:
        inv[col] = np.where(still, inv[col], "")
    resolved_excess = qty_excess & ~still.to_numpy()          # credit memo netted the excess qty
    inv["RSEG_MENGE"] = np.where(resolved_excess, inv["MENGE"], inv["RSEG_MENGE"])
    inv["WRBTR"] = (inv["RSEG_MENGE"] * inv["NETPR"] * (1 + pv)).round(2)
    inv["BUZEI"] = inv.groupby("BELNR").cumcount() + 1

    rseg = pd.DataFrame({"BELNR": inv["BELNR"], "GJAHR": inv["h_inv_date"].dt.year, "BUZEI": inv["BUZEI"],
                         "EBELN": inv["EBELN"], "EBELP": inv["EBELP"], "MATNR": inv["MATNR"],
                         "WERKS": inv["WERKS"], "MENGE": inv["RSEG_MENGE"], "BSTME": inv["MEINS"],
                         "WRBTR": inv["WRBTR"], "SPGRG": inv["SPGRG"], "SPGRM": inv["SPGRM"],
                         "SPGRQ": inv["SPGRQ"]})
    agg = inv.groupby("BELNR").agg(RMWWR=("WRBTR", "sum"), LIFNR=("LIFNR", "first"),
                                   BLDAT=("h_inv_date", "first"),
                                   h_g=("SPGRG", lambda s: (s == "X").any()),
                                   h_m=("SPGRM", lambda s: (s == "X").any()),
                                   h_q=("SPGRQ", lambda s: (s == "X").any())).reset_index()
    agg["ZLSPR"] = np.where(agg["h_g"] | agg["h_m"], "R", np.where(agg["h_q"], "A", ""))
    agg["BUDAT"] = agg["BLDAT"] + pd.to_timedelta(rng.integers(0, 4, len(agg)), unit="D")
    agg["BUDAT"] = agg["BUDAT"].clip(upper=as_of)
    agg["ZTERM"] = agg["LIFNR"].map(lf["ZTERM"])
    agg["ZBD1T"] = agg["ZTERM"].str[1:].astype(int)
    agg["XBLNR"] = [f"INV/{d.year % 100}-{(d.year + 1) % 100}/{rng.integers(100, 9999)}" for d in agg["BLDAT"]]
    rbkp = agg.assign(GJAHR=agg["BLDAT"].dt.year, BUKRS=C.COMPANY_CODE, WAERS=C.CURRENCY, RBSTAT="5",
                      RMWWR=agg["RMWWR"].round(2))
    rbkp = rbkp[["BELNR", "GJAHR", "BUKRS", "BLDAT", "BUDAT", "LIFNR", "XBLNR", "RMWWR", "WAERS",
                 "ZTERM", "ZBD1T", "ZLSPR", "RBSTAT"]]

    # ---------------------------------------------------------------- EKBE (PO history)
    ekbe_gr = pd.DataFrame({"EBELN": g["EBELN"], "EBELP": g["EBELP"], "VGABE": "1", "BEWTP": "E",
                            "BWART": "101", "BUDAT": g["BUDAT"], "MENGE": g["MENGE"], "DMBTR": g["DMBTR"],
                            "SHKZG": "S", "WAERS": C.CURRENCY})
    ekbe_gr["BELNR"] = [f"{5000000001 + i}" for i in range(len(ekbe_gr))]
    ekbe_gr["GJAHR"] = ekbe_gr["BUDAT"].dt.year
    ekbe_ir = pd.DataFrame({"EBELN": inv["EBELN"], "EBELP": inv["EBELP"], "VGABE": "2", "BEWTP": "Q",
                            "BWART": "", "BUDAT": inv["h_inv_date"], "MENGE": inv["RSEG_MENGE"],
                            "DMBTR": (inv["RSEG_MENGE"] * inv["NETPR"]).round(2), "SHKZG": "S",
                            "WAERS": C.CURRENCY, "BELNR": inv["BELNR"], "GJAHR": inv["h_inv_date"].dt.year})
    ekbe = pd.concat([ekbe_gr, ekbe_ir], ignore_index=True).sort_values(["EBELN", "EBELP", "BUDAT"])
    ekbe = ekbe[["EBELN", "EBELP", "VGABE", "GJAHR", "BELNR", "BEWTP", "BWART", "BUDAT", "MENGE",
                 "DMBTR", "WAERS", "SHKZG"]]

    mseg_gr = pd.DataFrame({"BWART": "101", "MATNR": g["MATNR"], "WERKS": g["WERKS"], "LGORT": g["LGORT"],
                            "MENGE": g["MENGE"], "MEINS": g["MEINS"], "DMBTR": g["DMBTR"], "SHKZG": "S",
                            "BUDAT_MKPF": g["BUDAT"], "EBELN": g["EBELN"], "EBELP": g["EBELP"],
                            "LIFNR": g["LIFNR"]})
    return ekko, ekpo, eket, ekbe, rbkp, rseg, mseg_gr


# --------------------------------------------------------------------------- orchestrator
def generate(as_of: str | date | None = None, seed: int = C.RANDOM_SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    as_of_ts = pd.Timestamp(as_of or date.today()).normalize()
    start = (as_of_ts - pd.DateOffset(months=C.HISTORY_MONTHS)).replace(day=1)
    ctx = _Ctx(rng, as_of_ts, start, pd.period_range(start, as_of_ts, freq="M"))

    tables = _org_tables()
    lfa1 = _vendors(ctx)
    mara_full = _materials(ctx)
    mp = _material_plants(ctx, mara_full)
    qty = _demand(ctx, mp)
    mard, mbew, marc = _stock(ctx, mp, qty)
    ekko, ekpo, eket, ekbe, rbkp, rseg, mseg_gr = _purchasing(ctx, mp, qty, lfa1)
    issues = _issues(ctx, mp, qty)
    prod = _production_receipts(ctx, mp, qty)

    mseg = pd.concat([mseg_gr, prod, issues], ignore_index=True).sort_values("BUDAT_MKPF").reset_index(drop=True)
    mseg.insert(0, "MBLNR", [f"{4900000001 + i}" for i in range(len(mseg))])
    mseg.insert(1, "MJAHR", mseg["BUDAT_MKPF"].dt.year)
    mseg.insert(2, "ZEILE", 1)
    for col in ["EBELN", "EBELP", "LIFNR", "AUFNR"]:
        mseg[col] = mseg[col].astype("object").where(mseg[col].notna(), "")
    mseg["EBELP"] = mseg["EBELP"].map(lambda v: str(int(v)) if v != "" else "")

    tables.update({
        "LFA1": lfa1[["LIFNR", "NAME1", "ORT01", "LAND1", "KTOKK"]],
        "LFB1": lfa1[["LIFNR"]].assign(BUKRS=C.COMPANY_CODE, ZTERM=lfa1["ZTERM"], AKONT="0031100000"),
        "MARA": mara_full[["MATNR", "MTART", "MATKL", "MEINS"]].assign(
            MBRSH="M", ERSDA=(start - pd.Timedelta(days=400)).date()),
        "MAKT": mara_full[["MATNR"]].assign(SPRAS="E", MAKTX=mara_full["MAKTX"]),
        "MARC": marc, "MBEW": mbew, "MARD": mard,
        "MSEG": mseg, "EKKO": ekko, "EKPO": ekpo, "EKET": eket, "EKBE": ekbe,
        "RBKP": rbkp, "RSEG": rseg,
    })
    tables["_META"] = pd.DataFrame({"KEY": ["AS_OF", "SEED", "GENERATED"],
                                    "VALUE": [as_of_ts.date().isoformat(), str(seed),
                                              pd.Timestamp.now().isoformat(timespec="seconds")]})
    return tables


def save(tables: dict[str, pd.DataFrame], out_dir: Path = C.RAW_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, date_format="%Y-%m-%d")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic SAP MM tables as CSV")
    ap.add_argument("--as-of", default=None, help="Reporting date YYYY-MM-DD (default: today)")
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    ap.add_argument("--out", type=Path, default=C.RAW_DIR)
    a = ap.parse_args()
    t = generate(a.as_of, a.seed)
    save(t, a.out)
    for k, v in t.items():
        print(f"{k:6s} {len(v):>8,d} rows")


if __name__ == "__main__":
    main()
