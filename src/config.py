"""Central configuration: paths, SAP org structure, business rules and colours."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # SAP-table CSVs (MARA, MARD, EKKO ...)
PROCESSED_DIR = DATA_DIR / "processed"  # model outputs (forecasts, risk scores)
MODELS_DIR = ROOT / "models"          # trained .joblib models + metrics.json

# --------------------------------------------------------------------------- org structure
COMPANY_CODE = "1000"
COMPANY_NAME = "Bharat Precision Engineering Ltd"   # fictional
CURRENCY = "INR"
PURCH_ORG = "1000"
RANDOM_SEED = 42
HISTORY_MONTHS = 24

PLANTS = {
    "1000": "Mumbai",
    "1100": "Pune",
    "1200": "Chennai",
    "1300": "Bengaluru",
}

STORAGE_LOCATIONS = {
    "0001": "Raw Material Store",
    "0002": "Finished Goods WH",
    "0003": "MRO / Spares Store",
    "0004": "Semi-Finished Store",
}

MATERIAL_TYPES = {
    "ROH": "Raw Material",
    "HALB": "Semi-Finished",
    "FERT": "Finished Product",
    "ERSA": "Spare Parts",
    "HIBE": "Operating Supplies",
}

PURCHASING_GROUPS = {
    "P01": "Metals & Castings",
    "P02": "Polymers & Chemicals",
    "P03": "Electricals",
    "P04": "MRO & Spares",
    "P05": "Packaging & Consumables",
}

# --------------------------------------------------------------------------- business rules
ABC_THRESHOLDS = (0.80, 0.95)          # cumulative consumption value share for A / B
XYZ_THRESHOLDS = (0.5, 1.0)            # coefficient of variation for X / Y
SLOW_MOVING_DAYS_DEFAULT = 180         # no goods issue in N days => slow-moving
INVOICE_PRICE_TOLERANCE = 0.02         # MIRO price tolerance (2 %)
ISSUE_MOVEMENT_TYPES = ("261", "201", "601")   # GI to order / cost centre / delivery
GR_MOVEMENT_TYPES = ("101",)
AGING_BUCKETS = [(0, 30, "0-30 days"), (31, 60, "31-60 days"),
                 (61, 90, "61-90 days"), (91, 10_000, ">90 days")]

# --------------------------------------------------------------------------- colours
# Dark-mode steps of a CVD-validated categorical palette (fixed order, never cycled).
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05",
          "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
PLANT_COLORS = {code: SERIES[i] for i, code in enumerate(PLANTS)}  # colour follows entity
STATUS = {"good": "#0aac23", "warning": "#fbb315",
          "serious": "#f18a59", "critical": "#dc3c3d"}
AGING_COLORS = dict(zip([b[2] for b in AGING_BUCKETS],
                        [STATUS["good"], STATUS["warning"], STATUS["serious"], STATUS["critical"]]))
ABC_COLORS = {"A": "#84b9f3", "B": "#338ced", "C": "#1b64be"}   # ordinal blue ramp
SEQ_BLUE = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]

SURFACE = "#191919"
PAGE = "#0b0b0b"
TEXT = "#efefef"
TEXT_2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
GOOD_TEXT = "#53c556"
BAD_TEXT = "#eb6263"
