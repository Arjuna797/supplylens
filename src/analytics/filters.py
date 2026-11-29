"""Global (story-level) filters, applied consistently to every fact table."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.loader import MMModel


@dataclass(frozen=True)
class Filters:
    plants: tuple[str, ...]
    mtarts: tuple[str, ...]
    matkls: tuple[str, ...]
    date_from: pd.Timestamp
    date_to: pd.Timestamp
    slow_days: int = 180
    otd_tolerance: int = 0


@dataclass
class View:
    """Filtered slices of the model handed to pages / analytics."""
    as_of: pd.Timestamp
    f: Filters
    stock: pd.DataFrame
    movements: pd.DataFrame
    po: pd.DataFrame           # all PO items for the filtered plants / groups (no date filter)
    po_period: pd.DataFrame    # PO items with BEDAT inside the date range
    invoices: pd.DataFrame
    invoice_items: pd.DataFrame
    grir: pd.DataFrame


def apply(m: MMModel, f: Filters) -> View:
    s = m.stock[m.stock["WERKS"].isin(f.plants) & m.stock["MTART"].isin(f.mtarts)
                & m.stock["MATKL"].isin(f.matkls)]
    mv = m.movements[m.movements["WERKS"].isin(f.plants) & m.movements["MTART"].isin(f.mtarts)
                     & m.movements["MATKL"].isin(f.matkls)]
    po = m.po[m.po["WERKS"].isin(f.plants) & m.po["MTART"].isin(f.mtarts) & m.po["MATKL"].isin(f.matkls)]
    po_period = po[(po["BEDAT"] >= f.date_from) & (po["BEDAT"] <= f.date_to)]
    ii = m.invoice_items[m.invoice_items["WERKS"].isin(f.plants) & m.invoice_items["MATKL"].isin(f.matkls)]
    inv = m.invoices[m.invoices["BELNR"].isin(ii["BELNR"])]
    gr = m.grir[m.grir["WERKS"].isin(f.plants) & m.grir["MATKL"].isin(f.matkls)
                & m.grir["MATNR"].isin(po["MATNR"])]
    return View(m.as_of, f, s, mv, po, po_period, inv, ii, gr)
