"""KPI calculations behave and stay within sensible ranges."""
import pandas as pd

from src.analytics import inventory as I
from src.analytics import invoices as V
from src.analytics import procurement as P


def test_stock_value_matches_components(model):
    k = I.stock_kpis(model.stock, 180)
    assert abs(k["total_value"] - (k["unrestricted"] + k["quality"] + k["blocked"])) < 1
    assert 0 <= k["slow_pct"] <= 1


def test_slow_moving_monotonic_in_threshold(model):
    a = I.stock_kpis(model.stock, 90)["slow_value"]
    b = I.stock_kpis(model.stock, 365)["slow_value"]
    assert a >= b


def test_abc_shares(model):
    abc = I.abc_xyz(model.stock, model.movements, model.as_of)
    share = abc.groupby("ABC")["CONS_VAL"].sum() / abc["CONS_VAL"].sum()
    assert 0.7 <= share["A"] <= 0.85
    assert set(abc["XYZ"].dropna()) <= {"X", "Y", "Z"}


def test_otd_range_and_tolerance(model):
    start = model.as_of - pd.Timedelta(days=365)
    o0 = P.otd(model.po, start, model.as_of, model.as_of, 0)
    o5 = P.otd(model.po, start, model.as_of, model.as_of, 5)
    assert 0.4 < o0["otd"] < 0.98
    assert o5["otd"] >= o0["otd"]


def test_open_po_and_grir(model):
    assert P.open_po_kpis(model.po)["open_value"] > 0
    g = V.grir_kpis(model.grir)
    assert abs(g["net"] - (g["gr_not_ir"] + g["ir_not_gr"])) < 1


def test_blocked_aging_table_totals(model):
    tbl = V.blocked_aging_table(model.invoices)
    assert abs(tbl["Total"].sum() - V.blocked_kpis(model.invoices)["value"]) < 1
