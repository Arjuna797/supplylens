"""Referential integrity of the generated SAP tables."""


def test_tables_have_rows(model):
    for name in ["MARA", "MARD", "MBEW", "MSEG", "EKKO", "EKPO", "EKET", "EKBE", "RBKP", "RSEG", "LFA1"]:
        assert len(model.tables[name]) > 0, name


def test_foreign_keys(model):
    t = model.tables
    assert set(t["MARD"]["MATNR"]) <= set(t["MARA"]["MATNR"])
    assert set(t["EKPO"]["EBELN"]) <= set(t["EKKO"]["EBELN"])
    assert set(t["EKKO"]["LIFNR"]) <= set(t["LFA1"]["LIFNR"])
    assert set(t["RSEG"]["BELNR"]) <= set(t["RBKP"]["BELNR"])
    assert set(t["EKBE"]["EBELN"]) <= set(t["EKPO"]["EBELN"])


def test_no_future_postings(model):
    assert model.tables["MSEG"]["BUDAT_MKPF"].max() <= model.as_of
    assert model.tables["EKBE"]["BUDAT"].max() <= model.as_of


def test_gr_never_exceeds_po_qty(model):
    po = model.po
    assert (po["GR_QTY"] <= po["MENGE"] + 1e-6).all()
