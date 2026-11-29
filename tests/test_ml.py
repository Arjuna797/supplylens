"""Models train, beat baselines and produce sane outputs."""
from src.ml import delivery_risk, forecast, price_anomaly


def test_forecast_beats_all_baselines(model):
    out = forecast.train_and_forecast(model.movements, model.stock, model.as_of)
    m = out["metrics"]
    assert m["model_wape"] < min(m["baselines"].values())
    assert (out["forecast"]["FORECAST"] >= 0).all()
    assert (out["forecast"]["P10"] <= out["forecast"]["P90"]).all()
    # forecasts stay in the range of history (no recursive blow-up)
    hist_max = out["history"].groupby(["MATNR", "WERKS"])["ACTUAL"].max().rename("HMAX").reset_index()
    f = out["forecast"].merge(hist_max, on=["MATNR", "WERKS"])
    assert (f["MEAN"] <= 5 * f["HMAX"] + 1).all()
    assert (f["P90"] <= 10 * f["HMAX"] + 1).all()


def test_delivery_risk_has_signal(model):
    out = delivery_risk.train(model.po, model.as_of)
    assert out["metrics"]["roc_auc"] > 0.6
    assert out["scored"]["RISK"].between(0, 1).all()


def test_price_anomaly_flags_extremes(model):
    out = price_anomaly.train(model.po)
    flagged = out["scored"][out["scored"]["IS_ANOMALY"]]
    assert len(flagged) > 0
    assert flagged["PRICE_VS_MEDIAN"].abs().median() > 0.2
