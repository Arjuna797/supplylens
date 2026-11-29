"""Global demand-forecasting model for material consumption (goods issues).

One gradient-boosted model is trained across all material/plant series on scaled
lag features (a 'global' model, the approach that wins most retail / M5-style
benchmarks). Four heads are fitted: median (point forecast, optimal for WAPE),
mean (expected demand for reorder quantities) and P10 / P90 (80 % interval).
Training rows are weighted by series value, matching the value-weighted metric.
Forecasts are produced recursively for the next ``HORIZON`` months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON = 4          # current (partial) month + 3 months ahead
HOLDOUT = 3          # months kept back for back-testing
MIN_HISTORY = 6
Z_95 = 1.645
Y_CAP = 25.0       # scaled demand cap - guards against near-zero scales on phased-out series

USE_LAG12 = False    # dropping the 12-month lag doubles the training window; seasonality comes from month features
CATS = ["MATKL", "MTART", "WERKS"]


# --------------------------------------------------------------------------- data prep
def monthly_matrix(movements: pd.DataFrame, stock: pd.DataFrame, as_of: pd.Timestamp):
    """Return (series_df, months, Q) where Q[i, t] is issued qty of series i in month t
    (complete months only)."""
    last_full = as_of.to_period("M").to_timestamp() - pd.DateOffset(months=1)
    iss = movements[movements["IS_ISSUE"] & (movements["MONTH"] <= last_full)]
    months = pd.date_range(iss["MONTH"].min(), last_full, freq="MS")
    pv = iss.pivot_table(index=["MATNR", "WERKS"], columns="MONTH", values="MENGE", aggfunc="sum",
                         fill_value=0).reindex(columns=months, fill_value=0)
    attrs = stock.groupby(["MATNR", "WERKS"], as_index=False).agg(
        MAKTX=("MAKTX", "first"), MATKL=("MATKL", "first"), MTART=("MTART", "first"),
        MEINS=("MEINS", "first"), PRICE=("PRICE", "first"))
    series = pv.index.to_frame(index=False).merge(attrs, on=["MATNR", "WERKS"], how="left")
    return series, months, pv.to_numpy(dtype=float)


def _features(Y: np.ndarray, t: int, months: pd.DatetimeIndex, series: pd.DataFrame) -> pd.DataFrame:
    """Feature frame for predicting column t from columns < t of scaled matrix Y."""
    def w(k):
        return Y[:, t - k:t]
    m = (months[0] + pd.DateOffset(months=t)).month
    f = pd.DataFrame({
        "lag1": Y[:, t - 1], "lag2": Y[:, t - 2], "lag3": Y[:, t - 3], "lag6": Y[:, t - 6],
        "mean3": w(3).mean(1), "mean6": w(6).mean(1), "std6": w(6).std(1), "nz6": (w(6) > 0).mean(1),
        "trend3_6": w(3).mean(1) - Y[:, t - 6:t - 3].mean(1),
        "m_sin": np.sin(2 * np.pi * m / 12), "m_cos": np.cos(2 * np.pi * m / 12), "month": m,
    })
    if USE_LAG12:
        f["lag12"] = Y[:, t - 12]
        f["mean12"] = w(12).mean(1)
    for c in CATS:
        f[c] = pd.Categorical(series[c].astype(str))
    return f


def _train_set(Y, months, series, t_from, t_to, weight):
    """Stack (features, target) for every month t in [t_from, t_to). ``weight`` is the per-series
    sample weight, so the loss focuses on high-value series - the same weighting as the WAPE metric."""
    X, y, w = [], [], []
    for t in range(t_from, t_to):
        X.append(_features(Y, t, months, series))
        y.append(Y[:, t])
        w.append(weight)
    X = pd.concat(X, ignore_index=True)
    for c in CATS:
        X[c] = pd.Categorical(X[c].astype(str))
    return X, np.concatenate(y), np.concatenate(w)


def _models(seed: int = 42):
    common = dict(max_iter=350, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
                  l2_regularization=1.0, categorical_features="from_dtype", random_state=seed)
    return {"p50": HistGradientBoostingRegressor(loss="absolute_error", **common),
            "mean": HistGradientBoostingRegressor(loss="squared_error", **common),
            "p10": HistGradientBoostingRegressor(loss="quantile", quantile=0.1, **common),
            "p90": HistGradientBoostingRegressor(loss="quantile", quantile=0.9, **common)}


def _recursive(models, Y, months, series, t0, horizon):
    """Forecast columns t0..t0+horizon-1, feeding the mean forecast back as lags."""
    Yx = np.concatenate([Y[:, :t0], np.zeros((Y.shape[0], horizon))], axis=1)
    out = {k: np.zeros((Y.shape[0], horizon)) for k in models}
    ext_months = months.append(pd.date_range(months[-1] + pd.DateOffset(months=1), periods=horizon + 1,
                                             freq="MS"))
    for h in range(horizon):
        X = _features(Yx, t0 + h, ext_months, series)
        for k, mdl in models.items():
            out[k][:, h] = np.clip(mdl.predict(X), 0, None)
        Yx[:, t0 + h] = out["mean"][:, h]
    lo = np.minimum(out["p10"], out["p50"])
    hi = np.maximum(out["p90"], out["p50"])
    out["p10"], out["p90"] = lo, hi
    return out


def _weights(scale, price):
    v = np.sqrt(np.maximum(scale * price, 1.0))       # sqrt dampens the very largest series
    return v / v.mean()


def _wape(actual, pred, price):
    return float(np.abs(actual - pred).dot(price) / max(actual.dot(price), 1e-9))


# --------------------------------------------------------------------------- public API
def train_and_forecast(movements: pd.DataFrame, stock: pd.DataFrame, as_of: pd.Timestamp, seed: int = 42):
    series, months, Q = monthly_matrix(movements, stock, as_of)
    T = Q.shape[1]
    price = series["PRICE"].fillna(0).to_numpy()

    # ---------------- back-test: train on months < T-HOLDOUT, forecast the holdout recursively
    t_cut = T - HOLDOUT
    scale_bt = Q[:, :t_cut].mean(1) + 1e-6
    Ybt = np.clip(Q / scale_bt[:, None], 0, Y_CAP)
    Xtr, ytr, wtr = _train_set(Ybt, months, series, MIN_HISTORY, t_cut, _weights(scale_bt, price))
    bt_models = {k: m.fit(Xtr, ytr, sample_weight=wtr) for k, m in _models(seed).items()}
    fc = _recursive(bt_models, Ybt, months, series, t_cut, HOLDOUT)
    actual = Q[:, t_cut:]
    pred = fc["p50"] * scale_bt[:, None]          # median is the WAPE-optimal point forecast
    lo, hi = fc["p10"] * scale_bt[:, None], fc["p90"] * scale_bt[:, None]
    baselines = {
        "Naive (last month)": np.repeat(Q[:, t_cut - 1:t_cut], HOLDOUT, axis=1),
        "Moving avg (3m)": np.repeat(Q[:, t_cut - 3:t_cut].mean(1, keepdims=True), HOLDOUT, axis=1),
        "Seasonal naive (12m)": Q[:, t_cut - 12:t_cut - 12 + HOLDOUT],
    }
    a, p = actual.ravel(), np.repeat(price, HOLDOUT)
    metrics = {"model_wape": _wape(a, pred.ravel(), p),
               "baselines": {k: _wape(a, v.ravel(), p) for k, v in baselines.items()},
               "interval_coverage": float(((a >= lo.ravel() - 1e-9) & (a <= hi.ravel() + 1e-9)).mean()),
               "train_rows": int(len(ytr)), "series": int(len(series)),
               "holdout_months": [d.strftime("%Y-%m") for d in months[t_cut:]]}
    backtest = []
    for h in range(HOLDOUT):
        backtest.append(series[["MATNR", "WERKS"]].assign(
            MONTH=months[t_cut + h], ACTUAL=actual[:, h], FORECAST=pred[:, h], P10=lo[:, h], P90=hi[:, h]))
    backtest = pd.concat(backtest, ignore_index=True)

    # ---------------- final: train on all history, forecast HORIZON months ahead
    scale = Q.mean(1) + 1e-6                     # same scaling rule as the back-test (full history)
    Y = np.clip(Q / scale[:, None], 0, Y_CAP)
    Xall, yall, wall = _train_set(Y, months, series, MIN_HISTORY, T, _weights(scale, price))
    final_models = {k: m.fit(Xall, yall, sample_weight=wall) for k, m in _models(seed).items()}
    fc = _recursive(final_models, Y, months, series, T, HORIZON)
    fut = pd.date_range(months[-1] + pd.DateOffset(months=1), periods=HORIZON, freq="MS")
    forecast = []
    for h in range(HORIZON):
        forecast.append(series[["MATNR", "WERKS"]].assign(
            MONTH=fut[h], FORECAST=fc["p50"][:, h] * scale, MEAN=fc["mean"][:, h] * scale,
            P10=fc["p10"][:, h] * scale,
            P90=fc["p90"][:, h] * scale))
    forecast = pd.concat(forecast, ignore_index=True)
    history = (pd.DataFrame(Q, columns=months).assign(MATNR=series["MATNR"], WERKS=series["WERKS"])
               .melt(id_vars=["MATNR", "WERKS"], var_name="MONTH", value_name="ACTUAL"))
    return {"models": final_models, "metrics": metrics, "forecast": forecast, "backtest": backtest,
            "history": history, "series": series}


def reorder_recommendations(forecast: pd.DataFrame, stock: pd.DataFrame, po: pd.DataFrame,
                            as_of: pd.Timestamp) -> pd.DataFrame:
    """Forecast-driven reorder point check for purchased materials."""
    key = ["MATNR", "WERKS"]
    fut = forecast[forecast["MONTH"] > as_of.to_period("M").to_timestamp()]
    # expected (mean) demand drives quantities; the P10-P90 spread drives safety stock
    f = fut.groupby(key).agg(FC_MONTH=("MEAN", "mean"), P10=("P10", "mean"), P90=("P90", "mean"))
    f["SIGMA_M"] = ((f["P90"] - f["P10"]) / 2.563).clip(lower=0)
    s = stock.groupby(key, as_index=False).agg(
        MAKTX=("MAKTX", "first"), MTART=("MTART", "first"), MATKL=("MATKL", "first"),
        PLANT=("PLANT", "first"), MEINS=("MEINS", "first"), PRICE=("PRICE", "first"), LABST=("LABST", "sum"))
    s = s[s["MTART"].isin(["ROH", "ERSA", "HIBE"])]
    recent = po[po["BEDAT"] > as_of - pd.Timedelta(days=365)]
    lt = recent.groupby(key)["PLANNED_LT"].median().rename("LEAD_TIME")
    open_q = po.groupby(key)["OPEN_QTY"].sum().rename("OPEN_PO_QTY")
    r = s.merge(f.reset_index(), on=key, how="inner").merge(lt.reset_index(), on=key, how="left") \
         .merge(open_q.reset_index(), on=key, how="left")
    r["LEAD_TIME"] = r["LEAD_TIME"].fillna(30)
    r["OPEN_PO_QTY"] = r["OPEN_PO_QTY"].fillna(0)
    d = r["FC_MONTH"] / 30
    r["SAFETY_STOCK"] = Z_95 * r["SIGMA_M"] * np.sqrt(r["LEAD_TIME"] / 30)
    r["REORDER_POINT"] = d * r["LEAD_TIME"] + r["SAFETY_STOCK"]
    r["AVAILABLE"] = r["LABST"] + r["OPEN_PO_QTY"]
    r["DAYS_OF_SUPPLY"] = np.where(d > 0, r["LABST"] / d.replace(0, np.nan), np.inf)
    r["SUGGESTED_QTY"] = np.ceil((r["REORDER_POINT"] + r["FC_MONTH"] - r["AVAILABLE"]).clip(lower=0))
    r["SUGGESTED_VALUE"] = r["SUGGESTED_QTY"] * r["PRICE"]
    r["ACTION"] = np.select(
        [(r["LABST"] < d * r["LEAD_TIME"] * 0.5) & (r["AVAILABLE"] < r["REORDER_POINT"]),
         r["AVAILABLE"] < r["REORDER_POINT"]],
        ["Critical - expedite", "Reorder now"], default="OK")
    r = r[r["FC_MONTH"] > 0]
    return r.sort_values(["ACTION", "SUGGESTED_VALUE"], ascending=[True, False]).reset_index(drop=True)
