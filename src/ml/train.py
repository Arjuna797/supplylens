"""Train every model and persist artefacts the dashboard reads.

    python -m src.ml.train            # uses data/raw, writes models/ and data/processed/
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib

from src import config as C
from src.data.loader import MMModel, load_model
from src.ml import delivery_risk, forecast, price_anomaly

ARTEFACTS = ["forecast.csv", "forecast_history.csv", "forecast_backtest.csv", "reorder.csv",
             "po_risk.csv", "po_risk_importance.csv", "po_risk_calibration.csv", "price_anomalies.csv"]


def artefacts_ready(proc_dir: Path = C.PROCESSED_DIR, models_dir: Path = C.MODELS_DIR) -> bool:
    return (models_dir / "metrics.json").exists() and all((proc_dir / a).exists() for a in ARTEFACTS)


def train_all(m: MMModel | None = None, proc_dir: Path = C.PROCESSED_DIR,
              models_dir: Path = C.MODELS_DIR, verbose: bool = True) -> dict:
    m = m or load_model()
    proc_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)
    metrics = {"as_of": str(m.as_of.date())}

    t0 = time.time()
    fc = forecast.train_and_forecast(m.movements, m.stock, m.as_of, seed=C.RANDOM_SEED)
    reorder = forecast.reorder_recommendations(fc["forecast"], m.stock, m.po, m.as_of)
    fc["forecast"].to_csv(proc_dir / "forecast.csv", index=False)
    fc["history"].to_csv(proc_dir / "forecast_history.csv", index=False)
    fc["backtest"].to_csv(proc_dir / "forecast_backtest.csv", index=False)
    reorder.to_csv(proc_dir / "reorder.csv", index=False)
    joblib.dump(fc["models"], models_dir / "demand_forecast.joblib")
    metrics["forecast"] = fc["metrics"] | {"seconds": round(time.time() - t0, 1)}
    log(f"demand forecast   WAPE {fc['metrics']['model_wape']:.1%}  "
        f"(best baseline {min(fc['metrics']['baselines'].values()):.1%})  {time.time() - t0:.1f}s")

    t0 = time.time()
    dr = delivery_risk.train(m.po, m.as_of, seed=C.RANDOM_SEED)
    dr["scored"].to_csv(proc_dir / "po_risk.csv", index=False)
    dr["importance"].to_csv(proc_dir / "po_risk_importance.csv", index=False)
    dr["calibration"].to_csv(proc_dir / "po_risk_calibration.csv", index=False)
    joblib.dump(dr["model"], models_dir / "delivery_risk.joblib")
    metrics["delivery_risk"] = dr["metrics"] | {"seconds": round(time.time() - t0, 1)}
    log(f"delivery risk     AUC {dr['metrics']['roc_auc']:.3f}  "
        f"(vendor-rate baseline {dr['metrics']['baseline_auc_vendor_rate']:.3f})  {time.time() - t0:.1f}s")

    t0 = time.time()
    pa = price_anomaly.train(m.po, seed=C.RANDOM_SEED)
    pa["scored"].to_csv(proc_dir / "price_anomalies.csv", index=False)
    joblib.dump(pa["model"], models_dir / "price_anomaly.joblib")
    metrics["price_anomaly"] = pa["metrics"] | {"seconds": round(time.time() - t0, 1)}
    log(f"price anomalies   {pa['metrics']['flagged']} lines flagged  {time.time() - t0:.1f}s")

    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_all()
