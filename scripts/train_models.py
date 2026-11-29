"""Train the demand-forecast, delivery-risk and price-anomaly models.

    python scripts/train_models.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.train import train_all  # noqa: E402

if __name__ == "__main__":
    train_all()
