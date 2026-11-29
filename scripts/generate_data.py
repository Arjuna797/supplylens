"""Generate the synthetic SAP MM tables into data/raw/.

    python scripts/generate_data.py                 # as of today
    python scripts/generate_data.py --as-of 2026-03-31 --seed 7
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.generator import main  # noqa: E402

if __name__ == "__main__":
    main()
