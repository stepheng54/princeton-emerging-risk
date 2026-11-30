"""Canonical project paths (data/raw, data/interim, data/processed, outputs/)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW, INTERIM, PROCESSED = DATA / "raw", DATA / "interim", DATA / "processed"
OUTPUTS = ROOT / "outputs"
