"""Canonical project paths. Every stage reads and writes through these, never hard-coded strings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
DOCS = ROOT / "docs"
CONFIGS = ROOT / "configs"

# Raw inputs
RAW_BOUNDARIES = RAW / "boundaries.gpkg"
RAW_ROADS = RAW / "roads.gpkg"
RAW_CRASH_DIR = RAW / "crashes"
PROVENANCE = DOCS / "provenance.json"  # committed: URLs, dates, hashes only (no records)

# Interim
CRASHES = INTERIM / "crashes.parquet"
SEGMENTS = INTERIM / "segments.gpkg"
ADJACENCY = INTERIM / "adjacency.parquet"
MATCHES = INTERIM / "crash_matches.parquet"
UNMATCHED = INTERIM / "unmatched_crashes.parquet"
TEXT_MATCHES = INTERIM / "crash_matches_text.parquet"   # option A: placed from street text (variant only)
GEOCODE_VALIDATION = INTERIM / "geocode_validation.parquet"
QA_SAMPLE = INTERIM / "match_qa_sample.gpkg"

# Processed
FEATURES = PROCESSED / "features.parquet"
LABELS = PROCESSED / "labels.parquet"
SPLITS = PROCESSED / "splits.parquet"
PREDICTIONS = PROCESSED / "predictions.parquet"

# Outputs
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
MAPS = OUTPUTS / "maps"
QGIS = OUTPUTS / "qgis"
MODELS = OUTPUTS / "models"
RUNS = OUTPUTS / "runs"
SHARED_TABLES = OUTPUTS / "tables"  # stages 1-3 (graph, matching) are common to every variant


VARIANT = "B"


def set_variant(name: str) -> None:
    """Point processed data and outputs at a variant's own folders, so variants never overwrite each
    other. "B" (the primary analysis) keeps the top-level folders. Raw/interim data are shared."""
    global VARIANT, PROCESSED, FEATURES, LABELS, SPLITS, PREDICTIONS, TABLES, FIGURES, MAPS, QGIS, MODELS
    VARIANT = name
    sub = "" if name == "B" else name
    PROCESSED = DATA / "processed" / sub if sub else DATA / "processed"
    FEATURES = PROCESSED / "features.parquet"
    LABELS = PROCESSED / "labels.parquet"
    SPLITS = PROCESSED / "splits.parquet"
    PREDICTIONS = PROCESSED / "predictions.parquet"
    TABLES, FIGURES, MAPS, QGIS, MODELS = (OUTPUTS / d / sub if sub else OUTPUTS / d for d in ("tables", "figures", "maps", "qgis", "models"))


def ensure_dirs() -> None:
    for p in (RAW, RAW_CRASH_DIR, INTERIM, PROCESSED, TABLES, FIGURES, MAPS, QGIS, MODELS, RUNS):
        p.mkdir(parents=True, exist_ok=True)
