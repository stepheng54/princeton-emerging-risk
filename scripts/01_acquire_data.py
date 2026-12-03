"""Stage 1: acquire raw data and log provenance.

* Boundaries and road layers are fetched from public ArcGIS REST services (no key, no cost).
* NJDOT crash files sit behind bot protection on dot.nj.gov, so they are downloaded by hand in a
  browser (this script prints the exact URLs) and placed in data/raw/crashes/. This script then
  verifies and hashes them.

Usage: uv run python scripts/01_acquire_data.py [--force]
"""

from emerging_risk import paths
from emerging_risk.data import boundaries, provenance, roads
from emerging_risk.pipeline import args_and_config


def main() -> None:
    a, cfg = args_and_config(__doc__)

    if a.force or not paths.RAW_BOUNDARIES.exists():
        print("Fetching boundaries (NJOGIS)...")
        boundaries.fetch(cfg)
    if a.force or not paths.RAW_ROADS.exists():
        print("Fetching road network, functional class, AADT (NJDOT)...")
        roads.fetch(cfg)

    c = cfg["sources"]["crashes"]
    start, end = cfg["windows"]["train"][0], cfg["windows"]["backtest"][1]
    missing = []
    for year in range(start, end + 1):
        if year in c["missing_years"]:
            continue
        f = paths.RAW_CRASH_DIR / f"Mercer{year}Accidents.zip"
        if f.exists():
            provenance.record(
                f"crashes_{year}",
                f,
                source=c["url_pattern"].format(year=year),
                vintage=f"NJDOT crash table {year}",
                terms="NJDOT public crash records; NJ Conditions of Use (nj.gov/nj/legal.html)",
            )
        else:
            missing.append(year)

    print("\nProvenance (copy into docs/data-notes.md):\n")
    print(provenance.markdown_table())
    if missing:
        print(f"\n{len(missing)} crash files still needed. Download each in a browser and save to {paths.RAW_CRASH_DIR}:")
        for y in missing:
            print("  " + c["url_pattern"].format(year=y))
        raise SystemExit(1)
    print("\nAll raw inputs present.")


if __name__ == "__main__":
    main()
