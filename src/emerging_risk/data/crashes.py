"""Parse NJDOT NJTR-1 crash-table files (Mercer{year}Accidents.zip) into one crash-level table.

Format: fixed-width text, fields separated by commas at fixed positions. Two layouts, taken
from NJDOT's "Master File Layout" PDFs (dot.nj.gov/transportation/refdata/accident/masterfile.shtm):
  * 2001-2016: CrashTable.pdf          (record length 458)
  * 2017-present: 2017CrashTable.pdf   (record length 469; adds alignment, grade, first harmful
    event, 6-decimal lat/lon). Checked against the PDF dated 8/27/2025.
The layout is chosen per line from its length, then cross-checked against the year field.

Privacy (CLAUDE.md §5.1): only the crash table is read (never Driver/Vehicle/Occupant/Pedestrian),
and only the WHITELIST fields below are extracted. Department case number is used solely to build a
one-way crash_id hash and is not stored. Police station, badge number, and the free-text
"Other Property Damage" field are never extracted.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# name -> (from, to), 1-based inclusive, per layout
_COMMON = {
    "year": (1, 4),
    "county_code": (5, 6),
    "muni_code": (7, 8),
    "_case": (9, 31),  # hashed then dropped
    "muni_name": (46, 69),
    "date": (71, 80),
    "time": (85, 88),
    "total_killed": (135, 136),
    "total_injured": (138, 139),
    "ped_killed": (141, 142),
    "ped_injured": (144, 145),
    "severity": (147, 147),
    "intersection": (149, 149),
    "crash_type": (155, 156),
    "n_vehicles": (158, 159),
    "location": (161, 210),
    "sri": (221, 236),
    "mp": (238, 244),
    "road_system": (246, 247),
}
LAYOUT_2001 = {
    **_COMMON,
    "dist_cross": (270, 273),
    "dist_unit": (275, 276),
    "dir_cross": (278, 278),
    "cross_street": (280, 314),
    "is_ramp": (316, 316),
    "lat": (353, 360),
    "lon": (362, 369),
}
LAYOUT_2017 = {
    **_COMMON,
    "dist_cross": (276, 279),
    "dist_unit": (281, 282),
    "dir_cross": (284, 284),
    "cross_street": (286, 320),
    "is_ramp": (322, 322),
    "lat": (362, 370),
    "lon": (372, 380),
}
RECORD_LEN = {2001: 458, 2017: 469}

WHITELIST = [c for c in LAYOUT_2017 if not c.startswith("_") and c not in ("dist_cross", "dist_unit")] + ["crash_id", "dist_cross_ft"]

# NJTR-1 crash type codes for pedestrian (13) and pedalcyclist (14). [VERIFY] against NJTR-1 code
# manual; also cross-checked below with pedestrians killed/injured counts.
PED_CRASH_TYPES = {"13"}
BIKE_CRASH_TYPES = {"14"}

# New Jersey bounding box, for rejecting garbage coordinates
NJ_LAT = (38.8, 41.4)
NJ_LON = (-75.7, -73.8)


def _layout_for(line: str, year: int) -> dict[str, tuple[int, int]]:
    n = len(line.rstrip("\r\n"))
    if n >= RECORD_LEN[2017] - 2:
        layout = LAYOUT_2017
    elif n >= RECORD_LEN[2001] - 2:
        layout = LAYOUT_2001
    else:
        raise ValueError(f"unrecognized record length {n} (year {year})")
    expected = LAYOUT_2017 if year >= 2017 else LAYOUT_2001
    if layout is not expected:
        raise ValueError(f"year {year} record has length {n}, which does not match its layout")
    return layout


def parse_lines(lines: list[str], year: int) -> pd.DataFrame:
    """Parse raw fixed-width lines for one year. Returns whitelisted columns only."""
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return pd.DataFrame(columns=WHITELIST)
    layout = _layout_for(lines[0], year)
    width = max(t for _, t in layout.values())
    cols: dict[str, list[str]] = {k: [] for k in layout}
    for ln in lines:
        ln = ln.rstrip("\r\n").ljust(width)
        for k, (a, b) in layout.items():
            cols[k].append(ln[a - 1 : b].strip())
    df = pd.DataFrame(cols)
    return _clean(df)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace("", np.nan), errors="coerce")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    key = df["year"] + "|" + df["county_code"] + "|" + df["muni_code"] + "|" + df["_case"]
    df["crash_id"] = key.map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:16])
    df = df.drop(columns=["_case"])

    df["year"] = df["year"].astype(int)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    for c in ["total_killed", "total_injured", "ped_killed", "ped_injured", "n_vehicles", "mp", "lat", "lon", "dist_cross"]:
        df[c] = _num(df[c])
    df["mp"] = df["mp"].where(df["mp"] < 999)  # 999.999 = unknown milepost
    # Raw longitudes are stored without the minus sign.
    df["lon"] = -df["lon"].abs()
    bad = ~(df["lat"].between(*NJ_LAT) & df["lon"].between(*NJ_LON))
    df.loc[bad, ["lat", "lon"]] = np.nan
    df["sri"] = df["sri"].str.upper().replace("", pd.NA)
    df["severity"] = df["severity"].str.upper()
    # Distance from the cross street, in feet ("AT" = at the intersection; "FE"/"FT" feet; "MI" miles).
    unit = df["dist_unit"].str.upper()
    df["dist_cross_ft"] = np.where(unit.eq("AT"), 0.0, np.where(unit.eq("MI"), df["dist_cross"] * 5280, df["dist_cross"]))
    df.loc[~unit.isin(["AT", "FE", "FT", "MI"]), "dist_cross_ft"] = np.nan
    df["dir_cross"] = df["dir_cross"].str.upper().where(df["dir_cross"].str.upper().isin(list("NSEW")))
    df["crash_type"] = df["crash_type"].str.zfill(2).replace("00", pd.NA)
    df["is_ped"] = df["crash_type"].isin(PED_CRASH_TYPES) | (df[["ped_killed", "ped_injured"]].fillna(0).sum(axis=1) > 0)
    df["is_bike"] = df["crash_type"].isin(BIKE_CRASH_TYPES)
    return df[WHITELIST + ["is_ped", "is_bike"]]


def split_records(raw: bytes) -> list[str]:
    """Split raw file bytes into records.

    Found in the real files: 2001-2018 terminate records with CRLF, and 2014-2018 contain bare LF
    bytes *inside* free-text fields (splitting on any newline breaks those records apart). So when
    the file uses CRLF, split only on CRLF and turn embedded bare LF/CR into spaces (same width).
    2020+ files use bare LF. Most bytes are latin-1, but a few 2023 records hold UTF-8 sequences
    (e.g. U+FFFD), which would shift fixed-width positions if decoded as latin-1; decode each
    record as UTF-8 when valid, else latin-1.
    """
    recs = raw.split(b"\r\n") if b"\r\n" in raw else raw.split(b"\n")
    out = []
    for r in recs:
        r = r.replace(b"\n", b" ").replace(b"\r", b" ")
        if not r.strip():
            continue
        try:
            s = r.decode("utf-8")
        except UnicodeDecodeError:
            s = r.decode("latin-1")
        out.append(s)
    return out


def read_zip(path: Path, year: int) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".txt")]
        if len(names) != 1:
            raise ValueError(f"{path}: expected one .txt inside, found {names}")
        raw = z.read(names[0])
    lines = split_records(raw)
    expected = RECORD_LEN[2017] if year >= 2017 else RECORD_LEN[2001]
    bad = [len(s) for s in lines if len(s) != expected]
    if bad:
        raise ValueError(f"{path}: {len(bad)} records not {expected} chars long (e.g. {bad[:5]})")
    df = parse_lines(lines, year)
    if (df["year"] != year).any():
        raise ValueError(f"{path}: year field disagrees with file year {year}")
    dupes = df["crash_id"].duplicated().sum()
    if dupes:
        # Pre-2013 Princeton Borough/Township share case-number keys (noted by hudcostreets/nj-crashes);
        # keep rows, make ids unique, and report.
        df["crash_id"] = df["crash_id"] + "_" + df.groupby("crash_id").cumcount().astype(str)
    df.attrs["duplicate_keys"] = int(dupes)
    return df


YEAR_RE = re.compile(r"(\d{4})Accidents\.zip$", re.IGNORECASE)


def load_all(raw_dir: Path, years: list[int]) -> tuple[pd.DataFrame, dict]:
    frames, report = [], {"years": {}, "missing_files": []}
    for y in years:
        f = raw_dir / f"Mercer{y}Accidents.zip"
        if not f.exists():
            report["missing_files"].append(y)
            continue
        df = read_zip(f, y)
        frames.append(df)
        report["years"][y] = {
            "rows": len(df),
            "duplicate_keys": df.attrs.get("duplicate_keys", 0),
            "has_latlon": float(df["lat"].notna().mean()),
            "has_sri_mp": float((df["sri"].notna() & df["mp"].notna()).mean()),
        }
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=WHITELIST)
    return out, report
