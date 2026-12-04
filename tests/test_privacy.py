"""Crash parsing keeps only whitelisted, non-personal fields (CLAUDE.md §5.1)."""

import pytest

from emerging_risk.data import crashes


def _line(layout, values, length):
    buf = [" "] * length
    for k, v in values.items():
        a, b = layout[k]
        s = str(v)
        s = s.rjust(b - a + 1) if k in ("mp", "lat", "lon", "total_killed") else s.ljust(b - a + 1)
        buf[a - 1 : b] = list(s[: b - a + 1])
    line = "".join(buf)
    if length == crashes.RECORD_LEN[2017]:
        # sentinel text in fields that must never be extracted (other property damage, badge number)
        line = line[:383] + "JOHN DOE 12 MAIN ST".ljust(80) + " " + "99999"
    return line


VALUES = {"year": 2018, "county_code": "11", "muni_code": "14", "_case": "CASE-123", "muni_name": "PRINCETON",
          "date": "03/04/2018", "time": "1530", "total_killed": "0", "severity": "I", "intersection": "I",
          "crash_type": "13", "location": "NASSAU ST", "sri": "00000027__", "mp": "999.999",
          "lat": "40.350000", "lon": "74.660000", "cross_street": "WASHINGTON RD", "is_ramp": " "}


def test_whitelist_only_and_values():
    line = _line(crashes.LAYOUT_2017, VALUES, crashes.RECORD_LEN[2017])
    df = crashes.parse_lines([line], 2018)
    assert set(df.columns) == set(crashes.WHITELIST) | {"is_ped", "is_bike"}
    flat = " ".join(map(str, df.iloc[0].to_list()))
    assert "JOHN DOE" not in flat and "99999" not in flat and "CASE-123" not in flat
    r = df.iloc[0]
    assert r["lon"] == pytest.approx(-74.66) and r["lat"] == pytest.approx(40.35)
    assert r["mp"] != r["mp"]  # 999.999 -> NaN
    assert bool(r["is_ped"])
    assert len(r["crash_id"]) == 16


def test_layout_year_mismatch_raises():
    line = _line(crashes.LAYOUT_2017, VALUES, crashes.RECORD_LEN[2017])
    with pytest.raises(ValueError):
        crashes.parse_lines([line], 2012)


def test_bad_coordinates_dropped():
    v = dict(VALUES, lat="0.000000", lon="0.000000")
    df = crashes.parse_lines([_line(crashes.LAYOUT_2017, v, crashes.RECORD_LEN[2017])], 2018)
    assert df["lat"].isna().all() and df["lon"].isna().all()


def test_2001_layout_parses():
    v = dict(VALUES, year=2005, date="03/04/2005", lat="40.3500", lon="74.6600")
    line = _line(crashes.LAYOUT_2001, v, crashes.RECORD_LEN[2001])
    df = crashes.parse_lines([line], 2005)
    assert df.iloc[0]["year"] == 2005 and df.iloc[0]["cross_street"] == "WASHINGTON RD"


def test_split_records_embedded_lf_and_utf8():
    # 2014-2018 files: CRLF-terminated records with bare LF inside text fields
    a = b"2015" + b"x" * 200 + b"\n" + b"y" * 253
    b = b"2015" + b"z" * 454
    recs = crashes.split_records(a + b"\r\n" + b + b"\r\n")
    assert [len(r) for r in recs] == [458, 458]
    # 2023 file: LF-terminated, some records hold UTF-8 sequences that must count as one char
    c = b"2023" + "�".encode() + b"q" * 464
    d = b"2023" + b"\xa0" + b"q" * 464  # lone latin-1 byte, not valid UTF-8
    recs = crashes.split_records(c + b"\n" + d + b"\n")
    assert [len(r) for r in recs] == [469, 469]
