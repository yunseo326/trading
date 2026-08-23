from __future__ import annotations

import pandas as pd

import fundamentals_data as fd


def _pt(end, filed, val, start=None, form="10-K", fp="FY"):
    p = {"end": end, "filed": filed, "val": val, "form": form, "fp": fp}
    if start is not None:
        p["start"] = start
    return p


def test_tag_series_keeps_annual_duration_excludes_quarterly_footnote():
    gaap = {"Revenues": {"units": {"USD": [
        _pt("2023-12-31", "2024-02-15", 1000, start="2023-01-01"),   # annual, ~365d -> keep
        _pt("2023-03-31", "2024-02-15", 250, start="2023-01-01"),    # ~90d footnote table -> drop
    ]}}}
    df = fd._tag_series(gaap, "Revenues")
    assert len(df) == 1
    assert df.iloc[0]["val"] == 1000


def test_tag_series_instant_fact_no_duration_check():
    gaap = {"Assets": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 5000)]}}}
    df = fd._tag_series(gaap, "Assets")
    assert len(df) == 1 and df.iloc[0]["val"] == 5000


def test_tag_series_keeps_first_disclosure_not_latest_restatement():
    gaap = {"Assets": {"units": {"USD": [
        _pt("2023-12-31", "2024-02-15", 5000),   # original 10-K
        _pt("2023-12-31", "2025-02-13", 5050),   # same fy shown as comparative in NEXT year's 10-K
    ]}}}
    df = fd._tag_series(gaap, "Assets")
    assert len(df) == 1
    assert df.iloc[0]["filed"] == "2024-02-15"
    assert df.iloc[0]["val"] == 5000


def test_tag_series_rejects_non_10k_forms():
    gaap = {"Assets": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 5000, form="10-Q")]}}}
    df = fd._tag_series(gaap, "Assets")
    assert df.empty


def test_first_available_falls_through_chain():
    gaap = {"RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
        _pt("2023-12-31", "2024-02-15", 900),
    ]}}}
    df = fd._first_available(gaap, fd.TAG_CHAINS["revenues"])
    assert len(df) == 1 and df.iloc[0]["val"] == 900


def test_adjust_shares_for_splits_detects_clean_ratio():
    # mirrors the real WMT 2024 3-for-1 split
    s = pd.Series([1200.0, 1150.0, 1100.0, 3300.0, 3250.0])  # split between idx2->idx3
    out = fd._adjust_shares_for_splits(s)
    assert out.iloc[0] == 1200.0 * 3
    assert out.iloc[2] == 1100.0 * 3
    assert out.iloc[3] == 3300.0
    assert out.iloc[4] == 3250.0


def test_adjust_shares_for_splits_ignores_ordinary_buyback():
    # a normal ~5%/yr buyback should NOT be misidentified as a split
    s = pd.Series([1000.0, 950.0, 900.0])
    out = fd._adjust_shares_for_splits(s)
    assert list(out) == [1000.0, 950.0, 900.0]


def test_adjust_shares_for_splits_handles_nan():
    s = pd.Series([1000.0, float("nan"), 3000.0])
    out = fd._adjust_shares_for_splits(s)
    assert out.iloc[0] == 1000.0  # no crash, NaN doesn't trigger a false split


def test_extract_annual_snapshots_liabilities_fallback_when_tag_missing():
    facts = {"facts": {"us-gaap": {
        "Assets": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 1000)]}},
        "StockholdersEquity": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 300)]}},
        "NetIncomeLoss": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 50, start="2023-01-01")]}},
    }, "dei": {}}}
    snap = fd.extract_annual_snapshots(facts)
    assert len(snap) == 1
    assert snap.iloc[0]["liabilities"] == 700  # 1000 - 300, no direct Liabilities tag


def test_extract_annual_snapshots_gross_profit_fallback_from_revenue_minus_cogs():
    facts = {"facts": {"us-gaap": {
        "Assets": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 1000)]}},
        "Revenues": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 500, start="2023-01-01")]}},
        "CostOfGoodsAndServicesSold": {"units": {"USD": [_pt("2023-12-31", "2024-02-15", 300, start="2023-01-01")]}},
    }, "dei": {}}}
    snap = fd.extract_annual_snapshots(facts)
    assert snap.iloc[0]["gross_profit"] == 200
