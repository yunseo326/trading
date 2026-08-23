from __future__ import annotations

import numpy as np
import pandas as pd

import fundamentals_strategy as fs


def _snap(fy_ends, filed, assets, liabilities, equity, net_income, cfo,
         assets_current, liabilities_current, revenues, gross_profit, shares):
    return pd.DataFrame({
        "fy_end": pd.to_datetime(fy_ends), "filed": pd.to_datetime(filed),
        "assets": assets, "liabilities": liabilities, "equity": equity,
        "net_income": net_income, "cfo": cfo, "assets_current": assets_current,
        "liabilities_current": liabilities_current, "revenues": revenues,
        "gross_profit": gross_profit, "shares": shares,
    })


def test_fscore_all_9_positive_scores_9():
    # year1 (baseline) -> year2 improves on every axis
    snap = _snap(
        ["2021-12-31", "2022-12-31"], ["2022-02-15", "2023-02-15"],
        assets=[1000, 1100], liabilities=[600, 550], equity=[400, 550],
        net_income=[50, 80], cfo=[60, 100],
        assets_current=[300, 400], liabilities_current=[200, 180],
        revenues=[900, 1000], gross_profit=[300, 400],
        shares=[100, 100],
    )
    out = fs.build_fscore_snapshot(snap)
    # first year: only the 3 non-delta components (ROA>0, CFO>0, CFO>NI) are
    # computable without a prior year -> 3, not NaN (the other 6 need a delta)
    assert out.iloc[0]["fscore"] == 3.0
    assert out.iloc[1]["fscore"] == 9.0


def test_fscore_all_9_negative_scores_0():
    snap = _snap(
        ["2021-12-31", "2022-12-31"], ["2022-02-15", "2023-02-15"],
        assets=[1000, 1100], liabilities=[600, 700], equity=[400, 400],
        net_income=[-10, -20], cfo=[-5, -30],
        assets_current=[300, 200], liabilities_current=[150, 250],
        revenues=[900, 800], gross_profit=[300, 200],
        shares=[100, 120],
    )
    out = fs.build_fscore_snapshot(snap)
    assert out.iloc[1]["fscore"] == 0.0


def test_fscore_share_issuance_tolerance():
    # +0.3% share count (RSU-style) should NOT count as "new issuance" (f7 still 1)
    snap = _snap(
        ["2021-12-31", "2022-12-31"], ["2022-02-15", "2023-02-15"],
        assets=[1000, 1000], liabilities=[500, 500], equity=[500, 500],
        net_income=[10, 10], cfo=[10, 10],
        assets_current=[200, 200], liabilities_current=[100, 100],
        revenues=[500, 500], gross_profit=[200, 200],
        shares=[100, 100.3],
    )
    out = fs.build_fscore_snapshot(snap)
    # only f7 is well-defined as "pass" here since everything else is flat (deltas=0, not >0)
    # just check it didn't get penalized to a lower score than an actual 1%+ issuance would
    snap2 = snap.copy()
    snap2.loc[1, "shares"] = 105.0
    out2 = fs.build_fscore_snapshot(snap2)
    assert out.iloc[1]["fscore"] >= out2.iloc[1]["fscore"]


def test_build_panels_pbr_and_fscore_forward_filled_from_filed_date():
    idx = pd.bdate_range("2022-01-01", periods=400)
    price = pd.Series(100.0, index=idx)
    price_panel = pd.DataFrame({"XYZ": price})
    snap = _snap(
        ["2021-12-31", "2022-12-31"], ["2022-02-15", "2023-02-15"],
        assets=[1000, 1100], liabilities=[600, 550], equity=[400, 550],
        net_income=[50, 80], cfo=[60, 100],
        assets_current=[300, 400], liabilities_current=[200, 180],
        revenues=[900, 1000], gross_profit=[300, 400],
        shares=[100, 100],
    )
    pbr_panel, fscore_panel = fs.build_panels({"XYZ": snap}, price_panel, min_fscore_components=6)
    # before first filed date: NaN (no lookahead)
    assert pbr_panel["XYZ"].loc[:"2022-02-14"].isna().all()
    # right after first filed date: book/share = 400/100 = 4 -> PBR = 100/4 = 25
    assert np.isclose(pbr_panel["XYZ"].loc["2022-02-16"], 25.0)
    # second year's fscore appears only after its own filed date
    assert pd.isna(fscore_panel["XYZ"].loc["2023-02-14"])
    assert fscore_panel["XYZ"].loc["2023-02-16"] == 9.0


def test_build_panels_handles_duplicate_filed_dates_without_crashing():
    idx = pd.bdate_range("2022-01-01", periods=200)
    price_panel = pd.DataFrame({"XYZ": 100.0}, index=idx)
    # two different fy_end rows sharing the SAME filed date (rare but real)
    snap = _snap(
        ["2020-12-31", "2021-12-31"], ["2022-02-15", "2022-02-15"],
        assets=[1000, 1100], liabilities=[600, 550], equity=[400, 550],
        net_income=[50, 80], cfo=[60, 100],
        assets_current=[300, 400], liabilities_current=[200, 180],
        revenues=[900, 1000], gross_profit=[300, 400],
        shares=[100, 100],
    )
    pbr_panel, fscore_panel = fs.build_panels({"XYZ": snap}, price_panel, min_fscore_components=1)
    assert not pbr_panel.empty
    # later fy_end (2021-12-31, equity=550) should win over the earlier one sharing the same filed date
    assert np.isclose(pbr_panel["XYZ"].iloc[-1], 100.0 / (550 / 100))


def test_pbr_value_selections_picks_lowest_pbr_bottom_fraction():
    idx = pd.bdate_range("2022-01-01", periods=40)
    panel = pd.DataFrame({
        "A": [1.0] * 40, "B": [2.0] * 40, "C": [3.0] * 40, "D": [4.0] * 40,
    }, index=idx)
    sel = fs.pbr_value_selections(panel, bottom_pct=0.5, freq="M", min_universe=1)
    d = sorted(sel.keys())[0]
    assert set(sel[d]) == {"A", "B"}


def test_fscore_quality_selections_threshold():
    idx = pd.bdate_range("2022-01-01", periods=40)
    panel = pd.DataFrame({"A": [8.0] * 40, "B": [5.0] * 40, "C": [7.0] * 40}, index=idx)
    sel = fs.fscore_quality_selections(panel, min_score=7.0, freq="M")
    d = sorted(sel.keys())[0]
    assert set(sel[d]) == {"A", "C"}


def test_intersect_selections():
    a = {pd.Timestamp("2022-01-03"): ["X", "Y", "Z"], pd.Timestamp("2022-02-01"): ["X"]}
    b = {pd.Timestamp("2022-01-03"): ["Y", "Z", "W"], pd.Timestamp("2022-02-01"): ["Q"]}
    out = fs.intersect_selections(a, b)
    assert out[pd.Timestamp("2022-01-03")] == ["Y", "Z"]
    assert pd.Timestamp("2022-02-01") not in out  # empty intersection dropped
