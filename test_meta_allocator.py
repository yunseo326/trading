"""
test_meta_allocator.py — unit tests for meta_allocator.py (TASKS.md P2-6, ALPHA_LOG.md §6-1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import meta_allocator as ma


def _detail_row(strategy, fold, oos_start, oos_end, er, n_trades=50, cagr=0.05):
    return {"strategy": strategy, "market": "US", "fold": fold,
           "oos_start": oos_start, "oos_end": oos_end,
           "OOS_expectancy_R": er, "OOS_n_trades": n_trades, "OOS_cagr": cagr}


def _make_detail(strategy, er_sequence):
    rows = []
    for i, er in enumerate(er_sequence):
        start = pd.Timestamp("2010-01-01") + pd.DateOffset(months=6 * i)
        end = start + pd.DateOffset(months=6) - pd.Timedelta(days=1)
        rows.append(_detail_row(strategy, i, start, end, er))
    return pd.DataFrame(rows)


def test_compute_rolling_decisions_warmup_defaults_to_on():
    detail = _make_detail("S1", [-1.0, -1.0, -1.0])  # even a bad strategy starts "on"
    decisions = ma.compute_rolling_decisions(detail, ["S1"], window_folds=2)
    assert decisions.loc[decisions["fold"] == 0, "on"].iloc[0] == True  # noqa: E712
    assert decisions.loc[decisions["fold"] == 0, "n_trailing_folds"].iloc[0] == 0


def test_compute_rolling_decisions_off_after_bad_trailing_window():
    detail = _make_detail("S1", [1.0, -1.0, -1.0, -1.0])
    decisions = ma.compute_rolling_decisions(detail, ["S1"], window_folds=2)
    # fold 3's trailing window is folds [1,2] = [-1.0, -1.0] -> mean < 0 -> off
    assert decisions.loc[decisions["fold"] == 3, "on"].iloc[0] == False  # noqa: E712
    assert decisions.loc[decisions["fold"] == 3, "trailing_er"].iloc[0] == pytest.approx(-1.0)


def test_compute_rolling_decisions_on_after_good_trailing_window():
    detail = _make_detail("S1", [-1.0, 1.0, 1.0, -1.0])
    decisions = ma.compute_rolling_decisions(detail, ["S1"], window_folds=2)
    # fold 3's trailing window is folds [1,2] = [1.0, 1.0] -> mean > 0 -> on,
    # even though fold 3's OWN result (-1.0) is bad -- decision must not see it.
    assert decisions.loc[decisions["fold"] == 3, "on"].iloc[0] == True  # noqa: E712


def test_compute_rolling_decisions_no_lookahead_into_own_fold():
    # Two detail frames identical except fold 2's OWN OOS_expectancy_R differs.
    # Fold 2's "on" decision (based only on folds 0-1) must be unaffected.
    detail_a = _make_detail("S1", [1.0, 1.0, -5.0])
    detail_b = _make_detail("S1", [1.0, 1.0, 5.0])
    dec_a = ma.compute_rolling_decisions(detail_a, ["S1"], window_folds=2)
    dec_b = ma.compute_rolling_decisions(detail_b, ["S1"], window_folds=2)
    on_a = dec_a.loc[dec_a["fold"] == 2, "on"].iloc[0]
    on_b = dec_b.loc[dec_b["fold"] == 2, "on"].iloc[0]
    assert on_a == on_b == True  # noqa: E712 (trailing window [1.0, 1.0] in both cases)


def test_rotation_equity_curve_matches_static_when_all_on():
    detail = pd.concat([_make_detail("S1", [0.5, 0.5, 0.5]), _make_detail("S2", [0.3, 0.3, 0.3])])
    strategies = ["S1", "S2"]
    decisions = ma.compute_rolling_decisions(detail, strategies, window_folds=1)
    # Force every decision "on" regardless of trailing data (isolates the
    # equity-curve math from the decision logic under test elsewhere).
    decisions["on"] = True
    curve = ma.rotation_equity_curve(detail, decisions, strategies)
    np.testing.assert_allclose(curve["rotation_return"].to_numpy(), curve["static_return"].to_numpy())


def test_rotation_equity_curve_off_strategy_contributes_zero_that_fold():
    detail = pd.concat([_make_detail("S1", [0.5, 0.5]), _make_detail("S2", [0.5, 0.5])])
    strategies = ["S1", "S2"]
    decisions = ma.compute_rolling_decisions(detail, strategies, window_folds=1)
    decisions.loc[(decisions["strategy"] == "S2") & (decisions["fold"] == 1), "on"] = False
    decisions.loc[(decisions["strategy"] == "S1") & (decisions["fold"] == 1), "on"] = True
    curve = ma.rotation_equity_curve(detail, decisions, strategies)
    fold1 = curve[curve["fold"] == 1].iloc[0]
    # both strategies have the same period_return; with S2 off, the blended
    # rotation return should be roughly half the static (both-on) return.
    assert fold1["rotation_return"] == pytest.approx(fold1["static_return"] / 2, rel=1e-6)
