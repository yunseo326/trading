"""
test_letf_engine.py — synthetic-data unit tests for letf_engine.py (ALPHA_LOG.md §7,
TASKS.md P5-1). Every expected value below is hand-derived independently of the
implementation (plain arithmetic), not a restatement of the code under test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import letf_engine as eng


def _idx(n, start="2020-01-01", freq="B"):
    return pd.date_range(start, periods=n, freq=freq)


# --------------------------------------------------------------------------- #
# returns_from_prices
# --------------------------------------------------------------------------- #

def test_returns_from_prices_is_pct_change():
    idx = _idx(4)
    panel = pd.DataFrame({"A": [100, 110, 99, 108.9]}, index=idx)
    r = eng.returns_from_prices(panel)
    assert r["A"].iloc[0] != r["A"].iloc[0]  # NaN first row
    assert r["A"].iloc[1] == pytest.approx(0.10)
    assert r["A"].iloc[2] == pytest.approx(-0.10)
    assert r["A"].iloc[3] == pytest.approx(0.10)


# --------------------------------------------------------------------------- #
# simulate_nav — turnover-based transaction cost + compounding
# --------------------------------------------------------------------------- #

def test_simulate_nav_switch_cost_and_compounding_exact():
    idx = _idx(10)
    r = pd.DataFrame({"A": [0.01] * 10, "B": [0.0] * 10}, index=idx)
    w = pd.DataFrame({"A": [1.0] * 5 + [0.0] * 5, "B": [0.0] * 5 + [1.0] * 5}, index=idx)
    cost = 0.0005

    nav, turnover = eng.simulate_nav(r, w, cost_pct_roundtrip=cost)

    expected = [1 * (1 + 0.01 - 0.5 * cost)]
    for _ in range(4):
        expected.append(expected[-1] * 1.01)
    expected.append(expected[-1] * (1 - 1.0 * cost))  # switch day: gross return 0, full turnover
    expected += [expected[-1]] * 4

    np.testing.assert_allclose(nav.values, expected, rtol=1e-12)
    assert turnover.iloc[0] == pytest.approx(0.5)     # initial entry counts as half round-trip
    assert (turnover.iloc[1:5] == 0).all()
    assert turnover.iloc[5] == pytest.approx(1.0)     # full switch A->B
    assert (turnover.iloc[6:] == 0).all()


def test_simulate_nav_zero_cost_matches_plain_weighted_return():
    idx = _idx(5)
    r = pd.DataFrame({"A": [0.02, -0.01, 0.03, 0.0, 0.01],
                       "B": [0.0, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [0.5] * 5, "B": [0.5] * 5}, index=idx)
    nav, turnover = eng.simulate_nav(r, w, cost_pct_roundtrip=0.0)

    expected = [1.0]
    for ret in [0.02, -0.01, 0.03, 0.0, 0.01]:
        expected.append(expected[-1] * (1 + 0.5 * ret))
    expected = expected[1:]  # drop seed, nav has one entry per row

    np.testing.assert_allclose(nav.values, expected, rtol=1e-12)
    # constant weights after day0 -> no further turnover
    assert (turnover.iloc[1:] == 0).all()


def test_simulate_nav_missing_asset_return_treated_as_zero():
    idx = _idx(3)
    r = pd.DataFrame({"A": [0.05, np.nan, 0.05]}, index=idx)
    w = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=idx)
    nav, _ = eng.simulate_nav(r, w, cost_pct_roundtrip=0.0)
    assert nav.iloc[1] == pytest.approx(nav.iloc[0])  # NaN return -> filled to 0, no change


# --------------------------------------------------------------------------- #
# count_rotations
# --------------------------------------------------------------------------- #

def test_count_rotations_counts_state_flips():
    idx = _idx(6)
    w = pd.DataFrame({"A": [1, 1, 0, 0, 1, 0]}, index=idx, dtype=float)
    # transitions: 1->1(no),1->0(flip),0->0,0->1(flip),1->0(flip) = 3 flips
    assert eng.count_rotations(w, "A") == 3


def test_count_rotations_never_entered_is_zero():
    idx = _idx(4)
    w = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.0]}, index=idx)
    assert eng.count_rotations(w, "A") == 0


# --------------------------------------------------------------------------- #
# periodic_rebalance_nav — drift between rebalances, reset back to target on rebal day
# --------------------------------------------------------------------------- #

def test_periodic_rebalance_no_rebal_in_window_is_pure_drift():
    # rebalance_freq="YS" with idx[0] already on Jan 1 -> the only YS anchor in range
    # is idx[0] itself, which is explicitly skipped (i==0) -> pure buy-and-hold drift.
    idx = pd.bdate_range("2020-01-01", periods=5)
    r = pd.DataFrame({"A": [0.1] * 5, "B": [0.0] * 5}, index=idx)
    target = {"A": 0.5, "B": 0.5}

    nav, turnover = eng.periodic_rebalance_nav(r, target, rebalance_freq="YS",
                                                cost_pct_roundtrip=0.0)

    sleeve_a, sleeve_b = 0.5, 0.5
    expected = [sleeve_a + sleeve_b]
    for _ in range(4):
        sleeve_a *= 1.1
        expected.append(sleeve_a + sleeve_b)

    np.testing.assert_allclose(nav.values, expected, rtol=1e-12)
    assert (turnover == 0).all()


def test_periodic_rebalance_resets_to_target_on_rebal_day():
    # Weekly rebalance anchored on Wednesday; idx spans Mon 1/6 .. Mon 1/13, so the
    # only in-window, non-day0 rebalance date is Wed 1/8.
    idx = pd.bdate_range("2020-01-06", periods=6)
    r = pd.DataFrame({"A": [0.1] * 6, "B": [0.0] * 6}, index=idx)
    target = {"A": 0.5, "B": 0.5}

    nav, turnover = eng.periodic_rebalance_nav(r, target, rebalance_freq="W-WED",
                                                cost_pct_roundtrip=0.0)

    # Hand-derive: day0 no return applied (i==0), pure drift days1-2, reset at day2,
    # then drift days3-5 off the reset base.
    sleeve_a, sleeve_b = 0.5, 0.5
    expected = [sleeve_a + sleeve_b]                     # day0
    sleeve_a *= 1.1; expected.append(sleeve_a + sleeve_b)  # day1 (1/7)
    sleeve_a *= 1.1; total = sleeve_a + sleeve_b            # day2 (1/8) pre-rebalance
    expected.append(total)
    rebal_turnover = abs(sleeve_a / total - 0.5)
    sleeve_a, sleeve_b = 0.5 * total, 0.5 * total            # reset to target
    for _ in range(3):                                      # days 3,4,5
        sleeve_a *= 1.1
        expected.append(sleeve_a + sleeve_b)

    np.testing.assert_allclose(nav.values, expected, rtol=1e-10)
    assert turnover.loc[idx[2]] == pytest.approx(rebal_turnover, rel=1e-10)
    assert turnover.loc[idx[2]] > 0
    assert (turnover.drop(idx[2]) == 0).all()


def test_periodic_rebalance_cost_reduces_total_at_rebal_day():
    idx = pd.bdate_range("2020-01-06", periods=6)
    r = pd.DataFrame({"A": [0.1] * 6, "B": [0.0] * 6}, index=idx)
    target = {"A": 0.5, "B": 0.5}

    nav_free, _ = eng.periodic_rebalance_nav(r, target, rebalance_freq="W-WED",
                                              cost_pct_roundtrip=0.0)
    nav_cost, turnover = eng.periodic_rebalance_nav(r, target, rebalance_freq="W-WED",
                                                     cost_pct_roundtrip=0.01)

    rebal_date = idx[2]
    to = turnover.loc[rebal_date]
    expected_ratio = 1 - to * 0.01
    assert nav_cost.loc[rebal_date] == pytest.approx(nav_free.loc[rebal_date] * expected_ratio)
    # cost persists forward (smaller base compounds from here on)
    assert nav_cost.iloc[-1] < nav_free.iloc[-1]


# --------------------------------------------------------------------------- #
# open_aware_returns (TASKS.md P5-5 — next-day-open execution precision)
# --------------------------------------------------------------------------- #

def test_open_aware_returns_entry_exit_continuation_days():
    idx = _idx(5)
    close = pd.DataFrame({"A": [100.0, 105.0, 110.0, 90.0, 95.0]}, index=idx)
    open_ = pd.DataFrame({"A": [99.0, 104.0, 106.0, 95.0, 94.0]}, index=idx)
    # already-executed weights: flat, enter day1, hold day2, exit day3, flat day4
    weights = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0, 0.0]}, index=idx)

    ret = eng.open_aware_returns(close, open_, weights)

    # day1 = entry -> bought at day1 open, held to day1 close
    assert ret["A"].iloc[1] == pytest.approx(105.0 / 104.0 - 1)
    # day2 = continuation -> ordinary close-to-close
    assert ret["A"].iloc[2] == pytest.approx(110.0 / 105.0 - 1)
    # day3 = exit -> held from day2 close to day3 open only
    assert ret["A"].iloc[3] == pytest.approx(95.0 / 110.0 - 1)
    # day4 = flat throughout -> ordinary close-to-close (irrelevant since weight=0, but
    # the return series itself should still be well-defined)
    assert ret["A"].iloc[4] == pytest.approx(95.0 / 90.0 - 1)


def test_open_aware_returns_feeds_into_simulate_nav_consistently():
    idx = _idx(4)
    close = pd.DataFrame({"A": [100.0, 110.0, 121.0, 108.9]}, index=idx)
    open_ = pd.DataFrame({"A": [100.0, 108.0, 119.0, 115.0]}, index=idx)
    weights = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0]}, index=idx)

    ret = eng.open_aware_returns(close, open_, weights)
    nav, turnover = eng.simulate_nav(ret, weights, cost_pct_roundtrip=0.0)

    # day1 entry: bought at open (108), grew to close (110)
    expected_day1 = 110.0 / 108.0 - 1
    # day2 continuation: ordinary close-to-close
    expected_day2 = 121.0 / 110.0 - 1
    # day3 exit: held from day2 close (121) to day3 open (115) only
    expected_day3 = 115.0 / 121.0 - 1

    assert nav.iloc[1] == pytest.approx(1 + expected_day1)
    assert nav.iloc[2] == pytest.approx((1 + expected_day1) * (1 + expected_day2))
    assert nav.iloc[3] == pytest.approx((1 + expected_day1) * (1 + expected_day2) * (1 + expected_day3))
