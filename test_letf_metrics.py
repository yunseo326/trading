"""
test_letf_metrics.py — synthetic-data unit tests for letf_metrics.py (ALPHA_LOG.md §7,
TASKS.md P5-1). Each metric gets an independently hand-computed expected value, not just
a restatement of the implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import letf_metrics as met


def _nav(values, start="2020-01-01", freq="D"):
    idx = pd.date_range(start, periods=len(values), freq=freq)
    return pd.Series(values, index=idx, dtype=float)


# --------------------------------------------------------------------------- #
# CAGR / cumulative return
# --------------------------------------------------------------------------- #

def test_cagr_exact_four_year_doubling():
    # 2020-01-01 -> +1461 days is exactly 4.0 years (365.25*4), spanning one leap day
    # (2020) inside the window — years computation is exact, not approximate.
    start = pd.Timestamp("2020-01-01")
    end = start + pd.Timedelta(days=1461)
    nav = pd.Series([1.0, 2.0], index=[start, end])
    expected = 2.0 ** (1 / 4.0) - 1
    assert met.cagr(nav) == pytest.approx(expected, rel=1e-12)


def test_cagr_too_short_series_is_nan():
    nav = _nav([1.0])
    assert np.isnan(met.cagr(nav))


def test_cumulative_return_matches_ratio():
    nav = _nav([1.0, 1.1, 0.9, 1.5])
    assert met.cumulative_return(nav) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# Annualized vol
# --------------------------------------------------------------------------- #

def test_annualized_vol_zero_for_constant_daily_return():
    nav = _nav([1.0 * (1.001 ** i) for i in range(30)])
    assert met.annualized_vol(nav) == pytest.approx(0.0, abs=1e-10)


def test_annualized_vol_scales_with_daily_std():
    rng = np.random.default_rng(0)
    daily = rng.normal(0, 0.01, size=500)
    # Prepend a base=1.0 point so pct_change() recovers exactly `daily` (500 values,
    # not 499) — otherwise the first daily return gets baked into nav[0] and lost.
    nav_values = np.concatenate([[1.0], (1 + daily).cumprod()])
    nav = pd.Series(nav_values, index=pd.date_range("2020-01-01", periods=501, freq="D"))
    expected = daily.std(ddof=1) * np.sqrt(252)
    assert met.annualized_vol(nav) == pytest.approx(expected, rel=1e-6)


# --------------------------------------------------------------------------- #
# Max drawdown (+ dates)
# --------------------------------------------------------------------------- #

def test_max_drawdown_dates_and_magnitude():
    # day: 0    1    2    3    4    5    6    7
    # nav: 1.0  1.2  1.5  1.0  0.8  1.0  1.3  1.6
    nav = _nav([1.0, 1.2, 1.5, 1.0, 0.8, 1.0, 1.3, 1.6])
    dd = met.max_drawdown(nav)
    assert dd["mdd_pct"] == pytest.approx(0.8 / 1.5 - 1)
    assert dd["peak_date"] == nav.index[2]
    assert dd["trough_date"] == nav.index[4]
    assert dd["recovery_date"] == nav.index[7]  # first day nav >= 1.5 again
    assert dd["days_to_trough"] == 2
    assert dd["days_to_recover"] == 3


def test_max_drawdown_no_recovery_when_series_ends_underwater():
    nav = _nav([1.0, 1.5, 1.2, 0.9])
    dd = met.max_drawdown(nav)
    assert dd["trough_date"] == nav.index[3]
    assert dd["recovery_date"] is None
    assert dd["days_to_recover"] is None


def test_max_drawdown_monotonic_uptrend_is_zero():
    nav = _nav([1.0, 1.1, 1.2, 1.3])
    dd = met.max_drawdown(nav)
    assert dd["mdd_pct"] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Yearly returns
# --------------------------------------------------------------------------- #

def test_yearly_returns_splits_by_calendar_year():
    idx = pd.to_datetime(["2020-01-02", "2020-06-01", "2020-12-30",
                           "2021-01-04", "2021-12-30"])
    nav = pd.Series([1.0, 1.2, 1.5, 1.5, 1.8], index=idx)
    yr = met.yearly_returns(nav)
    assert yr.loc[2020] == pytest.approx(1.5 / 1.0 - 1)
    assert yr.loc[2021] == pytest.approx(1.8 / 1.5 - 1)


# --------------------------------------------------------------------------- #
# Rolling window CAGR
# --------------------------------------------------------------------------- #

def test_rolling_window_cagr_constant_growth_all_windows_equal():
    # Smooth constant daily return over 8 years -> every 5y rolling window should
    # yield ~the same CAGR as the whole-series CAGR (best ~= worst).
    n = 8 * 252
    idx = pd.bdate_range("2010-01-01", periods=n)
    daily_r = 1.0003
    nav = pd.Series(daily_r ** np.arange(n), index=idx)
    rb = met.rolling_best_worst(nav, years=5, step_months=1)
    assert rb["n_windows"] > 0
    assert rb["best_cagr"] == pytest.approx(rb["worst_cagr"], rel=0.02)
    overall = met.cagr(nav)
    assert rb["best_cagr"] == pytest.approx(overall, rel=0.05)


def test_rolling_window_cagr_empty_when_series_shorter_than_window():
    nav = _nav([1.0 * 1.01 ** i for i in range(100)])  # ~100 days, far short of 5y
    df = met.rolling_window_cagr(nav, years=5, step_months=1)
    assert df.empty


def test_summarize_returns_all_expected_keys():
    nav = _nav([1.0 * 1.001 ** i for i in range(400)])
    row = met.summarize(nav, "TEST")
    for key in ["strategy", "start", "end", "n_days", "cagr", "cumulative_return",
                "annualized_vol", "mdd_pct", "mdd_peak_date", "mdd_trough_date",
                "mdd_recovery_date", "rolling5y_best_cagr", "rolling5y_worst_cagr"]:
        assert key in row
    assert row["strategy"] == "TEST"


# --------------------------------------------------------------------------- #
# XIRR / MOIC (적립식·9Sig 영구유입 전략용 자금가중 지표, 2026-07-27)
# --------------------------------------------------------------------------- #

def test_xirr_single_investment_matches_closed_form_cagr():
    # -100 at t0, +121 two years later at a clean 10%/yr compounding rate.
    # 2021-01-01 -> 2023-01-01 spans no leap day, so day-count/365.25 is close to
    # (but not exactly) 2.0 -- assert within 1% relative, not bit-exact.
    cfs = [(pd.Timestamp("2021-01-01"), -100.0), (pd.Timestamp("2023-01-01"), 121.0)]
    assert met.xirr(cfs) == pytest.approx(0.10, rel=1e-2)


def test_xirr_all_outflows_or_all_inflows_is_nan():
    cfs = [(pd.Timestamp("2020-01-01"), -100.0), (pd.Timestamp("2021-01-01"), -50.0)]
    assert np.isnan(met.xirr(cfs))


def test_xirr_recurring_contributions_hand_computed():
    # Three equal -10 contributions 1 year apart, final value +36.31 exactly
    # reproduces r=10%: 10*1.1^2 + 10*1.1 + 10 = 12.1+11.0+10.0 = 33.1 (not used
    # directly -- instead verify NPV(0.10) == 0 for this exact construction).
    cfs = [
        (pd.Timestamp("2020-01-01"), -10.0),
        (pd.Timestamp("2021-01-01"), -10.0),
        (pd.Timestamp("2022-01-01"), -10.0),
        (pd.Timestamp("2022-01-01"), 10.0 * 1.10 ** 2 + 10.0 * 1.10 + 10.0),
    ]
    assert met.xirr(cfs) == pytest.approx(0.10, rel=1e-2)


def test_moic_ratio_of_inflows_to_outflows():
    cfs = [(pd.Timestamp("2020-01-01"), -100.0), (pd.Timestamp("2020-06-01"), -50.0),
           (pd.Timestamp("2021-01-01"), 300.0)]
    assert met.moic(cfs) == pytest.approx(300.0 / 150.0)


def test_moic_zero_outflow_is_nan():
    assert np.isnan(met.moic([(pd.Timestamp("2020-01-01"), 100.0)]))


def test_summarize_contribution_strategy_appends_final_value_as_inflow():
    idx = pd.to_datetime(["2020-01-01", "2020-06-01", "2021-01-01"])
    nav = pd.Series([10.0, 20.6, 41.8], index=idx)
    cashflows = [(idx[0], -10.0), (idx[1], -10.0), (idx[2], -10.0)]
    row = met.summarize_contribution_strategy(nav, cashflows, "TEST_DCA")
    assert row["total_contributed"] == pytest.approx(30.0)
    assert row["final_value"] == pytest.approx(41.8)
    assert row["moic"] == pytest.approx(41.8 / 30.0)
    # xirr must match a manual npv(rate)=0 check at the reported rate
    full_cfs = cashflows + [(idx[2], 41.8)]
    r = row["xirr"]
    npv = sum(a / (1 + r) ** ((pd.Timestamp(d) - idx[0]).days / 365.25) for d, a in full_cfs)
    assert npv == pytest.approx(0.0, abs=1e-6)
