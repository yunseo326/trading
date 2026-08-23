"""
test_regime_overlay.py — unit tests for regime_overlay.py (2026-07-22, ALPHA_LOG.md §4-5/§3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import data as dt
import regime_overlay as ro


def _matrix_row(strategy, n_bull, er_bull, n_bear, er_bear, n_sideways, er_sideways):
    return {"strategy": strategy, "n_bull": n_bull, "er_bull": er_bull,
           "n_bear": n_bear, "er_bear": er_bear, "n_sideways": n_sideways, "er_sideways": er_sideways}


def test_build_regime_rules_off_when_er_non_positive():
    matrix = pd.DataFrame([_matrix_row("S1", 100, 0.3, 50, -0.1, 80, 0.0)])
    rules = ro.build_regime_rules(matrix)
    assert rules["S1"]["bull"] == "on"
    assert rules["S1"]["bear"] == "off"      # negative E[R]
    assert rules["S1"]["sideways"] == "off"  # exactly zero E[R] -> also off (rule is "<= 0")


def test_build_regime_rules_on_uncertain_when_below_min_sample():
    matrix = pd.DataFrame([_matrix_row("S1", 100, 0.3, 10, -0.5, 80, 0.2)])
    rules = ro.build_regime_rules(matrix, min_sample=30)
    # n=10 < 30 -> flagged uncertain regardless of the (negative) E[R] sign
    assert rules["S1"]["bear"] == "on_uncertain"


def _synthetic_ohlcv(price: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=len(price), freq="B")
    return pd.DataFrame({"open": price, "high": price + 0.3, "low": price - 0.3,
                         "close": price, "volume": 1_000_000}, index=idx)


def _signal_df(idx, entry_dates):
    sig = pd.DataFrame({"entry": 0, "stop_price": np.nan}, index=idx)
    sig.loc[sig.index.isin(entry_dates), "entry"] = 1
    sig.loc[sig.index.isin(entry_dates), "stop_price"] = 90.0
    return sig


def test_mask_signals_zeroes_entries_only_on_off_regime_dates():
    price = 100.0 + 0.5 * np.arange(260)  # strong uptrend -> entire tail is "bull"
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[220, 230, 240]]
    signals = {"AAA": _signal_df(idx, entry_dates)}

    rules = {"S1": {"bull": "off", "bear": "on", "sideways": "on"}}
    masked = ro.mask_signals(signals, index_df, "S1", rules, confirm_days=0)
    # every entry falls in the (confirmed) bull segment, which is ruled "off"
    assert (masked["AAA"]["entry"] == 0).all()
    # original signals dict must be untouched (mask_signals copies)
    assert signals["AAA"].loc[entry_dates, "entry"].sum() == 3


def test_mask_signals_passthrough_when_no_off_regime():
    price = 100.0 + 0.5 * np.arange(260)
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[220, 230, 240]]
    signals = {"AAA": _signal_df(idx, entry_dates)}

    rules = {"S1": {"bull": "on", "bear": "on", "sideways": "on"}}
    masked = ro.mask_signals(signals, index_df, "S1", rules, confirm_days=0)
    pd.testing.assert_frame_equal(masked["AAA"], signals["AAA"])


def test_backtest_with_overlay_false_is_pure_passthrough():
    price = 100.0 + 0.5 * np.arange(260)
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[50, 100, 150]]
    universe = {"AAA": index_df}
    signals = {"AAA": _signal_df(idx, entry_dates)}
    rules = {"S1": {"bull": "off", "bear": "off", "sideways": "off"}}

    trades_no_overlay, _ = ro.backtest_with_overlay(universe, signals, market="US", strategy_name="S1",
                                                     rules=rules, index_df=index_df, use_overlay=False)
    import engine as eng
    trades_direct, _ = eng.backtest_portfolio(universe, signals, market="US")
    assert len(trades_no_overlay) == len(trades_direct)


def test_backtest_with_overlay_true_blocks_entries_in_off_regime():
    price = 100.0 + 0.5 * np.arange(260)
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[220, 230, 240]]  # all in the confirmed "bull" tail
    universe = {"AAA": index_df}
    signals = {"AAA": _signal_df(idx, entry_dates)}
    rules = {"S1": {"bull": "off", "bear": "on", "sideways": "on"}}

    trades, _ = ro.backtest_with_overlay(universe, signals, market="US", strategy_name="S1",
                                         rules=rules, index_df=index_df, confirm_days=0, use_overlay=True)
    assert len(trades) == 0


def test_tilt_signals_widens_stop_only_on_off_regime_dates():
    price = 100.0 + 0.5 * np.arange(260)  # strong uptrend -> tail is "bull"
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    off_date = idx[220]     # in the confirmed bull tail
    on_date = idx[50]       # not confirmed bull yet (early in the series)
    universe = {"AAA": index_df}
    signals = {"AAA": _signal_df(idx, [off_date, on_date])}
    rules = {"S1": {"bull": "off", "bear": "on", "sideways": "on"}}

    tilted = ro.tilt_signals(universe, signals, index_df, "S1", rules,
                             confirm_days=0, reduced_multiplier=0.3)

    entry_price_off = universe["AAA"]["close"].loc[off_date]
    orig_dist = entry_price_off - 90.0
    expected_stop_off = entry_price_off - orig_dist / 0.3
    assert tilted["AAA"]["stop_price"].loc[off_date] == pytest.approx(expected_stop_off)

    # on-regime date is untouched
    assert tilted["AAA"]["stop_price"].loc[on_date] == pytest.approx(90.0)
    # entry flags themselves are never modified by tilt_signals (unlike mask_signals)
    assert tilted["AAA"]["entry"].loc[[off_date, on_date]].sum() == 2
    # original signals dict must be untouched (tilt_signals copies)
    assert signals["AAA"]["stop_price"].loc[off_date] == 90.0


def test_tilt_signals_passthrough_when_no_off_regime():
    price = 100.0 + 0.5 * np.arange(260)
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[220, 230, 240]]
    universe = {"AAA": index_df}
    signals = {"AAA": _signal_df(idx, entry_dates)}

    rules = {"S1": {"bull": "on", "bear": "on", "sideways": "on"}}
    tilted = ro.tilt_signals(universe, signals, index_df, "S1", rules, confirm_days=0)
    pd.testing.assert_frame_equal(tilted["AAA"], signals["AAA"])


def test_tilt_signals_passthrough_when_multiplier_is_one_or_above():
    price = 100.0 + 0.5 * np.arange(260)
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[220, 230, 240]]
    universe = {"AAA": index_df}
    signals = {"AAA": _signal_df(idx, entry_dates)}

    rules = {"S1": {"bull": "off", "bear": "on", "sideways": "on"}}
    tilted = ro.tilt_signals(universe, signals, index_df, "S1", rules,
                             confirm_days=0, reduced_multiplier=1.0)
    pd.testing.assert_frame_equal(tilted["AAA"], signals["AAA"])


def test_backtest_with_tilt_false_is_pure_passthrough():
    price = 100.0 + 0.5 * np.arange(260)
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[50, 100, 150]]
    universe = {"AAA": index_df}
    signals = {"AAA": _signal_df(idx, entry_dates)}
    rules = {"S1": {"bull": "off", "bear": "off", "sideways": "off"}}

    trades_no_tilt, _ = ro.backtest_with_tilt(universe, signals, market="US", strategy_name="S1",
                                              rules=rules, index_df=index_df, use_tilt=False)
    import engine as eng
    trades_direct, _ = eng.backtest_portfolio(universe, signals, market="US")
    assert len(trades_no_tilt) == len(trades_direct)


def test_backtest_with_tilt_shrinks_position_size_in_off_regime():
    # needs a longer series than the other tests: classify_regime needs a ~199-bar
    # warm-up before it confirms "bull", and the entry also needs >= MAX_HOLD_BARS(60)
    # of data left afterward to actually close and count as a Trade.
    price = 100.0 + 0.5 * np.arange(400)
    index_df = _synthetic_ohlcv(price)
    idx = index_df.index
    entry_dates = idx[[220]]  # confirmed bull tail -> "off" for S1
    universe = {"AAA": index_df}
    signals = {"AAA": _signal_df(idx, entry_dates)}
    rules = {"S1": {"bull": "off", "bear": "on", "sideways": "on"}}

    trades_tilt, _ = ro.backtest_with_tilt(universe, signals, market="US", strategy_name="S1",
                                           rules=rules, index_df=index_df, confirm_days=0,
                                           use_tilt=True, reduced_multiplier=0.3)
    trades_plain, _ = ro.backtest_with_tilt(universe, signals, market="US", strategy_name="S1",
                                            rules=rules, index_df=index_df, use_tilt=False)
    # same number of trades fire (tilt never blocks entries, only resizes)
    assert len(trades_tilt) == len(trades_plain) == 1
    # tilted trade has a wider stop distance -> smaller share count for the same risk budget
    assert trades_tilt[0].shares < trades_plain[0].shares
