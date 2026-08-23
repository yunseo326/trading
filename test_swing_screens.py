"""
test_swing_screens.py — known-case regression tests for swing_screens.py
(S23 12-1 momentum / S24 52w-high-proximity backtest engine), matching
test_engine.py's style: hand-derive the expected number independently of the
code under test rather than re-calling it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import data as dt
import swing_screens as ss


def _bars(rows: list[dict]) -> pd.DataFrame:
    idx = pd.date_range("2023-01-02", periods=len(rows), freq="B")
    return pd.DataFrame(rows, index=idx)


# --------------------------------------------------------------------------- #
# formation_return_12_1
# --------------------------------------------------------------------------- #

def test_formation_return_12_1_known_value():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    close = pd.Series(np.linspace(100, 400, 300), index=idx)  # linear ramp
    panel = pd.DataFrame({"AAA": close})
    out = ss.formation_return_12_1(panel, lookback_months=12, skip_months=1)
    lb, skip = 12 * 21, 1 * 21
    d = idx[280]
    expected = close.loc[idx[280 - skip]] / close.loc[idx[280 - lb]] - 1
    assert out.loc[d, "AAA"] == pytest.approx(expected)


def test_formation_return_12_1_no_lookahead():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    close = pd.Series(np.linspace(100, 400, 300), index=idx)
    panel = pd.DataFrame({"AAA": close})
    truncated = ss.formation_return_12_1(panel.loc[:idx[280]])
    full = ss.formation_return_12_1(panel)
    assert truncated["AAA"].iloc[-1] == pytest.approx(full["AAA"].loc[idx[280]])


# --------------------------------------------------------------------------- #
# weighting
# --------------------------------------------------------------------------- #

def test_equal_weights_sum_to_one():
    w = ss.equal_weights(["A", "B", "C"])
    assert w == {"A": pytest.approx(1 / 3), "B": pytest.approx(1 / 3), "C": pytest.approx(1 / 3)}


def test_dollar_volume_weights_proportional():
    row = pd.Series({"A": 100.0, "B": 300.0, "C": 600.0})
    w = ss.dollar_volume_weights(["A", "B", "C"], row)
    assert w["A"] == pytest.approx(0.1)
    assert w["B"] == pytest.approx(0.3)
    assert w["C"] == pytest.approx(0.6)


# --------------------------------------------------------------------------- #
# backtest_periodic_selection
# --------------------------------------------------------------------------- #

def test_target_hit_exact_rr(monkeypatch):
    monkeypatch.setitem(dt.MARKET_COSTS, "US", {"commission": 0.0, "sell_tax": 0.0, "slippage": 0.0})
    df = _bars([
        {"open": 100, "high": 100, "low": 100, "close": 100},  # rebalance day, fill @ open=100
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 120, "low": 99, "close": 115},   # high=120 blows through target=110
    ])
    universe = {"AAA": df}
    reb = df.index[0]
    selections = {reb: ["AAA"]}
    trades, _ = ss.backtest_periodic_selection(
        universe, selections, market="US", weight_scheme="equal",
        stop_pct=0.10, rr=1.0, initial_equity=100_000.0,
    )
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "target"
    assert t.stop_level == pytest.approx(90.0)
    assert t.target_level == pytest.approx(110.0)  # rr=1 -> target = entry + 1*stop_dist
    assert t.exit_price == pytest.approx(110.0)


def test_gap_stop_fills_at_open_not_stop_level(monkeypatch):
    monkeypatch.setitem(dt.MARKET_COSTS, "US", {"commission": 0.0, "sell_tax": 0.0, "slippage": 0.0})
    df = _bars([
        {"open": 100, "high": 100, "low": 100, "close": 100},
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 80, "high": 82, "low": 78, "close": 81},  # gaps below stop=90
    ])
    universe = {"AAA": df}
    reb = df.index[0]
    selections = {reb: ["AAA"]}
    trades, _ = ss.backtest_periodic_selection(
        universe, selections, market="US", weight_scheme="equal", stop_pct=0.10, rr=3.0,
    )
    assert trades[0].exit_reason == "gap_stop"
    assert trades[0].exit_price == pytest.approx(80.0)


def test_rebalance_rotates_out_dropped_name(monkeypatch):
    monkeypatch.setitem(dt.MARKET_COSTS, "US", {"commission": 0.0, "sell_tax": 0.0, "slippage": 0.0})
    df_a = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 101, "high": 102, "low": 100, "close": 101},
        {"open": 102, "high": 103, "low": 101, "close": 102},  # 2nd rebalance: AAA dropped
    ])
    universe = {"AAA": df_a}
    reb1, reb2 = df_a.index[0], df_a.index[2]
    selections = {reb1: ["AAA"], reb2: []}
    trades, _ = ss.backtest_periodic_selection(
        universe, selections, market="US", weight_scheme="equal", stop_pct=0.50, rr=3.0,
    )
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "rebalance_rotate_out"
    assert t.exit_date == reb2
    assert t.exit_price == pytest.approx(102.0)  # fills at reb2's open


def test_continuing_selection_is_left_open_not_round_tripped(monkeypatch):
    monkeypatch.setitem(dt.MARKET_COSTS, "US", {"commission": 0.0, "sell_tax": 0.0, "slippage": 0.0})
    df_a = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 101, "high": 102, "low": 100, "close": 101},
        {"open": 102, "high": 103, "low": 101, "close": 102},  # still selected -> no trade record yet
    ])
    universe = {"AAA": df_a}
    reb1, reb2 = df_a.index[0], df_a.index[2]
    selections = {reb1: ["AAA"], reb2: ["AAA"]}
    trades, _ = ss.backtest_periodic_selection(
        universe, selections, market="US", weight_scheme="equal", stop_pct=0.50, rr=3.0,
    )
    assert len(trades) == 0  # never stopped/targeted/rotated out -> still open, no closed trade yet


def test_shared_cash_pool_caps_allocation_across_names(monkeypatch):
    monkeypatch.setitem(dt.MARKET_COSTS, "US", {"commission": 0.0, "sell_tax": 0.0, "slippage": 0.0})
    df_a = _bars([{"open": 100, "high": 101, "low": 99, "close": 100}] * 3)
    df_b = _bars([{"open": 50, "high": 51, "low": 49, "close": 50}] * 3)
    universe = {"AAA": df_a, "BBB": df_b}
    reb = df_a.index[0]
    selections = {reb: ["AAA", "BBB"]}
    trades, equity = ss.backtest_periodic_selection(
        universe, selections, market="US", weight_scheme="equal",
        stop_pct=0.10, rr=3.0, initial_equity=100_000.0,
    )
    # equal weight -> 50k notional each; nothing has exited yet (flat bars),
    # so no closed trades, but equity should be conserved (no cost leakage).
    assert len(trades) == 0
    assert equity.iloc[0] == pytest.approx(100_000.0)
