"""
test_pairs_trading.py — schema/no-lookahead for strategies.pairs_zscore_reversion,
plus pairs_trading.py's spread-construction and pair-selection helpers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import strategies as strat
import pairs_trading as pt


def _synthetic_spread_df(n=400, seed=0) -> pd.DataFrame:
    """A mean-reverting synthetic NAV series (OU-like), shaped like the
    open=high=low=close synthetic frame pairs_trading.build_spread_df emits."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = x[i - 1] * 0.95 + rng.normal(0, 1.0)
    nav = 100 * np.exp(x / 50)
    idx = pd.bdate_range("2015-01-02", periods=n)
    return pd.DataFrame({"open": nav, "high": nav, "low": nav, "close": nav,
                         "volume": 1_000_000.0}, index=idx)


def test_pairs_zscore_schema():
    df = _synthetic_spread_df()
    sig = strat.pairs_zscore_reversion(df)
    assert list(sig.columns)[:2] == ["entry", "stop_price"]
    assert "exit_signal" in sig.columns
    assert sig.index.equals(df.index)
    assert sig["entry"].isin([0, 1]).all()
    assert sig.loc[sig["entry"] == 0, "stop_price"].isna().all()
    assert sig.loc[sig["entry"] == 1, "stop_price"].notna().all()
    assert sig["entry"].sum() > 0, "OU-mean-reverting fixture should trip the entry at least once"


def test_pairs_zscore_entry_fires_on_deep_dip():
    df = _synthetic_spread_df(n=120, seed=0).copy()
    # Force an unambiguous deep, sudden dip well past a -2 z-score after enough
    # warmup for the rolling(60) window to be populated.
    df.loc[df.index[100], ["open", "high", "low", "close"]] = df["close"].iloc[99] * 0.5
    sig = strat.pairs_zscore_reversion(df, lookback=60, entry_z=2.0)
    assert sig["entry"].iloc[100] == 1 or sig["entry"].iloc[101] == 1


def test_pairs_zscore_no_lookahead():
    df = _synthetic_spread_df()
    full = strat.pairs_zscore_reversion(df)
    for t in [70, 120, 200, 300, 399]:
        truncated = strat.pairs_zscore_reversion(df.iloc[:t + 1])
        last = truncated.iloc[-1]
        ref = full.iloc[t]
        assert last["entry"] == ref["entry"], f"t={t}: entry differs under truncation"
        if ref["entry"] == 1:
            assert np.isclose(last["stop_price"], ref["stop_price"])


def test_build_spread_df_ab_ba_are_mirrors_before_borrow_cost():
    idx = pd.bdate_range("2020-01-02", periods=60)
    rng = np.random.default_rng(1)
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    b = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    panel = pd.DataFrame({"A": a, "B": b}, index=idx)
    pair = pt.PairSpec(idx[0], pd.NaT, pd.NaT, "A", "B", beta=1.2, pvalue=0.01, corr=0.9, sector="Tech")
    ab = pt.build_spread_df(panel, pair, idx[0], idx[-1], "AB")
    ba = pt.build_spread_df(panel, pair, idx[0], idx[-1], "BA")
    assert ab is not None and ba is not None
    ret_ab = ab["close"].pct_change().dropna()
    ret_ba = ba["close"].pct_change().dropna()
    # AB and BA should be near-exact negatives of each other modulo the
    # (identical, direction-independent) borrow-cost drag baked into both.
    implied_no_borrow_ab = ret_ab + pt.BORROW_DAILY
    implied_no_borrow_ba = ret_ba + pt.BORROW_DAILY
    assert np.allclose(implied_no_borrow_ab, -implied_no_borrow_ba, atol=1e-9)


def test_find_pairs_at_uses_only_trailing_data_no_lookahead():
    idx = pd.bdate_range("2015-01-02", periods=400)
    rng = np.random.default_rng(2)
    common = np.cumsum(rng.normal(0, 0.01, len(idx)))
    # A and B cointegrated (share a common stochastic trend) for the first
    # 300 bars, then B breaks away into its own independent random walk.
    a = 100 * np.exp(common)
    b_shared = 100 * np.exp(common + rng.normal(0, 0.002, len(idx)))
    b = b_shared.copy()
    b[300:] = b[299] * np.exp(np.cumsum(rng.normal(0.002, 0.02, len(idx) - 300)))
    panel = pd.DataFrame({"A": a, "B": b, "C": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))},
                         index=idx)
    sector_map = {"A": "Tech", "B": "Tech", "C": "Tech"}

    formation_date = idx[280]  # still inside the cointegrated regime
    pairs_early = pt.find_pairs_at(panel, sector_map, formation_date)
    # Recomputing with the SAME trailing window using only data truncated at
    # formation_date (i.e. pretend the post-300 divergence never happened)
    # must give an identical result -> no lookahead into the future divergence.
    truncated_panel = panel.loc[:formation_date]
    pairs_truncated = pt.find_pairs_at(truncated_panel, sector_map, formation_date)
    got_early = sorted((p.sym_a, p.sym_b, round(p.pvalue, 8)) for p in pairs_early)
    got_truncated = sorted((p.sym_a, p.sym_b, round(p.pvalue, 8)) for p in pairs_truncated)
    assert got_early == got_truncated
