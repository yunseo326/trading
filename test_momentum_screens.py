"""
test_momentum_screens.py — synthetic-data unit tests for momentum_screens.py.

Same acceptance philosophy as test_indicators.py/test_strategies.py: each
screen gets a deliberately-shaped synthetic case that should (or should not)
fire, plus a no-lookahead structural check where lookahead is possible
(rolling windows). Precise numeric formulas (ADR stop, RS percentile) are
independently re-derived rather than re-calling the module a second time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import momentum_screens as ms


def _ohlcv(close, high=None, low=None, open_=None, volume=None) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    n = len(close)
    idx = pd.date_range("2019-01-02", periods=n, freq="B")
    return pd.DataFrame({
        "open": open_ if open_ is not None else close,
        "high": high if high is not None else close,
        "low": low if low is not None else close,
        "close": close,
        "volume": volume if volume is not None else np.full(n, 1_000_000.0),
    }, index=idx)


# --------------------------------------------------------------------------- #
# 0. Regime filter — index vs 200 SMA
# --------------------------------------------------------------------------- #

def test_regime_true_only_when_close_above_sma200():
    n = 260
    close = np.concatenate([np.full(210, 100.0), np.linspace(100, 130, 50)])  # flat then rally
    df = _ohlcv(close)
    mask = ms.regime_index_above_sma200(df)
    sma = df["close"].rolling(200).mean()
    expected = (df["close"] > sma).fillna(False)
    assert (mask == expected).all()
    assert mask.iloc[-1]  # rallying above a flat base -> bullish at the end


def test_regime_false_before_warmup():
    df = _ohlcv(np.full(50, 100.0))
    mask = ms.regime_index_above_sma200(df)
    assert not mask.any()  # no bar has 200 days of history yet


# --------------------------------------------------------------------------- #
# Liquidity / structural filter
# --------------------------------------------------------------------------- #

def test_liquidity_filter_rejects_below_price_floor():
    df = _ohlcv(np.full(40, 3.0), volume=np.full(40, 1e8))  # huge dollar volume, penny price
    ok = ms.liquidity_structural_filter(df, min_avg_dollar_vol=0, price_floor=5.0)
    assert not ok.any()


def test_liquidity_filter_rejects_below_dollar_volume_floor():
    df = _ohlcv(np.full(40, 50.0), volume=np.full(40, 1000.0))  # $50k/day turnover
    ok = ms.liquidity_structural_filter(df, min_avg_dollar_vol=20_000_000.0, price_floor=0)
    assert not ok.any()


def test_liquidity_filter_adr_band_excludes_too_low_and_too_high():
    n = 40
    idx = pd.date_range("2019-01-02", periods=n, freq="B")
    # Three names: near-zero range (too calm), moderate range (ok), extreme range (too wild)
    calm = _ohlcv(np.full(n, 100.0), high=np.full(n, 100.1), low=np.full(n, 99.9),
                  volume=np.full(n, 1e7))
    moderate = _ohlcv(np.full(n, 100.0), high=np.full(n, 103.0), low=np.full(n, 97.0),
                      volume=np.full(n, 1e7))
    wild = _ohlcv(np.full(n, 100.0), high=np.full(n, 140.0), low=np.full(n, 60.0),
                  volume=np.full(n, 1e7))
    kwargs = dict(min_avg_dollar_vol=0, price_floor=0, adr_low_pct=0.02, adr_high_pct=0.08)
    assert not ms.liquidity_structural_filter(calm, **kwargs).iloc[-1]
    assert ms.liquidity_structural_filter(moderate, **kwargs).iloc[-1]
    assert not ms.liquidity_structural_filter(wild, **kwargs).iloc[-1]


# --------------------------------------------------------------------------- #
# 1-1. Minervini Trend Template
# --------------------------------------------------------------------------- #

def _steady_trend_df(n=400, monthly_drift=0.0025, base=50.0, seed=0):
    rng = np.random.default_rng(seed)
    close = base * np.cumprod(1 + monthly_drift + rng.normal(0, 0.0005, n))
    idx = pd.date_range("2018-01-02", periods=n, freq="B")
    return pd.DataFrame({
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": np.full(n, 1_000_000.0),
    }, index=idx)


def test_trend_template_strong_uptrend_outranks_weak_names():
    n = 400
    strong = _steady_trend_df(n, monthly_drift=0.0025, seed=1)
    weak1 = _steady_trend_df(n, monthly_drift=-0.0005, seed=2)
    weak2 = _steady_trend_df(n, monthly_drift=-0.0005, seed=3)
    weak3 = _steady_trend_df(n, monthly_drift=-0.0003, seed=4)
    uni = {"STRONG": strong, "WEAK1": weak1, "WEAK2": weak2, "WEAK3": weak3}
    passed = ms.minervini_trend_template(uni, rs_top_pct=0.30)
    # The strongest name should pass on far more days late in the series (once
    # every rolling window — 252d high, 200d SMA rising — has warmed up) than
    # every weak name, which structurally can't clear "close > rising SMA200"
    # while trending down.
    tail = passed.iloc[300:]
    assert tail["STRONG"].sum() > tail["WEAK1"].sum()
    assert tail["STRONG"].sum() > 0
    assert tail["WEAK1"].sum() == 0


def test_trend_template_fails_all_flat_universe_no_sma_separation():
    n = 300
    idx = pd.date_range("2018-01-02", periods=n, freq="B")
    flat = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                         "volume": 1_000_000.0}, index=idx)
    uni = {"A": flat.copy(), "B": flat.copy()}
    passed = ms.minervini_trend_template(uni)
    # SMA50==SMA150==SMA200 for a perfectly flat series -> criteria 4/5 (strict >) never hold.
    assert not passed.any().any()


def test_trend_template_entries_fire_on_pivot_breakout_with_volume():
    n = 400
    strong = _steady_trend_df(n, monthly_drift=0.0025, seed=1)
    # Force a clean post-warmup breakout with a volume spike on the last bar.
    strong = strong.copy()
    strong.iloc[-1, strong.columns.get_loc("close")] = strong["high"].iloc[-30:-1].max() * 1.05
    strong.iloc[-1, strong.columns.get_loc("volume")] = 10_000_000.0
    weak = _steady_trend_df(n, monthly_drift=-0.0005, seed=2)
    uni = {"STRONG": strong, "WEAK": weak}
    entries = ms.minervini_trend_template_entries(uni, pivot_period=20, vol_mult=1.5)
    assert entries["STRONG"]["entry"].iloc[-1] == 1
    assert entries["WEAK"]["entry"].iloc[-1] == 0


def test_trend_template_no_lookahead():
    n = 400
    strong = _steady_trend_df(n, monthly_drift=0.0025, seed=1)
    weak = _steady_trend_df(n, monthly_drift=-0.0005, seed=2)
    uni = {"STRONG": strong, "WEAK": weak}
    full = ms.minervini_trend_template(uni)
    truncated = ms.minervini_trend_template({s: df.iloc[:350] for s, df in uni.items()})
    pd.testing.assert_frame_equal(full.iloc[:350], truncated)


# --------------------------------------------------------------------------- #
# 1-2. Cup and handle
# --------------------------------------------------------------------------- #

def _cup_handle_df(cup_days=130, handle_days=15, n_pre=40, n_post=10,
                   cup_depth=0.20, handle_depth=0.07, breakout_pct=0.05):
    pre = np.full(n_pre, 100.0)
    t = np.linspace(0, np.pi, cup_days)
    cup = 100 - 100 * cup_depth * np.sin(t)
    handle_t = np.linspace(0, np.pi, handle_days)
    handle = 100 - 100 * handle_depth * np.sin(handle_t)
    post = np.concatenate([[100 * (1 + breakout_pct)],
                          np.full(n_post - 1, 100 * (1 + breakout_pct * 1.01))])
    close = np.concatenate([pre, cup, handle, post])
    n = len(close)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    vol = np.full(n, 1_000_000.0)
    vol[-n_post:] = 3_000_000.0
    return pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5,
                         "close": close, "volume": vol}, index=idx), n_pre + cup_days + handle_days


def test_cup_handle_fires_on_deliberately_shaped_pattern():
    df, breakout_start = _cup_handle_df()
    sig = ms.cup_handle_signals(df, cup_days=130, handle_days=15, require_uptrend=False)
    assert sig["entry"].iloc[breakout_start:].sum() >= 1
    assert sig["entry"].iloc[:breakout_start].sum() == 0  # no premature firing


def test_cup_handle_rejects_cup_too_shallow():
    # 3% cup depth is below the default cup_depth_min=0.12 floor.
    df, breakout_start = _cup_handle_df(cup_depth=0.03)
    sig = ms.cup_handle_signals(df, cup_days=130, handle_days=15, require_uptrend=False)
    assert sig["entry"].sum() == 0


def test_cup_handle_rejects_handle_too_deep():
    # 30% handle pullback breaches handle_depth_max=0.15 and drops below the
    # cup's upper half, so both handle guards should reject it.
    df, breakout_start = _cup_handle_df(handle_depth=0.30)
    sig = ms.cup_handle_signals(df, cup_days=130, handle_days=15, require_uptrend=False)
    assert sig["entry"].sum() == 0


def test_cup_handle_requires_uptrend_when_flagged():
    df, breakout_start = _cup_handle_df()
    sig_ungated = ms.cup_handle_signals(df, cup_days=130, handle_days=15, require_uptrend=False)
    # trend_ma=1 makes "close > SMA(1)" == "close > close" -> always False, so
    # the uptrend gate must suppress every entry regardless of how valid the
    # cup/handle geometry itself is — an unambiguous, non-degenerate way to
    # isolate the gate's effect without having to hand-construct a cup shape
    # that's simultaneously valid AND below its own 150-day trend (a classic
    # O'Neil cup recovers to/through its pre-cup level, which by construction
    # tends to sit ABOVE a 150-day trailing average dominated by the dip).
    sig_gated = ms.cup_handle_signals(df, cup_days=130, handle_days=15,
                                      require_uptrend=True, trend_ma=1)
    assert sig_ungated["entry"].sum() >= 1
    assert sig_gated["entry"].sum() == 0


def test_cup_handle_no_lookahead():
    df, breakout_start = _cup_handle_df()
    full = ms.cup_handle_signals(df, cup_days=130, handle_days=15, require_uptrend=False)
    truncated = ms.cup_handle_signals(df.iloc[:breakout_start + 5], cup_days=130, handle_days=15,
                                      require_uptrend=False)
    pd.testing.assert_series_equal(full["entry"].iloc[:breakout_start + 5],
                                   truncated["entry"])


# --------------------------------------------------------------------------- #
# 1-3. VCP + volume-confirmation axis
# --------------------------------------------------------------------------- #

def _vcp_df(n_trend=200, n_contract=25, n_post=5, breakout_pct=0.06,
           dryup=False):
    trend = 50 * np.cumprod(1 + np.full(n_trend, 0.003))
    contract_osc = np.sin(np.linspace(0, 6 * np.pi, n_contract)) * np.linspace(1.0, 0.05, n_contract)
    contract = trend[-1] * (1 + 0.01 * contract_osc)
    post = np.full(n_post, contract[-1] * (1 + breakout_pct))
    close = np.concatenate([trend, contract, post])
    n = len(close)
    range_pct = np.concatenate([
        np.full(n_trend, 0.02),
        np.linspace(0.02, 0.003, n_contract),
        np.full(n_post, 0.02),
    ])
    high = close * (1 + range_pct / 2)
    low = close * (1 - range_pct / 2)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    if dryup:
        # volume DECLINING through the contraction, then flat on breakout (no surge)
        vol = np.concatenate([
            np.full(n_trend, 1_000_000.0),
            np.linspace(1_000_000.0, 200_000.0, n_contract),
            np.full(n_post, 200_000.0),
        ])
    else:
        vol = np.full(n, 1_000_000.0)
        vol[-n_post:] = 3_000_000.0
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                         "volume": vol}, index=idx), n_trend + n_contract


def test_vcp_breakout_surge_fires_on_contraction_then_volume_breakout():
    df, breakout_start = _vcp_df()
    sig = ms.vcp_signals(df, contraction_lookback=15, pivot_period=10, volume_mode="breakout_surge")
    assert sig["entry"].iloc[breakout_start:].sum() >= 1


def test_vcp_breakout_surge_does_not_fire_without_volume_confirmation():
    df, breakout_start = _vcp_df(dryup=True)  # breakout happens but on FLAT/low volume
    sig = ms.vcp_signals(df, contraction_lookback=15, pivot_period=10, volume_mode="breakout_surge")
    assert sig["entry"].sum() == 0


def test_vcp_pre_pivot_buildup_fires_when_volume_ramps_into_pivot():
    n_trend, n_contract, n_post = 200, 25, 5
    trend = 50 * np.cumprod(1 + np.full(n_trend, 0.003))
    contract_osc = np.sin(np.linspace(0, 6 * np.pi, n_contract)) * np.linspace(1.0, 0.05, n_contract)
    contract = trend[-1] * (1 + 0.01 * contract_osc)
    post = np.full(n_post, contract[-1] * 1.06)
    close = np.concatenate([trend, contract, post])
    n = len(close)
    range_pct = np.concatenate([np.full(n_trend, 0.02), np.linspace(0.02, 0.003, n_contract),
                               np.full(n_post, 0.02)])
    high = close * (1 + range_pct / 2)
    low = close * (1 - range_pct / 2)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    # Volume ramps UP steadily through contraction+breakout (accumulation hypothesis),
    # never spiking sharply above its own recent average -> breakout_surge shouldn't fire.
    vol = np.concatenate([
        np.full(n_trend, 500_000.0),
        np.linspace(500_000.0, 1_500_000.0, n_contract),
        np.linspace(1_550_000.0, 1_700_000.0, n_post),
    ])
    df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                       "volume": vol}, index=idx)
    sig_buildup = ms.vcp_signals(df, contraction_lookback=15, pivot_period=10,
                                 volume_mode="pre_pivot_buildup", dryup_lookback=10)
    sig_surge = ms.vcp_signals(df, contraction_lookback=15, pivot_period=10,
                               volume_mode="breakout_surge")
    assert sig_buildup["entry"].iloc[n_trend + n_contract:].sum() >= 1
    assert sig_surge["entry"].sum() == 0


def test_vcp_unknown_volume_mode_raises():
    df, _ = _vcp_df()
    with pytest.raises(ValueError):
        ms.vcp_signals(df, volume_mode="bogus")


# --------------------------------------------------------------------------- #
# 3.2 Stop-rule appliers — ADR-based vs fixed %, kept strictly separate
# --------------------------------------------------------------------------- #

def test_apply_fixed_stop_matches_hand_computed_value():
    close = [100.0, 101.0, 102.0]
    df = _ohlcv(close)
    entry_df = pd.DataFrame({"entry": [0, 1, 0]}, index=df.index)
    out = ms.apply_fixed_stop(entry_df, df, stop_pct=0.08)
    assert np.isnan(out["stop_price"].iloc[0])
    assert out["stop_price"].iloc[1] == pytest.approx(101.0 * 0.92)
    assert np.isnan(out["stop_price"].iloc[2])


def test_apply_adr_stop_matches_hand_computed_value():
    high = [110.0, 112.0, 108.0, 115.0]
    low = [100.0, 100.0, 100.0, 100.0]
    close = [105.0, 106.0, 104.0, 107.0]
    df = _ohlcv(close, high=high, low=low)
    entry_df = pd.DataFrame({"entry": [0, 0, 0, 1]}, index=df.index)
    out = ms.apply_adr_stop(entry_df, df, adr_period=4, k=2.0)
    expected_adr = np.mean([(h - l) / l for h, l in zip(high, low)])
    expected_stop = 107.0 * (1 - expected_adr * 2.0)
    assert out["stop_price"].iloc[3] == pytest.approx(expected_stop)


def test_apply_adr_stop_clips_extreme_k_below_full_loss():
    # ADR% ~40%/day * k=10 would imply a >100% stop distance without the clip.
    high = [200.0] * 25
    low = [100.0] * 25
    close = [150.0] * 25
    df = _ohlcv(close, high=high, low=low)
    entry_df = pd.DataFrame({"entry": [0] * 24 + [1]}, index=df.index)
    out = ms.apply_adr_stop(entry_df, df, adr_period=20, k=10.0)
    assert out["stop_price"].iloc[-1] > 0  # never crosses to zero/negative
    assert out["stop_price"].iloc[-1] == pytest.approx(150.0 * 0.05)  # clipped at 95% stop distance


def test_adr_and_fixed_stop_are_independent_not_mixed():
    """The brief explicitly requires these two stop rules stay separate
    experiments, never combined in the same run — sanity-check they produce
    genuinely different stop levels for the same entry (not silently
    delegating to one another)."""
    high = [103.0] * 25
    low = [97.0] * 25
    close = [100.0] * 25
    df = _ohlcv(close, high=high, low=low)
    entry_df = pd.DataFrame({"entry": [0] * 24 + [1]}, index=df.index)
    fixed = ms.apply_fixed_stop(entry_df, df, stop_pct=0.08)
    adr = ms.apply_adr_stop(entry_df, df, adr_period=20, k=2.0)
    assert fixed["stop_price"].iloc[-1] != pytest.approx(adr["stop_price"].iloc[-1])


# --------------------------------------------------------------------------- #
# Regime + liquidity gating
# --------------------------------------------------------------------------- #

def test_gate_signals_zeroes_entries_outside_regime():
    n = 260
    idx_close = np.concatenate([np.full(210, 100.0), np.linspace(100, 130, 50)])
    idx_df = pd.DataFrame({"close": idx_close}, index=pd.date_range("2019-01-02", periods=n, freq="B"))
    regime_mask = ms.regime_index_above_sma200(idx_df)

    stock = _ohlcv(np.full(n, 50.0), volume=np.full(n, 1e7))
    sig = pd.DataFrame({"entry": 1, "stop_price": 45.0}, index=stock.index)  # always-on raw signal
    gated = ms.gate_signals({"S": sig}, {"S": stock}, regime_mask=regime_mask)["S"]

    assert gated["entry"].sum() < n  # some days gated off
    assert gated.loc[regime_mask.reindex(gated.index).fillna(False), "entry"].eq(1).all()
    assert gated.loc[~regime_mask.reindex(gated.index).fillna(False), "entry"].eq(0).all()
    assert gated.loc[gated["entry"] == 0, "stop_price"].isna().all()


def test_gate_signals_zeroes_entries_outside_liquidity_floor():
    n = 60
    stock = _ohlcv(np.full(n, 50.0), volume=np.full(n, 100.0))  # tiny turnover, always fails floor
    sig = pd.DataFrame({"entry": 1, "stop_price": 45.0}, index=stock.index)
    gated = ms.gate_signals({"S": sig}, {"S": stock},
                            liquidity_kwargs=dict(min_avg_dollar_vol=20_000_000.0))["S"]
    assert gated["entry"].sum() == 0


def test_gate_signals_no_gates_is_a_passthrough():
    n = 30
    stock = _ohlcv(np.full(n, 50.0), volume=np.full(n, 1e7))
    sig = pd.DataFrame({"entry": [1 if i % 5 == 0 else 0 for i in range(n)],
                        "stop_price": 45.0}, index=stock.index)
    gated = ms.gate_signals({"S": sig}, {"S": stock})["S"]
    assert gated["entry"].equals(sig["entry"])


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
