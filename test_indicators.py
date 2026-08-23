"""
test_indicators.py — synthetic-data unit tests for indicators.py.

P1 acceptance criterion (CLAUDE.md §10): "인디케이터 각각 합성데이터 단위테스트 통과."
Each indicator gets a numerically-checkable synthetic case plus a no-lookahead check
where lookahead is structurally possible (rolling windows / rvol).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import indicators as ind


def _ohlcv(close, high=None, low=None, open_=None, volume=None) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    n = len(close)
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    return pd.DataFrame({
        "open": open_ if open_ is not None else close,
        "high": high if high is not None else close,
        "low": low if low is not None else close,
        "close": close,
        "volume": volume if volume is not None else np.full(n, 1_000_000.0),
    }, index=idx)


# --------------------------------------------------------------------------- #
# ATR / ATR%
# --------------------------------------------------------------------------- #

def test_atr_constant_range_converges_to_range():
    # Constant high-low range, no gaps -> true range == range every bar ->
    # Wilder-smoothed ATR converges to that constant range.
    n = 60
    close = np.full(n, 100.0)
    high = close + 2.0
    low = close - 2.0
    df = _ohlcv(close, high=high, low=low)
    a = ind.atr(df, period=14)
    assert np.isclose(a.iloc[-1], 4.0, atol=1e-6)
    assert a.iloc[:13].isna().all()  # min_periods respected


def test_atr_pct_matches_atr_over_close():
    df = _ohlcv(np.linspace(100, 120, 40), high=np.linspace(101, 121, 40),
                low=np.linspace(99, 119, 40))
    a = ind.atr(df, period=14)
    ap = ind.atr_pct(df, period=14)
    pd.testing.assert_series_equal(ap, a / df["close"], check_names=False)


def test_atr_non_negative():
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 1, 100))
    df = _ohlcv(close, high=close + rng.uniform(0, 2, 100),
                low=close - rng.uniform(0, 2, 100))
    a = ind.atr(df).dropna()
    assert (a >= 0).all()


# --------------------------------------------------------------------------- #
# Keltner Channels
# --------------------------------------------------------------------------- #

def test_keltner_flat_series_bands_equal_ema():
    df = _ohlcv(np.full(40, 100.0))
    kc = ind.keltner_channels(df, period=20, atr_mult=1.5)
    # flat price -> ATR=0 eventually -> upper/lower collapse onto mid
    valid = kc.dropna()
    assert np.allclose(valid["upper"], valid["mid"], atol=1e-6)
    assert np.allclose(valid["lower"], valid["mid"], atol=1e-6)


def test_keltner_wider_range_widens_channel():
    idx = pd.date_range("2023-01-02", periods=60, freq="B")
    close = np.full(60, 100.0)
    narrow = pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5,
                           "close": close, "volume": 1e6}, index=idx)
    wide = pd.DataFrame({"open": close, "high": close + 3.0, "low": close - 3.0,
                        "close": close, "volume": 1e6}, index=idx)
    kc_n = ind.keltner_channels(narrow, period=20, atr_mult=1.5)
    kc_w = ind.keltner_channels(wide, period=20, atr_mult=1.5)
    assert (kc_w["upper"] - kc_w["lower"]).iloc[-1] > (kc_n["upper"] - kc_n["lower"]).iloc[-1]


# --------------------------------------------------------------------------- #
# ADX / DMI (Wilder)
# --------------------------------------------------------------------------- #

def test_adx_strong_uptrend_plus_di_dominates():
    n = 80
    close = np.linspace(100, 160, n)
    df = _ohlcv(close, high=close + 1.0, low=close - 1.0)
    dmi = ind.adx(df, period=14)
    valid = dmi.dropna()
    assert (valid["plus_di"] > valid["minus_di"]).all()
    assert valid["adx"].iloc[-1] > 25  # Wilder's own "trending" threshold


def test_adx_flat_series_stays_low():
    df = _ohlcv(np.full(80, 100.0), high=np.full(80, 100.3), low=np.full(80, 99.7))
    dmi = ind.adx(df, period=14)
    valid = dmi.dropna()
    assert valid["adx"].max() < 10  # no directional movement -> ADX near 0


# --------------------------------------------------------------------------- #
# Donchian channels — must be shifted (no lookahead)
# --------------------------------------------------------------------------- #

def test_donchian_no_lookahead():
    # Strictly increasing close/high/low -> today's high is always the running
    # max INCLUDING today. If donchian leaked today's bar, upper[t] would equal
    # high[t]. It must instead equal the max of the PRIOR window only.
    n = 30
    high = np.arange(1, n + 1, dtype=float)
    low = high - 1
    close = high - 0.5
    df = _ohlcv(close, high=high, low=low)
    dc = ind.donchian_channels(df, period=5)
    t = 20
    assert dc["upper"].iloc[t] == df["high"].iloc[t - 5:t].max()
    assert dc["upper"].iloc[t] != df["high"].iloc[t]
    assert dc["lower"].iloc[t] == df["low"].iloc[t - 5:t].min()


def test_donchian_mid_is_average():
    df = _ohlcv(np.linspace(100, 130, 40), high=np.linspace(101, 131, 40),
                low=np.linspace(99, 129, 40))
    dc = ind.donchian_channels(df, period=10)
    valid = dc.dropna()
    assert np.allclose(valid["mid"], (valid["upper"] + valid["lower"]) / 2)


# --------------------------------------------------------------------------- #
# ROC / momentum
# --------------------------------------------------------------------------- #

def test_roc_known_value():
    close = np.array([100.0] * 10 + [110.0] * 5)  # step change after bar 10
    df = _ohlcv(close)
    r = ind.roc(df, period=5)
    assert np.isclose(r.iloc[10], (110.0 - 100.0) / 100.0)
    # bar -1 (idx 14) vs 5 bars back (idx 9, still in the 100 segment)
    assert np.isclose(r.iloc[-1], (110.0 - 100.0) / 100.0)
    # within the flat segment (idx 12 vs idx 10, period=2): truly flat -> 0
    assert np.isclose(ind.roc(df, period=2).iloc[12], 0.0)


def test_momentum_is_roc_alias():
    df = _ohlcv(np.linspace(100, 150, 50))
    pd.testing.assert_series_equal(ind.momentum(df, 20), ind.roc(df, 20))


# --------------------------------------------------------------------------- #
# Bollinger bands
# --------------------------------------------------------------------------- #

def test_bollinger_flat_series_zero_width():
    df = _ohlcv(np.full(30, 100.0))
    bb = ind.bollinger_bands(df, period=10)
    valid = bb.dropna(subset=["ma"])
    assert np.allclose(valid["upper"], valid["ma"])
    assert np.allclose(valid["lower"], valid["ma"])


def test_bollinger_pct_b_bounds_on_normal_data():
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 200))
    df = _ohlcv(close)
    bb = ind.bollinger_bands(df, period=20, k=2.0)
    pb = bb["pct_b"].dropna()
    # 2-sigma bands should contain the overwhelming majority of closes
    assert (pb.between(-0.5, 1.5)).mean() > 0.9


# --------------------------------------------------------------------------- #
# RSI
# --------------------------------------------------------------------------- #

def test_rsi_monotonic_up_approaches_100():
    df = _ohlcv(np.linspace(100, 200, 60))  # strictly increasing, no losses
    r = ind.rsi(df, period=14)
    assert r.iloc[-1] > 95


def test_rsi_monotonic_down_approaches_0():
    df = _ohlcv(np.linspace(200, 100, 60))  # strictly decreasing, no gains
    r = ind.rsi(df, period=14)
    assert r.iloc[-1] < 5


def test_rsi_bounded_0_100():
    rng = np.random.default_rng(2)
    close = 100 + np.cumsum(rng.normal(0, 1, 150))
    df = _ohlcv(close)
    r = ind.rsi(df).dropna()
    assert r.between(0, 100).all()


# --------------------------------------------------------------------------- #
# RVOL — must exclude today (no lookahead)
# --------------------------------------------------------------------------- #

def test_dollar_volume_ma_no_lookahead():
    n = 40
    close = np.full(n, 100.0)
    vol = np.full(n, 1_000.0)
    vol[-1] = 1_000_000.0  # today's volume spikes; must not appear in today's own MA
    df = _ohlcv(close, volume=vol)
    dvma = ind.dollar_volume_ma(df, period=20)
    # today's dollar_volume_ma should reflect only the PRIOR 20 bars (flat 1000),
    # not include today's spike.
    assert dvma.iloc[-1] == pytest.approx(100.0 * 1_000.0, rel=1e-6)


def test_dollar_volume_ma_matches_manual_calc():
    df = _ohlcv(np.linspace(100, 120, 40), volume=np.linspace(1e6, 2e6, 40))
    dvma = ind.dollar_volume_ma(df, period=10)
    manual = (df["close"] * df["volume"]).rolling(10).mean().shift(1)
    pd.testing.assert_series_equal(dvma, manual, check_names=False)


def test_rvol_no_lookahead_and_spike_detection():
    n = 40
    vol = np.full(n, 1_000_000.0)
    vol[-1] = 5_000_000.0  # spike on the last bar only
    df = _ohlcv(np.full(n, 100.0), volume=vol)
    rv = ind.rvol(df, period=20)
    # Spike bar's rvol compares against the PRIOR 20-bar average (excludes the
    # spike itself) -> should read ~5x, not ~diluted-by-itself.
    assert rv.iloc[-1] == pytest.approx(5.0, rel=1e-6)
    # A bar before the spike, with fully flat volume, should read ~1x.
    assert rv.iloc[-2] == pytest.approx(1.0, rel=1e-6)


# --------------------------------------------------------------------------- #
# Realized volatility
# --------------------------------------------------------------------------- #

def test_realized_vol_annualization_scaling():
    rng = np.random.default_rng(3)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, 300))
    df = _ohlcv(close)
    daily = ind.realized_vol(df, period=20, annualize=False)
    ann = ind.realized_vol(df, period=20, annualize=True)
    ratio = (ann / daily).dropna()
    assert np.allclose(ratio, np.sqrt(252), atol=1e-8)


def test_realized_vol_zero_for_constant_price():
    df = _ohlcv(np.full(40, 100.0))
    v = ind.realized_vol(df, period=10).dropna()
    assert np.allclose(v, 0.0)


# --------------------------------------------------------------------------- #
# IBS (Internal Bar Strength)
# --------------------------------------------------------------------------- #

def test_ibs_close_at_low_is_zero_at_high_is_one():
    df = _ohlcv(close=[10.0, 20.0], high=[15.0, 20.0], low=[10.0, 5.0])
    out = ind.ibs(df)
    assert out.iloc[0] == pytest.approx(0.0)  # closed at the low
    assert out.iloc[1] == pytest.approx(1.0)  # closed at the high


def test_ibs_matches_manual_ratio():
    df = _ohlcv(close=[12.0], high=[15.0], low=[10.0])
    out = ind.ibs(df)
    assert out.iloc[0] == pytest.approx((12.0 - 10.0) / (15.0 - 10.0))


def test_ibs_bounded_0_1_on_normal_data():
    rng = np.random.default_rng(5)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, 200))
    high = close + rng.uniform(0.1, 2.0, len(close))
    low = close - rng.uniform(0.1, 2.0, len(close))
    df = _ohlcv(close, high=high, low=low)
    out = ind.ibs(df).dropna()
    assert ((out >= -1e-9) & (out <= 1 + 1e-9)).all()


def test_ibs_nan_when_high_equals_low():
    df = _ohlcv(close=[10.0], high=[10.0], low=[10.0])
    out = ind.ibs(df)
    assert np.isnan(out.iloc[0])


# --------------------------------------------------------------------------- #
# ADR% (Average Daily Range) — 2026-08-05 모멘텀 브리프 §3.2
# --------------------------------------------------------------------------- #

def test_adr_pct_matches_manual_mean_of_range_over_low():
    high = [110.0, 112.0, 108.0, 115.0]
    low = [100.0, 100.0, 100.0, 100.0]
    close = [105.0, 106.0, 104.0, 107.0]
    df = _ohlcv(close, high=high, low=low)
    out = ind.adr_pct(df, period=4)
    expected = np.mean([(h - l) / l for h, l in zip(high, low)])
    assert out.iloc[-1] == pytest.approx(expected)


def test_adr_pct_zero_when_high_equals_low():
    df = _ohlcv(np.full(25, 50.0))
    out = ind.adr_pct(df, period=20).dropna()
    assert np.allclose(out, 0.0)


def test_adr_pct_no_lookahead_unaffected_by_future_bars():
    rng = np.random.default_rng(11)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, 60))
    high = close + rng.uniform(0.5, 2.0, len(close))
    low = close - rng.uniform(0.5, 2.0, len(close))
    df = _ohlcv(close, high=high, low=low)
    full = ind.adr_pct(df, period=20)
    truncated = ind.adr_pct(df.iloc[:40], period=20)
    assert full.iloc[:40].equals(truncated)


# --------------------------------------------------------------------------- #
# RS rating percentile — 2026-08-05 모멘텀 브리프 §1-1
# --------------------------------------------------------------------------- #

def test_rs_rating_percentile_ranks_strongest_name_highest():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    strong = 100 * np.cumprod(1 + np.full(300, 0.003))
    weak = 100 * np.cumprod(1 + np.full(300, -0.001))
    flat = np.full(300, 100.0)
    panel = pd.DataFrame({"STRONG": strong, "WEAK": weak, "FLAT": flat}, index=idx)
    pct = ind.rs_rating_percentile(panel)
    last = pct.iloc[-1]
    assert last["STRONG"] > last["FLAT"] > last["WEAK"]


def test_rs_rating_percentile_bounded_0_100():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2020-01-01", periods=320, freq="B")
    panel = pd.DataFrame(
        {f"S{i}": 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 320)) for i in range(15)},
        index=idx,
    )
    pct = ind.rs_rating_percentile(panel).dropna(how="all")
    assert ((pct.stack() >= 0) & (pct.stack() <= 100)).all()


def test_rs_rating_percentile_excludes_short_history_names_from_ranking():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    established = 100 * np.cumprod(1 + np.full(300, 0.002))
    panel = pd.DataFrame({"OLD": established}, index=idx)
    new_close = np.concatenate([np.full(280, np.nan), 100 * np.cumprod(1 + np.full(20, 0.05))])
    panel["NEW_IPO"] = new_close
    pct = ind.rs_rating_percentile(panel)
    assert np.isnan(pct["NEW_IPO"].iloc[-1])
    assert pct["OLD"].iloc[-1] == pytest.approx(100.0)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
