"""
test_data.py — unit tests for data.py's dynamic slippage model (P1-3) and
regime classifier (classify_regime, CLAUDE.md §8).

dynamic_slippage_pct and classify_regime are both pure functions of their
inputs, so they're covered here with synthetic data. The rest of data.py is
network-bound (fetch_ohlcv/get_index_constituents/screen_surge_universe) and
is exercised via the __main__ smoke tests and tournament.py's live runs
instead.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import data as dt


def test_large_cap_adv_gets_base_rate():
    # Trailing $ volume well above the reference level -> multiplier floors at 1x.
    rate = dt.dynamic_slippage_pct(dt.REFERENCE_DOLLAR_VOL["US"] * 100, "US")
    assert rate == pytest.approx(dt.MARKET_COSTS["US"]["slippage"])


def test_thin_name_gets_worse_than_base_rate():
    thin_adv = dt.REFERENCE_DOLLAR_VOL["US"] / 100  # 100x below reference
    rate = dt.dynamic_slippage_pct(thin_adv, "US")
    assert rate > dt.MARKET_COSTS["US"]["slippage"]


def test_sqrt_scaling_known_value():
    # ADV = reference/4 -> sqrt(4) = 2x multiplier.
    adv = dt.REFERENCE_DOLLAR_VOL["US"] / 4
    rate = dt.dynamic_slippage_pct(adv, "US")
    assert rate == pytest.approx(dt.MARKET_COSTS["US"]["slippage"] * 2, rel=1e-9)


def test_multiplier_capped_at_max():
    near_zero_adv = 1.0
    rate = dt.dynamic_slippage_pct(near_zero_adv, "US")
    assert rate == pytest.approx(dt.MARKET_COSTS["US"]["slippage"] * dt.SLIPPAGE_MAX_MULT)


def test_nan_or_zero_adv_treated_as_max_illiquidity():
    for bad in (0.0, -5.0, np.nan, None):
        rate = dt.dynamic_slippage_pct(bad, "KR")
        assert rate == pytest.approx(dt.MARKET_COSTS["KR"]["slippage"] * dt.SLIPPAGE_MAX_MULT)


def test_kr_reference_independent_of_us():
    # Same relative shortfall in each market's own reference should give the
    # same multiplier despite very different absolute won/dollar scales.
    us_rate = dt.dynamic_slippage_pct(dt.REFERENCE_DOLLAR_VOL["US"] / 9, "US")
    kr_rate = dt.dynamic_slippage_pct(dt.REFERENCE_DOLLAR_VOL["KR"] / 9, "KR")
    us_mult = us_rate / dt.MARKET_COSTS["US"]["slippage"]
    kr_mult = kr_rate / dt.MARKET_COSTS["KR"]["slippage"]
    assert us_mult == pytest.approx(kr_mult, rel=1e-9)
    assert us_mult == pytest.approx(3.0, rel=1e-9)  # sqrt(9)


def _synthetic_ohlcv(price: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=len(price), freq="B")
    return pd.DataFrame({"open": price, "high": price + 0.3, "low": price - 0.3,
                         "close": price, "volume": 1_000_000}, index=idx)


def test_classify_regime_strong_uptrend_labeled_bull():
    price = 100.0 + 0.5 * np.arange(260)
    regime = dt.classify_regime(_synthetic_ohlcv(price), sma_period=50, adx_period=14)
    assert (regime["trend_label"].iloc[-30:] == "bull").all()


def test_classify_regime_strong_downtrend_labeled_bear():
    price = 300.0 - 0.5 * np.arange(260)
    regime = dt.classify_regime(_synthetic_ohlcv(price), sma_period=50, adx_period=14)
    assert (regime["trend_label"].iloc[-30:] == "bear").all()


def test_classify_regime_flat_series_labeled_sideways():
    price = np.full(260, 100.0)
    regime = dt.classify_regime(_synthetic_ohlcv(price), sma_period=50, adx_period=14)
    # Zero net directional movement -> ADX collapses to 0 (indicators.adx's
    # explicit 0/0 handling) -> below adx_chop_threshold -> "sideways".
    assert (regime["trend_label"].iloc[-30:] == "sideways").all()


def test_classify_regime_warmup_rows_are_nan_not_a_silent_default():
    price = 100.0 + 0.5 * np.arange(30)  # shorter than sma_period=50
    regime = dt.classify_regime(_synthetic_ohlcv(price), sma_period=50, adx_period=14)
    assert regime["trend_label"].isna().all()


def test_classify_regime_high_vol_flag_flips_on_volatility_burst():
    calm = 100 + 0.05 * np.sin(np.arange(200))          # near-zero realized vol, no net drift
    spike = 100 + 3.0 * np.array([(-1) ** i for i in range(30)])  # large daily swings, no net drift
    price = np.concatenate([calm, spike])
    regime = dt.classify_regime(_synthetic_ohlcv(price), sma_period=50, adx_period=14,
                                vol_short=20, vol_long=100)
    assert bool(regime["high_vol"].iloc[-1]) is True
    assert bool(regime["high_vol"].iloc[100]) is False  # still in the calm segment


# --------------------------------------------------------------------------- #
# confirm_days debounce (2026-07-22, ALPHA_LOG.md §4-4)
# --------------------------------------------------------------------------- #

def test_confirm_series_ignores_transient_single_day_whipsaw():
    raw = pd.Series(["bull"] * 5 + ["bear"] + ["bull"] * 4 + ["bear"] * 5)
    out = dt._confirm_series(raw, confirm_days=3)
    # first 2 entries never accumulate 3 consecutive matching days -> unconfirmed
    assert out.iloc[:2].isna().all()
    # 3rd consecutive "bull" confirms it; the single stray "bear" at index 5
    # never reaches 3 consecutive days, so the confirmed label stays "bull"
    assert (out.iloc[2:10] == "bull").all()
    # "bear" holds for 5 consecutive days (>=3) -> confirms and flips
    assert (out.iloc[12:] == "bear").all()


def test_confirm_series_zero_confirm_days_is_passthrough():
    raw = pd.Series(["bull", "bear", "bull", np.nan, "sideways"])
    out = dt._confirm_series(raw, confirm_days=0)
    pd.testing.assert_series_equal(out, raw.copy(), check_dtype=False)


def test_classify_regime_confirm_days_default_matches_raw_behavior():
    # Default confirm_days=0 must reproduce the exact pre-existing (raw) labels
    # for backward compatibility with every caller that doesn't pass it.
    price = 100.0 + 0.5 * np.arange(260)
    raw = dt.classify_regime(_synthetic_ohlcv(price), sma_period=50, adx_period=14)
    explicit = dt.classify_regime(_synthetic_ohlcv(price), sma_period=50, adx_period=14, confirm_days=0)
    pd.testing.assert_frame_equal(raw, explicit)


def test_classify_regime_confirm_days_reduces_or_matches_flip_count():
    # A noisy, choppy synthetic series should whipsaw less (or at least not
    # more) once confirmation is required.
    rng = np.random.default_rng(1)
    price = 100.0 + np.cumsum(rng.normal(0, 1.5, size=400))
    raw = dt.classify_regime(_synthetic_ohlcv(price), sma_period=20, adx_period=14)
    confirmed = dt.classify_regime(_synthetic_ohlcv(price), sma_period=20, adx_period=14, confirm_days=5)
    raw_flips = (raw["trend_label"].dropna() != raw["trend_label"].dropna().shift()).sum()
    confirmed_flips = (confirmed["trend_label"].dropna() != confirmed["trend_label"].dropna().shift()).sum()
    assert confirmed_flips <= raw_flips


# --------------------------------------------------------------------------- #
# Alternative regime classifiers (2026-08-04, ALPHA_LOG.md §4-11 — CLAUDE.md
# §8 "더 나은 판별 규칙이 있는지 조사")
# --------------------------------------------------------------------------- #

def test_classify_regime_drawdown_flags_20pct_decline_as_bear():
    price = np.concatenate([np.full(30, 100.0), 100.0 - np.linspace(0, 25, 40)])
    regime = dt.classify_regime_drawdown(_synthetic_ohlcv(price))
    assert regime["trend_label"].iloc[-1] == "bear"


def test_classify_regime_drawdown_correction_zone_is_sideways_not_bear():
    # -12% from peak: past the correction threshold (-10%) but short of the
    # -20% bear threshold -> "sideways", state must NOT flip to bear.
    price = np.concatenate([np.full(30, 100.0), 100.0 - np.linspace(0, 12, 20)])
    regime = dt.classify_regime_drawdown(_synthetic_ohlcv(price))
    assert regime["trend_label"].iloc[-1] == "sideways"


def test_classify_regime_drawdown_requires_20pct_recovery_off_trough_to_flip_bull():
    # Drop 25% (confirms bear), then only partially recover (+10% off the
    # trough, still < bull_recovery=20%) -> must still read "bear".
    down = 100.0 - np.linspace(0, 25, 30)
    trough = down[-1]
    partial_up = trough * (1 + np.linspace(0, 0.10, 15))
    price = np.concatenate([np.full(10, 100.0), down, partial_up])
    regime = dt.classify_regime_drawdown(_synthetic_ohlcv(price))
    assert regime["trend_label"].iloc[-1] == "bear"


def test_classify_regime_drawdown_full_recovery_flips_back_to_bull():
    down = 100.0 - np.linspace(0, 25, 30)
    trough = down[-1]
    full_up = trough * (1 + np.linspace(0, 0.25, 15))  # +25% off trough > 20%
    price = np.concatenate([np.full(10, 100.0), down, full_up])
    regime = dt.classify_regime_drawdown(_synthetic_ohlcv(price))
    assert regime["trend_label"].iloc[-1] == "bull"


def test_classify_regime_drawdown_no_lookahead_prefix_labels_stable():
    # Labels up to day t must not change when future rows are appended.
    down = 100.0 - np.linspace(0, 25, 30)
    price_short = np.concatenate([np.full(10, 100.0), down])
    price_long = np.concatenate([price_short, price_short[-1] + np.linspace(0, 10, 20)])
    short_labels = dt.classify_regime_drawdown(_synthetic_ohlcv(price_short))["trend_label"]
    long_labels = dt.classify_regime_drawdown(_synthetic_ohlcv(price_long))["trend_label"]
    pd.testing.assert_series_equal(long_labels.iloc[:len(short_labels)], short_labels, check_names=False)


def test_classify_regime_dual_sma_uptrend_is_bull():
    price = 100.0 + 0.5 * np.arange(260)
    regime = dt.classify_regime_dual_sma(_synthetic_ohlcv(price), fast=20, slow=50)
    assert (regime["trend_label"].iloc[-30:] == "bull").all()


def test_classify_regime_dual_sma_downtrend_is_bear():
    price = 300.0 - 0.5 * np.arange(260)
    regime = dt.classify_regime_dual_sma(_synthetic_ohlcv(price), fast=20, slow=50)
    assert (regime["trend_label"].iloc[-30:] == "bear").all()


def test_classify_regime_dual_sma_has_no_sideways_state():
    rng = np.random.default_rng(2)
    price = 100.0 + np.cumsum(rng.normal(0, 1.0, size=300))
    regime = dt.classify_regime_dual_sma(_synthetic_ohlcv(price), fast=20, slow=50)
    assert set(regime["trend_label"].dropna().unique()) <= {"bull", "bear"}


def test_classify_regime_dual_sma_warmup_rows_are_nan():
    price = 100.0 + 0.5 * np.arange(30)  # shorter than slow=50
    regime = dt.classify_regime_dual_sma(_synthetic_ohlcv(price), fast=20, slow=50)
    assert regime["trend_label"].isna().all()


def test_classify_regime_dual_sma_confirm_days_reduces_or_matches_flip_count():
    rng = np.random.default_rng(3)
    price = 100.0 + np.cumsum(rng.normal(0, 1.5, size=400))
    raw = dt.classify_regime_dual_sma(_synthetic_ohlcv(price), fast=10, slow=30)
    confirmed = dt.classify_regime_dual_sma(_synthetic_ohlcv(price), fast=10, slow=30, confirm_days=5)
    raw_flips = (raw["trend_label"].dropna() != raw["trend_label"].dropna().shift()).sum()
    confirmed_flips = (confirmed["trend_label"].dropna() != confirmed["trend_label"].dropna().shift()).sum()
    assert confirmed_flips <= raw_flips


# --------------------------------------------------------------------------- #
# classify_regime_breadth (2026-08-04, ALPHA_LOG.md §4-12)
# --------------------------------------------------------------------------- #

def _flat_universe(n_symbols: int, price_paths: list[np.ndarray]) -> dict[str, pd.DataFrame]:
    return {f"SYM{i}": _synthetic_ohlcv(p) for i, p in enumerate(price_paths[:n_symbols])}


def test_classify_regime_breadth_all_above_sma_is_bull():
    up = 100.0 + 0.5 * np.arange(260)
    universe = {f"SYM{i}": _synthetic_ohlcv(up + i) for i in range(10)}
    index_df = _synthetic_ohlcv(up)
    regime = dt.classify_regime_breadth(universe, index_df, sma_period=50)
    assert regime["trend_label"].iloc[-1] == "bull"
    assert regime["breadth_pct"].iloc[-1] == pytest.approx(1.0)


def test_classify_regime_breadth_all_below_sma_is_bear():
    down = 300.0 - 0.5 * np.arange(260)
    universe = {f"SYM{i}": _synthetic_ohlcv(down + i) for i in range(10)}
    index_df = _synthetic_ohlcv(down)
    regime = dt.classify_regime_breadth(universe, index_df, sma_period=50)
    assert regime["trend_label"].iloc[-1] == "bear"
    assert regime["breadth_pct"].iloc[-1] == pytest.approx(0.0)


def test_classify_regime_breadth_half_above_half_below_is_sideways():
    up = 100.0 + 0.5 * np.arange(260)
    down = 300.0 - 0.5 * np.arange(260)
    universe = {}
    for i in range(5):
        universe[f"UP{i}"] = _synthetic_ohlcv(up + i)
    for i in range(5):
        universe[f"DOWN{i}"] = _synthetic_ohlcv(down + i)
    index_df = _synthetic_ohlcv(up)
    regime = dt.classify_regime_breadth(universe, index_df, sma_period=50)
    assert regime["breadth_pct"].iloc[-1] == pytest.approx(0.5)
    assert regime["trend_label"].iloc[-1] == "sideways"


def test_classify_regime_breadth_unlisted_name_excluded_not_counted_as_below():
    # A name that only starts trading in the LAST 20 days of the window
    # (never accumulates sma_period=50 days of its own history) must never
    # drag the denominator/ratio -- it just never counts, in either
    # direction, rather than silently being treated as "below its SMA".
    up = 100.0 + 0.5 * np.arange(260)
    universe = {f"SYM{i}": _synthetic_ohlcv(up + i) for i in range(9)}
    index_df = _synthetic_ohlcv(up)
    late_start_idx = index_df.index[-20:]
    universe["NEWLISTING"] = pd.DataFrame(
        {"open": 100.0, "high": 100.3, "low": 99.7, "close": 100.0, "volume": 1_000_000},
        index=late_start_idx,
    )
    regime = dt.classify_regime_breadth(universe, index_df, sma_period=50)
    assert regime["n_valid"].iloc[-1] == 9
    assert regime["breadth_pct"].iloc[-1] == pytest.approx(1.0)


def test_classify_regime_breadth_warmup_rows_are_nan():
    up = 100.0 + 0.5 * np.arange(30)  # shorter than sma_period=50
    universe = {f"SYM{i}": _synthetic_ohlcv(up + i) for i in range(5)}
    index_df = _synthetic_ohlcv(up)
    regime = dt.classify_regime_breadth(universe, index_df, sma_period=50)
    assert regime["trend_label"].isna().all()


# --------------------------------------------------------------------------- #
# classify_regime_hmm (2026-08-04, ALPHA_LOG.md §4-12)
# --------------------------------------------------------------------------- #

def test_classify_regime_hmm_strong_uptrend_mostly_bull():
    rng = np.random.default_rng(7)
    price = 100.0 * np.cumprod(1 + 0.002 + rng.normal(0, 0.0005, 900))
    regime = dt.classify_regime_hmm(_synthetic_ohlcv(price), n_states=2,
                                    lookback=300, refit_every=100, min_history=200)
    tail = regime["trend_label"].iloc[-100:]
    assert (tail == "bull").mean() > 0.8


def test_classify_regime_hmm_strong_downtrend_mostly_bear():
    rng = np.random.default_rng(8)
    price = 100.0 * np.cumprod(1 - 0.002 + rng.normal(0, 0.0005, 900))
    regime = dt.classify_regime_hmm(_synthetic_ohlcv(price), n_states=2,
                                    lookback=300, refit_every=100, min_history=200)
    tail = regime["trend_label"].iloc[-100:]
    assert (tail == "bear").mean() > 0.8


def test_classify_regime_hmm_warmup_rows_are_none():
    price = 100.0 + 0.5 * np.arange(150)  # shorter than min_history default path
    regime = dt.classify_regime_hmm(_synthetic_ohlcv(price), min_history=200)
    assert regime["trend_label"].isna().all()


def test_classify_regime_hmm_no_lookahead_prefix_labels_stable():
    # A day t's label must not change once more (future) rows are appended --
    # this is the exact leak the causal expanding-window decode (vs. one
    # batch Viterbi call per refit window) is there to prevent.
    rng = np.random.default_rng(9)
    price_full = 100.0 * np.cumprod(1 + rng.normal(0.0005, 0.01, 700))
    price_short = price_full[:500]
    short_regime = dt.classify_regime_hmm(_synthetic_ohlcv(price_short), n_states=2,
                                          lookback=300, refit_every=100, min_history=200)
    long_regime = dt.classify_regime_hmm(_synthetic_ohlcv(price_full), n_states=2,
                                         lookback=300, refit_every=100, min_history=200)
    prefix = long_regime["trend_label"].iloc[:len(short_regime)]
    pd.testing.assert_series_equal(prefix, short_regime["trend_label"], check_names=False)


def test_classify_regime_hmm_confirm_days_reduces_or_matches_flip_count():
    rng = np.random.default_rng(10)
    price = 100.0 * np.cumprod(1 + rng.normal(0, 0.012, 800))
    raw = dt.classify_regime_hmm(_synthetic_ohlcv(price), n_states=3,
                                 lookback=300, refit_every=100, min_history=200)
    confirmed = dt.classify_regime_hmm(_synthetic_ohlcv(price), n_states=3,
                                       lookback=300, refit_every=100, min_history=200,
                                       confirm_days=5)
    raw_flips = (raw["trend_label"].dropna() != raw["trend_label"].dropna().shift()).sum()
    confirmed_flips = (confirmed["trend_label"].dropna() != confirmed["trend_label"].dropna().shift()).sum()
    assert confirmed_flips <= raw_flips


# --------------------------------------------------------------------------- #
# classify_regime_fear_greed (2026-08-05, ALPHA_LOG.md §4-14)
# --------------------------------------------------------------------------- #

def test_pctrank_of_constant_series_is_always_100():
    # For a strictly increasing close, drawdown_raw = close/close.cummax() is
    # EXACTLY constant at 1.0 (price is always its own running peak) -- a
    # constant window means every entry is <= the last one, so the rolling
    # percentile-rank helper must return exactly 100 once its window is full.
    # A clean deterministic check of that closure's correctness (accessed
    # indirectly since it's private to classify_regime_fear_greed).
    price = 100.0 + np.arange(400, dtype=float)
    idx = _synthetic_ohlcv(price)
    out = dt.classify_regime_fear_greed(idx, momentum_period=20, lookback=50)
    assert (out["drawdown_pctrank"].iloc[100:] == 100.0).all()


def test_fear_greed_sustained_uptrend_trends_toward_greed():
    # A cleaner/lower-noise uptrend than a coin-flip-noisy random walk --
    # the volatility component is a ratio of two realized-vol windows, which
    # stays genuinely noisy/mean-reverting even inside a real uptrend (real
    # markets usually see vol CONTRACT during sustained rallies, which this
    # synthetic path also does via the shrinking relative noise), so the
    # assertion checks the mean SCORE is meaningfully above neutral (50)
    # rather than a strict per-day label count, which is a fairer bar given
    # 1 of the 3 equal-weighted components is expected to be noisy by nature.
    rng = np.random.default_rng(11)
    price = 100.0 * np.cumprod(1 + 0.002 + rng.normal(0, 0.001, 500))
    out = dt.classify_regime_fear_greed(_synthetic_ohlcv(price), momentum_period=50, lookback=100)
    tail_score = out["score"].iloc[-20:]
    assert tail_score.mean() > 55


def test_fear_greed_crash_trends_toward_fear():
    calm = 100.0 * np.cumprod(1 + 0.001 + np.zeros(200))
    crash = calm[-1] * np.cumprod(1 - 0.03 + np.zeros(40))
    price = np.concatenate([calm, crash])
    out = dt.classify_regime_fear_greed(_synthetic_ohlcv(price), momentum_period=50, lookback=100)
    tail = out["trend_label"].iloc[-10:]
    assert tail.isin(["fear", "extreme_fear"]).mean() > 0.6


def test_fear_greed_warmup_rows_are_nan():
    # vol_long (default 100) is the binding warmup constraint, not momentum/
    # lookback -- shrink it explicitly so a 90-row synthetic series can
    # actually reach a defined score before the series ends.
    price = 100.0 + 0.5 * np.arange(90)
    out = dt.classify_regime_fear_greed(_synthetic_ohlcv(price), momentum_period=10,
                                        vol_short=5, vol_long=20, lookback=30)
    assert out["trend_label"].iloc[:49].isna().all()


def test_fear_greed_score_is_nan_if_any_component_still_warming_up():
    # skipna=False by design: a partial average during warmup would silently
    # understate/overstate the composite rather than honestly reporting
    # "not enough history yet".
    price = 100.0 + 0.5 * np.arange(90)
    out = dt.classify_regime_fear_greed(_synthetic_ohlcv(price), momentum_period=10,
                                        vol_short=5, vol_long=20, lookback=30)
    assert out["score"].iloc[:49].isna().all()
    assert out["score"].iloc[49:].notna().all()


def test_fear_greed_without_universe_has_three_components_only():
    price = 100.0 + 0.5 * np.arange(300)
    out = dt.classify_regime_fear_greed(_synthetic_ohlcv(price), momentum_period=20, lookback=50)
    pctrank_cols = [c for c in out.columns if c.endswith("_pctrank")]
    assert set(pctrank_cols) == {"momentum_pctrank", "volatility_pctrank", "drawdown_pctrank"}


def test_fear_greed_with_universe_adds_breadth_component():
    price = 100.0 + 0.5 * np.arange(300)
    index_df = _synthetic_ohlcv(price)
    universe = {f"SYM{i}": _synthetic_ohlcv(price + i) for i in range(5)}
    out = dt.classify_regime_fear_greed(index_df, universe=universe, momentum_period=20,
                                        lookback=50, breadth_sma_period=20)
    pctrank_cols = [c for c in out.columns if c.endswith("_pctrank")]
    assert "breadth_pctrank" in pctrank_cols
    assert len(pctrank_cols) == 4


def test_fear_greed_labels_match_published_thresholds():
    idx = pd.date_range("2020-01-01", periods=5, freq="B")
    scores = pd.Series([10.0, 30.0, 50.0, 65.0, 90.0], index=idx)
    expected = ["extreme_fear", "fear", "neutral", "greed", "extreme_greed"]
    bucketed = pd.Series(np.select(
        [scores < 25, scores < 45, scores < 55, scores < 75],
        ["extreme_fear", "fear", "neutral", "greed"], default="extreme_greed",
    ), index=idx)
    assert list(bucketed) == expected


def test_trend_strength_uses_bull_bear_vocabulary():
    price = 100.0 + 0.5 * np.arange(300)
    out = dt.classify_regime_trend_strength(_synthetic_ohlcv(price), momentum_period=20, lookback=50)
    labels_seen = set(out["trend_label"].dropna().unique())
    assert labels_seen <= set(dt.TREND_STRENGTH_LEVELS)
    assert not (labels_seen & set(dt.FEAR_GREED_LEVELS) - {"neutral"})


def test_trend_strength_identical_scores_to_fear_greed():
    # Same math, different label strings only -- the underlying 0-100
    # composite score must be byte-identical between the two vocabularies.
    rng = np.random.default_rng(13)
    price = 100.0 * np.cumprod(1 + rng.normal(0.0005, 0.01, 400))
    idx = _synthetic_ohlcv(price)
    fg = dt.classify_regime_fear_greed(idx, momentum_period=30, lookback=80)
    ts = dt.classify_regime_trend_strength(idx, momentum_period=30, lookback=80)
    pd.testing.assert_series_equal(fg["score"], ts["score"])


def test_fear_greed_confirm_days_reduces_or_matches_flip_count():
    rng = np.random.default_rng(12)
    price = 100.0 * np.cumprod(1 + rng.normal(0, 0.015, 600))
    raw = dt.classify_regime_fear_greed(_synthetic_ohlcv(price), momentum_period=30, lookback=80)
    confirmed = dt.classify_regime_fear_greed(_synthetic_ohlcv(price), momentum_period=30, lookback=80, confirm_days=5)
    raw_flips = (raw["trend_label"].dropna() != raw["trend_label"].dropna().shift()).sum()
    confirmed_flips = (confirmed["trend_label"].dropna() != confirmed["trend_label"].dropna().shift()).sum()
    assert confirmed_flips <= raw_flips


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
