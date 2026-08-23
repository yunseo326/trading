"""
test_strategies.py — schema, no-lookahead, and stop-floor checks for strategies.py.

P2 acceptance criterion (CLAUDE.md §10): "각 전략이 표준 프레임에서 시그널 생성, 룩어헤드 없음."
No-lookahead is checked structurally: truncating the input to bar t and recomputing
must reproduce the same signal at bar t as computing on the full series once, for
every t. If a strategy peeked at t+1..end, truncation would change bar t's output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import strategies as strat

STOP_FLOOR_PCT = strat.STOP_FLOOR_PCT


def _synthetic_ohlcv(n=790, seed=0) -> pd.DataFrame:
    """Long/rich enough (790 bars) to exercise every SINGLE_NAME strategy at
    least once, including the longest lookbacks in the swing-strategy rounds
    (S2 needs a 150-day trend template, S4 a 200-day SMA, S6/S15 a 252-day
    high/low). Segments, in order: (0-99) flat/choppy warmup, (100-139) mild
    lead-in uptrend, (140-164) a steep 'pole' (+55% in 25 days, for S5's
    20-day-return>=30% pole detector), (165-199) a shallow ~15% 'flag'
    pullback, (200) an explicit gap-up-and-continue day (+8% gap, further
    intraday rally, volume spike — for S1), (201-230) a tight low-volatility
    consolidation (for S2's ATR% contraction), (231-260) a volume-confirmed
    breakout, (261-319) a choppy grind with a sine overlay (mean-reversion
    dips for C1/S4), (320-339) a breakout to a fresh multi-year high with a
    volume spike (for S6), (340-399) a flat 'dormancy' patch within +/-3%
    (for S12's neglect precondition), (400) an explicit +12%/4x-volume
    catalyst gap (S12), (401-449) a further rally building 63-day trailing
    momentum past +30% (S9's momentum screen), with bar 435's intraday low
    forced down to pierce its own 20-EMA while the close still recovers
    above it and above the prior close (S9's pullback-bounce trigger — EMA
    depends only on closes, so lowering just the low doesn't disturb
    anything else), (450-579) a sharp ~75% decline back toward the 252-day
    trailing low with RSI(14) deeply oversold (S15's blended 52-week-low +
    RSI<30 entry), (580-654) a fast throwaway inverse-H&S shape whose only
    job is to complete and fire, flushing S20's 5-point pivot state machine
    back to a known-fresh state regardless of what the choppy bars before it
    left it in, (655-789) the real, deliberately-shaped inverse head &
    shoulders (left shoulder trough ~-15%, neckline peak1 ~-5%, head trough
    ~-30%(deeper than the shoulders), neckline peak2 back to ~-5%, right
    shoulder trough ~-16%(within tolerance of the left shoulder), then a
    rally that breaks back above the neckline — for S20). Appended purely
    at the end: every strategy's indicators are backward-looking, so this
    cannot change any earlier bar's computed values."""
    idx = pd.date_range("2022-01-03", periods=n, freq="B")
    # Inject 3 synthetic market-holiday gaps (S18's pre-holiday-effect trigger
    # needs a next-day calendar gap wider than a normal weekend) by pushing
    # every date from these positions onward forward by 1 extra day each —
    # this only relabels dates, all price/volume arrays below stay purely
    # position-indexed and are unaffected. Positions chosen away from the
    # other engineered event bars (200, 235, 330, 400, 435).
    extra_days = np.zeros(n, dtype="int64")
    for holiday_pos in (60, 250, 470):
        extra_days[holiday_pos:] += 1
    idx = idx + pd.to_timedelta(extra_days, unit="D")
    rng = np.random.default_rng(seed)
    close = np.zeros(n)
    close[0] = 100.0
    for i in range(1, 100):
        close[i] = close[i - 1] * (1 + rng.normal(0, 0.01))
    for i in range(100, 140):
        t = (i - 100) / 39
        close[i] = close[99] * (1 + 0.30 * t) + rng.normal(0, 0.3)
    pole_start = close[139]
    for i in range(140, 165):
        t = (i - 140) / 24
        close[i] = pole_start * (1 + 0.55 * t) + rng.normal(0, 0.3)
    peak = close[164]
    for i in range(165, 200):
        t = (i - 165) / 34
        close[i] = peak * (1 - 0.15 * t) + rng.normal(0, 0.2)
    pre_gap = close[199]
    open_ = close.copy()
    open_[1:] = close[:-1] + rng.normal(0, 0.2, n - 1)
    open_[200] = pre_gap * 1.08
    close[200] = open_[200] * 1.03
    for i in range(201, 231):
        close[i] = close[200] * (1 + rng.normal(0, 0.003))
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(231, 261):
        t = (i - 231) / 29
        close[i] = close[230] * (1 + 0.25 * t) + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(261, 320):
        t = i - 261
        osc = 6 * np.sin(t / 6)
        close[i] = close[260] * (1 + 0.08 * (t / 59)) + osc + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(320, 340):
        t = (i - 320) / 19
        close[i] = close[319] * (1 + 0.20 * t) + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    dorm_level = close[339]
    for i in range(340, 400):
        close[i] = dorm_level * (1 + rng.normal(0, 0.008))
        open_[i] = close[i - 1] + rng.normal(0, 0.05)
    pre_ep = close[399]
    open_[400] = pre_ep * 1.12
    close[400] = open_[400] * 1.02
    for i in range(401, 450):
        t = (i - 401) / 48
        close[i] = close[400] * (1 + 0.45 * t) + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(450, 580):
        t = (i - 450) / 129
        close[i] = close[449] * (1 - 0.75 * t) + rng.normal(0, 2.0)
        open_[i] = close[i - 1] + rng.normal(0, 1.0)
    # inverse head & shoulders (S20). S20's pivot state machine is a single
    # continuous run over the WHOLE series, so whatever state the choppy
    # segments before bar 580 happen to leave it in would otherwise misalign
    # this section's carefully-shaped pivots. A fast "flush" pattern (580-654)
    # is shaped to complete and fire a throwaway entry regardless of the
    # incoming state, guaranteeing the state machine is freshly reset to 0
    # before the real, deliberately-shaped pattern (655-789) begins: left
    # shoulder -> neckline1 -> deeper head -> neckline2 -> right shoulder
    # (within tolerance of the left shoulder) -> breakout above the neckline.
    hs_base = close[579]
    for i in range(580, 595):
        t = (i - 580) / 14
        close[i] = hs_base * (1 - 0.15 * t) + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(595, 605):
        t = (i - 595) / 9
        close[i] = close[594] + (hs_base * 0.95 - close[594]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(605, 620):
        t = (i - 605) / 14
        close[i] = close[604] + (hs_base * 0.65 - close[604]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(620, 630):
        t = (i - 620) / 9
        close[i] = close[619] + (hs_base * 0.95 - close[619]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(630, 645):
        t = (i - 630) / 14
        close[i] = close[629] + (hs_base * 0.84 - close[629]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(645, 655):
        t = (i - 645) / 9
        close[i] = close[644] + (hs_base * 1.10 - close[644]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    real_base = close[654]
    for i in range(655, 680):
        t = (i - 655) / 24
        close[i] = real_base + (real_base * 0.85 - real_base) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(680, 700):
        t = (i - 680) / 19
        close[i] = close[679] + (real_base * 0.95 - close[679]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(700, 725):
        t = (i - 700) / 24
        close[i] = close[699] + (real_base * 0.70 - close[699]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(725, 745):
        t = (i - 725) / 19
        close[i] = close[724] + (real_base * 0.95 - close[724]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(745, 770):
        t = (i - 745) / 24
        close[i] = close[744] + (real_base * 0.84 - close[744]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    for i in range(770, n):
        t = (i - 770) / (n - 771)
        close[i] = close[769] + (real_base * 1.05 - close[769]) * t + rng.normal(0, 0.3)
        open_[i] = close[i - 1] + rng.normal(0, 0.1)
    close = np.maximum(close, 1.0)
    high = np.maximum(close, open_) + rng.uniform(0.2, 1.0, n)
    low = np.minimum(close, open_) - rng.uniform(0.2, 1.0, n)
    low[200] = open_[200] * 0.995   # gap day: close near the high
    high[200] = close[200] * 1.005
    low[400] = open_[400] * 0.995   # episodic pivot gap day: close near the high
    high[400] = close[400] * 1.01
    volume = rng.uniform(1e6, 2e6, n)
    volume[200] = 8e6   # S1 volume spike
    volume[235] = 6e6   # S2 breakout volume confirmation
    volume[330] = 6e6   # S6 fresh-high volume confirmation
    volume[400] = 9e6   # S12 episodic pivot volume spike
    df0 = pd.DataFrame({"open": open_, "high": high, "low": low,
                        "close": close, "volume": volume}, index=idx)

    ema20 = df0["close"].ewm(span=20, adjust=False).mean()
    touch_bar = 435
    df0.iloc[touch_bar, df0.columns.get_loc("low")] = min(
        df0["low"].iloc[touch_bar], ema20.iloc[touch_bar] - 1.0
    )
    return df0


def _synthetic_panel(n=160, seed=1) -> pd.DataFrame:
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "AAA": np.linspace(100, 180, n) + rng.normal(0, 1, n),
        "BBB": np.linspace(100, 110, n) + rng.normal(0, 1, n),
        "CCC": 100 + 3 * np.sin(np.linspace(0, 10 * np.pi, n)),
        "DDD": np.linspace(100, 60, n) + rng.normal(0, 1, n),
    }, index=idx)


# --------------------------------------------------------------------------- #
# S19_double_bottom_breakout: pattern-specific behavior (ALPHA_LOG.md §6-1)
# --------------------------------------------------------------------------- #

def _double_bottom_price(seed_gap_ok=True):
    def seg(a, b, n):
        return np.linspace(a, b, n, endpoint=False)
    return np.concatenate([
        seg(100, 80, 40),   # decline to trough1 (~80)
        seg(80, 92, 30),    # rally to the neckline peak (~92)
        seg(92, 81, 30),    # decline to trough2 (~81, within tolerance of trough1)
        seg(81, 95, 30),    # rally that breaks back above the neckline
        np.full(20, 95.0),
    ])


def _ohlcv_from_price(price) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=len(price), freq="B")
    return pd.DataFrame({"open": price, "high": price + 0.2, "low": price - 0.2,
                         "close": price, "volume": 1_000_000}, index=idx)


def test_double_bottom_breakout_fires_exactly_once_on_clean_pattern():
    df = _ohlcv_from_price(_double_bottom_price())
    sig = strat.double_bottom_breakout(df, pivot_order=8, bottom_tolerance_pct=0.05,
                                       min_peak_pct=0.03, min_gap_days=10, max_gap_days=100)
    entries = sig[sig["entry"] == 1]
    assert len(entries) == 1
    entry_date = entries.index[0]
    # entry must occur strictly after the neckline (~92) rally begins, and the
    # stop must sit near the lower of the two troughs (~80), not some
    # arbitrary/close-adjacent level.
    assert df.loc[entry_date, "close"] > 90
    assert 78 <= entries["stop_price"].iloc[0] <= 82


def test_double_bottom_breakout_no_entry_on_pure_uptrend():
    price = 100.0 + 0.5 * np.arange(260)
    df = _ohlcv_from_price(price)
    sig = strat.double_bottom_breakout(df)
    assert sig["entry"].sum() == 0


def test_double_bottom_breakout_rejects_second_trough_outside_tolerance():
    # Same shape as the clean pattern, but the second trough is 15% below the
    # first (well outside a 3% tolerance) -> should not register as a match.
    def seg(a, b, n):
        return np.linspace(a, b, n, endpoint=False)
    price = np.concatenate([
        seg(100, 80, 40), seg(80, 92, 30), seg(92, 68, 30), seg(68, 95, 30), np.full(20, 95.0),
    ])
    df = _ohlcv_from_price(price)
    sig = strat.double_bottom_breakout(df, pivot_order=8, bottom_tolerance_pct=0.03,
                                       min_peak_pct=0.03, min_gap_days=10, max_gap_days=100)
    assert sig["entry"].sum() == 0


# --------------------------------------------------------------------------- #
# S20_inverse_head_and_shoulders: pattern-specific behavior (2026-07-24)
# --------------------------------------------------------------------------- #

def _inverse_hs_price():
    def seg(a, b, n):
        return np.linspace(a, b, n, endpoint=False)
    return np.concatenate([
        seg(100, 85, 40),   # left shoulder decline (~85)
        seg(85, 95, 30),    # rally to neckline peak1 (~95)
        seg(95, 65, 40),    # head decline (~65, much deeper than the shoulders)
        seg(65, 95, 30),    # rally to neckline peak2 (~95)
        seg(95, 84, 40),    # right shoulder decline (~84, close to the left shoulder)
        seg(84, 100, 30),   # breakout rally past the neckline
        np.full(20, 100.0),
    ])


def test_inverse_hs_fires_exactly_once_on_clean_pattern():
    df = _ohlcv_from_price(_inverse_hs_price())
    sig = strat.inverse_head_and_shoulders_breakout(
        df, pivot_order=8, shoulder_tolerance_pct=0.05, head_depth_pct=0.05,
        min_peak_pct=0.03, min_gap_days=10, max_gap_days=200)
    entries = sig[sig["entry"] == 1]
    assert len(entries) == 1
    entry_date = entries.index[0]
    assert df.loc[entry_date, "close"] > 93  # only after breaking the ~95 neckline
    assert 82 <= entries["stop_price"].iloc[0] <= 86  # near the right shoulder low


def test_inverse_hs_no_entry_on_pure_uptrend():
    price = 100.0 + 0.5 * np.arange(300)
    df = _ohlcv_from_price(price)
    sig = strat.inverse_head_and_shoulders_breakout(df)
    assert sig["entry"].sum() == 0


def test_inverse_hs_rejects_head_not_deep_enough():
    # Same shape as the clean pattern, but the "head" only dips a little below
    # the shoulders (well inside head_depth_pct) -> not a valid H&S, no entry.
    def seg(a, b, n):
        return np.linspace(a, b, n, endpoint=False)
    price = np.concatenate([
        seg(100, 85, 40), seg(85, 95, 30), seg(95, 83, 40),  # head barely below shoulder (~83 vs ~85)
        seg(83, 95, 30), seg(95, 84, 40), seg(84, 100, 30), np.full(20, 100.0),
    ])
    df = _ohlcv_from_price(price)
    sig = strat.inverse_head_and_shoulders_breakout(
        df, pivot_order=8, shoulder_tolerance_pct=0.05, head_depth_pct=0.05,
        min_peak_pct=0.03, min_gap_days=10, max_gap_days=200)
    assert sig["entry"].sum() == 0


def test_inverse_hs_rejects_shoulders_outside_tolerance():
    # Same shape as the clean pattern, but the right shoulder is 20% below the
    # left shoulder (well outside a 5% tolerance) -> not a valid H&S.
    def seg(a, b, n):
        return np.linspace(a, b, n, endpoint=False)
    price = np.concatenate([
        seg(100, 85, 40), seg(85, 95, 30), seg(95, 65, 40), seg(65, 95, 30),
        seg(95, 68, 40),  # right shoulder much lower than the left shoulder (~68 vs ~85)
        seg(68, 100, 30), np.full(20, 100.0),
    ])
    df = _ohlcv_from_price(price)
    sig = strat.inverse_head_and_shoulders_breakout(
        df, pivot_order=8, shoulder_tolerance_pct=0.05, head_depth_pct=0.05,
        min_peak_pct=0.03, min_gap_days=10, max_gap_days=200)
    assert sig["entry"].sum() == 0


# --------------------------------------------------------------------------- #
# Schema: every single-name strategy returns entry/stop_price aligned to input
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name,fn", strat.SINGLE_NAME.items())
def test_single_name_schema(name, fn):
    df = _synthetic_ohlcv()
    sig = fn(df)
    # `exit_signal` (engine.py, 2026-08-04) is an optional bespoke-exit
    # column a strategy may add on top of the base entry/stop_price schema
    # (S21/S22) — every other strategy still emits exactly the base two.
    assert list(sig.columns)[:2] == ["entry", "stop_price"]
    assert set(sig.columns) - {"entry", "stop_price"} <= {"exit_signal"}
    if "exit_signal" in sig.columns:
        assert sig["exit_signal"].isin([True, False]).all()
    assert sig.index.equals(df.index)
    assert sig["entry"].isin([0, 1]).all()
    assert sig.loc[sig["entry"] == 0, "stop_price"].isna().all()
    assert sig.loc[sig["entry"] == 1, "stop_price"].notna().all()
    # At least one entry across a 160-bar trend+reversion synthetic series,
    # otherwise the test fixture isn't exercising the strategy at all.
    assert sig["entry"].sum() > 0, f"{name} produced zero entries on the fixture"


@pytest.mark.parametrize("name,fn", strat.CROSS_SECTIONAL.items())
def test_cross_sectional_schema(name, fn):
    panel = _synthetic_panel()
    w = fn(panel)
    assert w.index.equals(panel.index)
    assert list(w.columns) == list(panel.columns)
    assert (w.sum(axis=1) <= 1.0 + 1e-9).all()
    assert (w >= 0).all().all()


# --------------------------------------------------------------------------- #
# Stop floor: every generated stop must be at least STOP_FLOOR_PCT away
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name,fn", strat.SINGLE_NAME.items())
def test_stop_floor_respected(name, fn):
    df = _synthetic_ohlcv()
    sig = fn(df)
    entries = sig[sig["entry"] == 1]
    close_at_entry = df.loc[entries.index, "close"]
    dist_pct = (close_at_entry - entries["stop_price"]) / close_at_entry
    assert (dist_pct >= STOP_FLOOR_PCT - 1e-9).all(), (
        f"{name}: stop distance below floor: min={dist_pct.min():.4f}"
    )


# --------------------------------------------------------------------------- #
# No lookahead: truncate-and-recompute must reproduce each bar's signal
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name,fn", strat.SINGLE_NAME.items())
def test_single_name_no_lookahead(name, fn):
    df = _synthetic_ohlcv()
    full = fn(df)
    # Sample cut points spanning the fixture, including where the swing
    # strategies' signals cluster (200/235/260/330) — not just the early bars.
    for t in [60, 90, 120, 150, 200, 210, 235, 260, 300, 330, 400, 435, 440,
             470, 500, 540, len(df) - 1]:
        truncated = fn(df.iloc[:t + 1])
        last = truncated.iloc[-1]
        ref = full.iloc[t]
        assert last["entry"] == ref["entry"], f"{name} @ t={t}: entry differs under truncation"
        if ref["entry"] == 1:
            assert np.isclose(last["stop_price"], ref["stop_price"]), (
                f"{name} @ t={t}: stop_price differs under truncation"
            )


@pytest.mark.parametrize("name,fn", strat.CROSS_SECTIONAL.items())
def test_cross_sectional_no_lookahead(name, fn):
    panel = _synthetic_panel()
    full = fn(panel)
    for t in [60, 100, 140, len(panel) - 1]:
        truncated = fn(panel.iloc[:t + 1])
        pd.testing.assert_series_equal(
            truncated.iloc[-1], full.iloc[t], check_names=False,
            obj=f"{name} @ t={t}",
        )


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
