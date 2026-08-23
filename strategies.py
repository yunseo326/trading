"""
strategies.py — strategy signal generators.

Two interfaces (the engine dispatches on which one a strategy declares):

1) SINGLE-NAME  ->  signals(df) -> DataFrame[index=dates] with:
       entry       : 1 to open a long on this bar (0 = no action)
       stop_price  : initial stop for that entry (NaN when entry==0)
   Target is derived by the engine from R:R (3:1) and sizing is applied by the
   engine's sizing overlay. Long-only for cash equities (extend to short later).

2) CROSS-SECTIONAL  ->  weights(panel) -> DataFrame[index=dates, cols=symbols]
       target portfolio weights per rebalance date (rows sum to <=1).

No lookahead: signals at t use only info up to t; the engine fills at t+1 open.

STOP_FLOOR_PCT / ATR_MULT set the default stop distance (close - max(ATR_MULT*ATR,
STOP_FLOOR_PCT*close)). 2026-07-20부터 이 둘은 고정값이 아니라 실험 그리드의
기본값일 뿐이다 (CLAUDE.md §3-3) — 모든 21개 SINGLE_NAME 전략이 `_atr_stop_long`을
호출 시점에 이 모듈 전역값을 읽으므로, 21개 함수 시그니처를 손대지 않고
`stop_width_override(...)` 컨텍스트 매니저로 감싸서 스탑폭을 sweep한다. R:R은
이미 `engine.backtest_single_name(..., rr=...)` 파라미터로 노출되어 있어 별도
훅이 필요 없다. "더 좋은 기회로 교체" 청산 규칙은 `engine.backtest_single_name(
..., replace_with_better=True)`에 구현되어 있다(엔진이 신호 스트림을 다시 보고
판단하므로 여기 신호생성기에는 로직이 없다).
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd

import indicators as ind

STOP_FLOOR_PCT = 0.025
ATR_MULT = 2.5


def _atr_stop_long(df: pd.DataFrame, atr_series: pd.Series) -> pd.Series:
    """Long stop = close - max(ATR_MULT*ATR, STOP_FLOOR_PCT*close)."""
    dist = np.maximum(ATR_MULT * atr_series, STOP_FLOOR_PCT * df["close"])
    return df["close"] - dist


@contextmanager
def stop_width_override(atr_mult: float | None = None, stop_floor_pct: float | None = None):
    """스탑폭 sweep 헬퍼 (CLAUDE.md §3-3). 사용 중인 모듈 전역
    ATR_MULT/STOP_FLOOR_PCT를 임시로 바꿔 이 with 블록 안에서 호출되는 모든
    SINGLE_NAME 전략 함수가 새 스탑폭으로 stop_price를 계산하게 하고, 블록을
    빠져나올 때(예외 발생 포함) 원래 값으로 복원한다. None인 인자는 그대로 둔다.

        with strategies.stop_width_override(atr_mult=1.5, stop_floor_pct=0.015):
            sig = strategies.SINGLE_NAME["A1_volatility_breakout"](df)
    """
    global ATR_MULT, STOP_FLOOR_PCT
    prev_atr_mult, prev_stop_floor = ATR_MULT, STOP_FLOOR_PCT
    try:
        if atr_mult is not None:
            ATR_MULT = atr_mult
        if stop_floor_pct is not None:
            STOP_FLOOR_PCT = stop_floor_pct
        yield
    finally:
        ATR_MULT, STOP_FLOOR_PCT = prev_atr_mult, prev_stop_floor


def _blank(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"entry": 0, "stop_price": np.nan}, index=df.index)


# --------------------------------------------------------------------------- #
# Group A — surge-capture engines (primary)
# --------------------------------------------------------------------------- #

def volatility_breakout(df: pd.DataFrame, period: int = 20, atr_period: int = 14) -> pd.DataFrame:
    """A1: long when close breaks above the prior `period`-bar high (Donchian)."""
    dc = ind.donchian_channels(df, period)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    entry = (df["close"] > dc["upper"]) & dc["upper"].notna()
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def timeseries_momentum(df: pd.DataFrame, mom_period: int = 90, ma_period: int = 50,
                        atr_period: int = 14) -> pd.DataFrame:
    """A2: long when momentum>0 AND price above its MA (trend filter). Entry on
    the bar the condition first turns true (crosses up), to avoid re-entering
    every bar of the trend."""
    m = ind.momentum(df, mom_period)
    ma = df["close"].rolling(ma_period).mean()
    a = ind.atr(df, atr_period)
    cond = (m > 0) & (df["close"] > ma)
    entry = cond & ~cond.shift(1, fill_value=False)  # rising edge only
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def cross_sectional_momentum(panel: pd.DataFrame, lookback: int = 90, top_n: int = 5,
                             rebalance: int = 20) -> pd.DataFrame:
    """A3: every `rebalance` bars, rank the universe by trailing `lookback`
    return and hold an equal-weight basket of the top_n. Panel = close prices
    (dates x symbols). Returns target weights (dates x symbols)."""
    rets = panel.pct_change(lookback)
    weights = pd.DataFrame(0.0, index=panel.index, columns=panel.columns)
    rebal_dates = panel.index[lookback::rebalance]
    for dt in rebal_dates:
        row = rets.loc[dt].dropna()
        if row.empty:
            continue
        winners = row.nlargest(min(top_n, len(row))).index
        weights.loc[dt:, :] = 0.0
        weights.loc[dt:, winners] = 1.0 / len(winners)
    return weights


# --------------------------------------------------------------------------- #
# Group C — control / contrast
# --------------------------------------------------------------------------- #

def mean_reversion(df: pd.DataFrame, rsi_period: int = 14, oversold: float = 30,
                   atr_period: int = 14) -> pd.DataFrame:
    """C1: long on oversold (RSI crosses below `oversold`). Stronger in large
    caps / indices than in trending crypto — that contrast is the point."""
    r = ind.rsi(df, rsi_period)
    a = ind.atr(df, atr_period)
    entry = (r < oversold) & ~(r.shift(1) < oversold)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def support_resistance(df: pd.DataFrame, period: int = 20, tol: float = 0.01,
                       atr_period: int = 14) -> pd.DataFrame:
    """C2: long on a bounce off recent support — close within `tol` of the
    prior `period`-bar low, and today's close > today's open (turning up)."""
    prior_low = df["low"].rolling(period).min().shift(1)
    a = ind.atr(df, atr_period)
    near_support = (df["close"] <= prior_low * (1 + tol)) & (df["close"] >= prior_low)
    turning_up = df["close"] > df["open"]
    entry = near_support & turning_up
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    # stop just below support, floored
    stop = np.minimum(prior_low * (1 - tol), df["close"] * (1 - STOP_FLOOR_PCT))
    sig.loc[entry, "stop_price"] = stop[entry]
    return sig


def low_volatility(panel: pd.DataFrame, vol_period: int = 20, bottom_n: int = 5,
                   rebalance: int = 20) -> pd.DataFrame:
    """C3: cross-sectional low-vol factor tilt. Hold the `bottom_n` lowest
    realized-vol names, rebalanced periodically. Panel = close prices."""
    logret = np.log(panel / panel.shift(1))
    vol = logret.rolling(vol_period).std(ddof=0)
    weights = pd.DataFrame(0.0, index=panel.index, columns=panel.columns)
    rebal_dates = panel.index[vol_period::rebalance]
    for dt in rebal_dates:
        row = vol.loc[dt].dropna()
        if row.empty:
            continue
        picks = row.nsmallest(min(bottom_n, len(row))).index
        weights.loc[dt:, :] = 0.0
        weights.loc[dt:, picks] = 1.0 / len(picks)
    return weights


# --------------------------------------------------------------------------- #
# Group S — swing/momentum candidates (2026-07-19 round, TASKS.md 알파 확장)
# --------------------------------------------------------------------------- #
# Each uses the ORIGINAL source's standard/published parameters as the default
# — not tuned to this project's data (CLAUDE.md 보안 규칙: "외부에서 배운 전략도
# 반드시 우리 데이터로 검증한 뒤에만 신뢰한다" — tuning would defeat the point of
# that verification). All still route through _atr_stop_long (고정 규칙 #3: ATR
# 기반 동적 스탑, 최소 2.5% 바닥) even where the source's own stop convention
# differs — see QUESTIONS.md for what that adaptation changes about each
# strategy's original character.

def gap_and_go(df: pd.DataFrame, gap_threshold: float = 0.04, rvol_threshold: float = 2.0,
              close_position_threshold: float = 0.75, atr_period: int = 14) -> pd.DataFrame:
    """S1: gap-up + volume surge + strong (near-high) close -> next-day
    continuation. Thresholds are common retail swing-screener defaults (gap
    >=4%, RVOL >=2x, close in the top quartile of the day's range)."""
    prev_close = df["close"].shift(1)
    gap_pct = (df["open"] - prev_close) / prev_close
    rvol = ind.rvol(df, period=20)
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / rng
    a = ind.atr(df, atr_period)
    entry = (gap_pct >= gap_threshold) & (rvol >= rvol_threshold) & (close_position >= close_position_threshold)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def vcp_breakout(df: pd.DataFrame, trend_ma_fast: int = 50, trend_ma_slow: int = 150,
                 contraction_lookback: int = 20, pivot_period: int = 10,
                 vol_mult: float = 1.5, atr_period: int = 14) -> pd.DataFrame:
    """S2: Minervini-style Volatility Contraction Pattern. Trend template
    (close > 150-SMA, 50-SMA > 150-SMA) + ATR% lower than ~1 month ago
    (contraction) + breakout above the recent pivot high on >=1.5x average
    volume — standard VCP criteria from Minervini's published trend template."""
    sma_fast = df["close"].rolling(trend_ma_fast).mean()
    sma_slow = df["close"].rolling(trend_ma_slow).mean()
    uptrend = (df["close"] > sma_slow) & (sma_fast > sma_slow)
    atr_pct = ind.atr_pct(df, atr_period)
    contracting = atr_pct < atr_pct.shift(contraction_lookback)
    pivot_high = df["high"].rolling(pivot_period).max().shift(1)
    avg_vol = df["volume"].rolling(20).mean().shift(1)
    breakout = (df["close"] > pivot_high) & (df["volume"] >= vol_mult * avg_vol)
    entry = uptrend & contracting & breakout
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def darvas_box(df: pd.DataFrame, box_period: int = 20, atr_period: int = 14) -> pd.DataFrame:
    """S3: Darvas Box — buy on a close above the N-day box top (classic
    N=20 trading days, ~1 month). Stop uses the box bottom (Darvas's own
    rule) floored by the project's ATR/2.5% minimum — whichever is farther
    from price wins, same pattern as C2_support_resistance."""
    box_top = df["high"].rolling(box_period).max().shift(1)
    box_bottom = df["low"].rolling(box_period).min().shift(1)
    entry = df["close"] > box_top
    a = ind.atr(df, atr_period)
    atr_stop = _atr_stop_long(df, a)
    stop = np.minimum(box_bottom, atr_stop)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = stop[entry]
    return sig


def rsi2_reversion(df: pd.DataFrame, rsi_period: int = 2, oversold: float = 5,
                   trend_ma: int = 200, atr_period: int = 14) -> pd.DataFrame:
    """S4: Larry Connors RSI(2) mean reversion — RSI(2)<5 while price is
    above its 200-day SMA (long-term uptrend filter). Standard published
    thresholds (Connors & Alvarez, "Short Term Trading Strategies That
    Work"). NOTE: the original strategy's edge relies on a fast mean-
    reversion exit (RSI>70 or close>5-day MA) rather than this project's
    uniform ATR-stop/3:1-target exit — see QUESTIONS.md for that mismatch."""
    r = ind.rsi(df, rsi_period)
    sma = df["close"].rolling(trend_ma).mean()
    cond = (r < oversold) & (df["close"] > sma)
    entry = cond & ~cond.shift(1, fill_value=False)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def high_tight_flag(df: pd.DataFrame, pole_period: int = 20, pole_gain: float = 0.30,
                    flag_period: int = 10, max_pullback: float = 0.25,
                    atr_period: int = 14) -> pd.DataFrame:
    """S5: High Tight Flag — a sharp run-up ('pole': 20-day return >=+30% at
    some point in the recent window) followed by a shallow pullback ('flag':
    <=25% retracement from the peak over ~10 days) and a breakout above the
    flag high. Thresholds as specified in the user's own strategy brief."""
    pole_return = df["close"].pct_change(pole_period)
    had_pole = pole_return.rolling(pole_period + flag_period).max().shift(1) >= pole_gain
    recent_peak = df["high"].rolling(pole_period + flag_period).max()
    flag_low = df["low"].rolling(flag_period).min()
    pullback = (recent_peak - flag_low) / recent_peak
    tight_flag = pullback.shift(1) <= max_pullback
    flag_high = df["high"].rolling(flag_period).max().shift(1)
    breakout = df["close"] > flag_high
    entry = had_pole & tight_flag & breakout
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def new_high_momentum(df: pd.DataFrame, lookback: int = 252, rvol_threshold: float = 1.5,
                      atr_period: int = 14) -> pd.DataFrame:
    """S6: O'Neil/CANSLIM-style new-high momentum — a fresh 252-trading-day
    (52-week) high on >=1.5x average volume."""
    high_lb = df["high"].rolling(lookback).max().shift(1)
    new_high = df["close"] > high_lb
    rvol = ind.rvol(df, period=20)
    entry = new_high & (rvol >= rvol_threshold)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def ttm_squeeze(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0,
                kc_period: int = 20, kc_atr_mult: float = 1.5,
                atr_period: int = 14) -> pd.DataFrame:
    """S7: TTM Squeeze (John Carter) — buy on the first bar the squeeze
    (Bollinger Bands pulled entirely inside Keltner Channels, i.e. volatility
    compressed) releases, with positive AND rising momentum. Standard
    published settings (BB 20-period/2std, KC 20-period/1.5x ATR); momentum
    proxied as close minus its 20-SMA (direction/slope only, not the exact
    linear-regression histogram Carter's indicator plots)."""
    bb = ind.bollinger_bands(df, bb_period, bb_std)
    kc = ind.keltner_channels(df, kc_period, kc_atr_mult, atr_period)
    squeeze_on = (bb["upper"] < kc["upper"]) & (bb["lower"] > kc["lower"])
    release = squeeze_on.shift(1, fill_value=False) & ~squeeze_on
    mom = df["close"] - df["close"].rolling(bb_period).mean()
    rising_momentum = (mom > 0) & (mom > mom.shift(1))
    entry = release & rising_momentum
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def lw_volatility_breakout(df: pd.DataFrame, k: float = 0.5, atr_period: int = 14) -> pd.DataFrame:
    """S8: Larry Williams Volatility Breakout — target = today's open +
    k * yesterday's range; k=0.5 is the canonical default cited across
    quant-strategy write-ups (also widely used in Korean systematic-trading
    communities as '변동성 돌파'). Originally an intraday-fill strategy
    (buy the instant price crosses the target); adapted here to confirm the
    breakout at today's CLOSE so it fits this project's t-close-signal /
    t+1-open-fill convention — a timing adaptation, not a parameter tune,
    see QUESTIONS.md."""
    prev_range = (df["high"] - df["low"]).shift(1)
    target = df["open"] + k * prev_range
    a = ind.atr(df, atr_period)
    # entry condition alone is valid from bar 1 (unlike the other strategies'
    # longer natural lookbacks), so explicitly gate on ATR warmup — same
    # pattern volatility_breakout uses for its Donchian channel.
    entry = (df["close"] > target) & a.notna()
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def ema_pullback_continuation(df: pd.DataFrame, momentum_period: int = 63,
                              momentum_threshold: float = 0.30, ema_fast: int = 10,
                              ema_mid: int = 20, ema_slow: int = 50,
                              atr_period: int = 14) -> pd.DataFrame:
    """S9: Qullamaggie-style momentum-continuation pullback — strong recent
    momentum (~3-month/63-trading-day return >=30%, his own stated screen),
    EMAs stacked bullishly (10>20>50), price dips down to touch the 20-EMA
    then closes back above it (the 'buy the pullback in strength' entry)."""
    mom = df["close"].pct_change(momentum_period)
    e10 = df["close"].ewm(span=ema_fast, adjust=False).mean()
    e20 = df["close"].ewm(span=ema_mid, adjust=False).mean()
    e50 = df["close"].ewm(span=ema_slow, adjust=False).mean()
    stacked = (e10 > e20) & (e20 > e50)
    strong_momentum = mom.shift(1) >= momentum_threshold
    touched_20ema = df["low"] <= e20
    bounced = (df["close"] > e20) & (df["close"] > df["close"].shift(1))
    entry = strong_momentum & stacked & touched_20ema & bounced
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def turtle_soup_reversal(df: pd.DataFrame, lookback: int = 20, atr_period: int = 14) -> pd.DataFrame:
    """S10: Linda Raschke's Turtle Soup — price undercuts the prior N-day
    low intrabar but closes back above it (a failed breakdown / stop-hunt
    reversal — the mirror image of a Turtle-style breakout entry). Classic
    N=20 (Raschke & Connors, "Street Smarts"). Stop uses the reversal bar's
    own low (the natural invalidation point) floored by the project's
    ATR/2.5% minimum, same pattern as C2/S3."""
    prior_low = df["low"].rolling(lookback).min().shift(1)
    undercut = df["low"] < prior_low
    reclaim = df["close"] > prior_low
    entry = undercut & reclaim
    a = ind.atr(df, atr_period)
    atr_stop = _atr_stop_long(df, a)
    stop = np.minimum(df["low"], atr_stop)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = stop[entry]
    return sig


def golden_cross(df: pd.DataFrame, fast: int = 50, slow: int = 200,
                 atr_period: int = 14) -> pd.DataFrame:
    """S11: Golden Cross — 50-day SMA crosses above the 200-day SMA. The
    canonical fast/slow pair the pattern is named after; long-term trend
    signal, expected to trade rarely (published 66-year S&P500 backtests
    found only ~33 signals total)."""
    sma_fast = df["close"].rolling(fast).mean()
    sma_slow = df["close"].rolling(slow).mean()
    cond = sma_fast > sma_slow
    entry = cond & ~cond.shift(1, fill_value=False)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def episodic_pivot(df: pd.DataFrame, dormancy_period: int = 60, dormancy_max_move: float = 0.15,
                   gap_threshold: float = 0.10, rvol_threshold: float = 2.5,
                   atr_period: int = 14) -> pd.DataFrame:
    """S12: Episodic Pivot (Qullamaggie / Pradeep Bonde) — a stock that has
    been dormant (60-day return within +/-15%, the 'neglect' precondition)
    then gaps up >=10% on >=2.5x average volume (a catalyst re-rating).
    Distinct from S1_gap_and_go by REQUIRING prior dormancy and using a
    larger gap/volume bar — S1 has no dormancy precondition."""
    dormancy_return = df["close"].pct_change(dormancy_period)
    was_dormant = dormancy_return.shift(1).abs() <= dormancy_max_move
    prev_close = df["close"].shift(1)
    gap_pct = (df["open"] - prev_close) / prev_close
    rvol = ind.rvol(df, period=20)
    entry = was_dormant & (gap_pct >= gap_threshold) & (rvol >= rvol_threshold)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def nr7_breakout(df: pd.DataFrame, lookback: int = 7, atr_period: int = 14) -> pd.DataFrame:
    """S13: Toby Crabel's NR7 — after a narrowest-range-in-7-days bar, buy
    the very next bar's close breaking above that narrow-range bar's high
    (classic 'trade the day after NR7' entry, Crabel's Day Trading with
    Short Term Price Patterns)."""
    rng = df["high"] - df["low"]
    is_nr7 = rng <= rng.rolling(lookback).min()
    a = ind.atr(df, atr_period)
    # NR7's own lookback (7) is shorter than ATR's warmup (14) -> gate on ATR
    # validity explicitly, same pattern as volatility_breakout/lw_volatility_breakout.
    entry = (df["close"] > df["high"].shift(1)) & is_nr7.shift(1, fill_value=False) & a.notna()
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def adx_trend_breakout(df: pd.DataFrame, period: int = 14, adx_threshold: float = 25,
                       atr_period: int = 14) -> pd.DataFrame:
    """S14: Wilder's ADX/DMI trend-confirmed entry — +DI crosses above -DI
    while ADX>25 (confirmed trending market, Wilder's own published
    threshold from New Concepts in Technical Trading Systems)."""
    dmi = ind.adx(df, period)
    cond = (dmi["plus_di"] > dmi["minus_di"]) & (dmi["adx"] > adx_threshold)
    entry = cond & ~cond.shift(1, fill_value=False)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def week52_low_reversal(df: pd.DataFrame, lookback: int = 252, low_pct_threshold: float = 0.10,
                        rsi_period: int = 14, rsi_oversold: float = 30,
                        atr_period: int = 14) -> pd.DataFrame:
    """S15: 52-week-low mean reversion — price in the bottom 10% of its
    trailing 252-day range AND RSI(14)<30, a commonly cited blended entry
    (combining the range position with RSI reduces false oversold signals
    versus either alone)."""
    hi = df["high"].rolling(lookback).max()
    lo = df["low"].rolling(lookback).min()
    range_pct = (df["close"] - lo) / (hi - lo).replace(0, np.nan)
    near_low = range_pct <= low_pct_threshold
    r = ind.rsi(df, rsi_period)
    cond = near_low & (r < rsi_oversold)
    entry = cond & ~cond.shift(1, fill_value=False)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def turn_of_month(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    """S16: Turn-of-month seasonality — long ~5 calendar days before month-
    end (approximating the widely-cited "long the last ~4 + first ~3
    trading days of the month" anomaly — Quantpedia/QuantifiedStrategies).
    Uses only the calendar (df.index.day / days_in_month), never the price
    series, so it stays lookahead-safe under truncation — unlike a trading-
    day count, which would need the full month's data to know in advance."""
    day = df.index.day
    days_in_month = df.index.days_in_month
    entry = pd.Series(day == (days_in_month - 4), index=df.index)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def fibonacci_retracement_bounce(df: pd.DataFrame, swing_lookback: int = 50,
                                 fib_low: float = 0.382, fib_high: float = 0.618,
                                 atr_period: int = 14) -> pd.DataFrame:
    """S17: Fibonacci retracement bounce — after a trailing `swing_lookback`
    range, buy when price pulls into the 38.2%-61.8% retracement zone (the
    widely-traded 'golden pocket') and closes back above the 61.8% level
    ('golden ratio', the most-cited turning point) with a bullish (close>
    open) bar. Simplification: uses the rolling high/low of the window
    directly rather than confirming the high chronologically follows the
    low (i.e. that this really is an uptrend's pullback, not still-falling
    price) — a common mechanical-screener approximation, flagged in
    QUESTIONS.md."""
    swing_high = df["high"].rolling(swing_lookback).max()
    swing_low = df["low"].rolling(swing_lookback).min()
    rng = (swing_high - swing_low).replace(0, np.nan)
    level_618 = swing_high - fib_high * rng
    level_382 = swing_high - fib_low * rng
    in_zone = (df["low"] <= level_382) & (df["low"] >= level_618)
    bullish_close = df["close"] > df["open"]
    reclaim = df["close"] > level_618
    entry = in_zone & bullish_close & reclaim
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def pre_holiday_effect(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    """S18 (2026-07-20, 웹서치 발굴 — Quantpedia "Pre-Holiday Effect": 시장 휴장일
    직전 마지막 거래일 수익률이 평시 평균의 10배 이상이라는 캘린더 이상현상).

    휴장일을 하드코딩하지 않고 df.index 자체에서 추론한다: 다음 거래일까지의 실제 캘린더
    간격이 그 요일의 "정상" 주말 간격(월~목=1일, 금=최대 3일)을 초과하면 그 사이에 휴장일이
    낀 것으로 판단 — US federal holiday와 KR 공휴일이 서로 다른데도 시장별 휴일 리스트를
    따로 관리할 필요 없이 US/KR 양쪽에 동일 로직을 그대로 적용할 수 있다. 어느 날이
    휴장일인지는 가격에서 나온 정보가 아니라 공개된 달력 정보(사전에 알 수 있음)이므로
    룩어헤드가 아니다 — S16_turn_of_month의 `days_in_month` 사용과 동일한 논리.

    타이밍 보정: "마지막 거래일"(휴장일 직전 세션) 자체의 수익을 잡으려면 엔진의 t종가
    신호→t+1시가 체결 규칙상 신호를 그 전날에 놔야 한다(`shift(-1)`로 하루 당김) — 신호를
    "마지막 거래일" 그 날에 두면 체결이 휴장 다음날 시가가 돼 정작 잡으려는 세션을 놓친다.
    """
    idx_series = pd.Series(df.index, index=df.index)
    gap_days = (idx_series.shift(-1) - idx_series).dt.days
    dow = df.index.dayofweek  # Mon=0 ... Fri=4
    expected_gap = np.where(dow == 4, 3, 1)  # Friday tolerates up to a normal 3-day weekend
    is_last_session_before_holiday = (gap_days > expected_gap).fillna(False)
    entry = is_last_session_before_holiday.shift(-1, fill_value=False)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    return sig


def double_bottom_breakout(df: pd.DataFrame, pivot_order: int = 10, bottom_tolerance_pct: float = 0.03,
                           min_peak_pct: float = 0.03, min_gap_days: int = 10, max_gap_days: int = 120,
                           atr_period: int = 14) -> pd.DataFrame:
    """S19 (2026-07-22, 웹서치 발굴 — Double Bottom, QuantConnect/iQuant 등 다수 소스가
    표준으로 소개하는 pivot-point 기반 패턴 인식, SOURCES.md 참고). 순수 대응형(reactive):
    두 번째 저점이 실제로 확정되고 그 사이 고점("목선", neckline)을 종가가 실제로 돌파한
    날에만 진입 — 목선을 미리 예측하지 않는다.

    피벗 탐지는 룩어헤드 없이 인과적으로 계산한다: day t 시점에 "t-pivot_order일이
    피벗 저점/고점이었는지"를 판단하려면 그 앞뒤로 pivot_order일씩의 데이터가 필요한데,
    day t까지는 [t-2*pivot_order, t] 구간만 알 수 있으므로 그 구간의 최소/최대가
    정확히 t-pivot_order일에서 나왔는지만 확정할 수 있다(그 이후는 아직 모르는 미래).

    패턴 조건: 저점1 확정 -> 그 사이 고점(목선, 저점1 대비 min_peak_pct 이상 높음)
    확정 -> 저점2 확정(저점1과 bottom_tolerance_pct 이내로 비슷한 높이, 저점1로부터
    min_gap_days~max_gap_days 이내 간격) -> 그 이후 종가가 목선을 넘는 첫날 진입.
    스탑 = 두 저점 중 낮은 쪽(자연스러운 무효화 지점)과 ATR/STOP_FLOOR_PCT 하한 중
    더 넓은(먼) 쪽 — S10_turtle_soup_reversal과 동일 관례(스탑이 너무 타이트해지지
    않게 하한을 둠).
    """
    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    high = df["high"].to_numpy()

    window = 2 * pivot_order + 1
    if n < window:
        return _blank(df)

    roll_min = df["low"].rolling(window).min().to_numpy()
    roll_max = df["high"].rolling(window).max().to_numpy()
    low_shifted = df["low"].shift(pivot_order).to_numpy()
    high_shifted = df["high"].shift(pivot_order).to_numpy()
    is_pivot_low = low_shifted == roll_min
    is_pivot_high = high_shifted == roll_max

    entry = np.zeros(n, dtype=int)
    stop_price = np.full(n, np.nan)

    trough1_idx = trough1_price = None
    peak_price = None
    trough2_idx = trough2_price = None
    neckline = None
    awaiting_breakout = False

    for t in range(window - 1, n):
        pivot_date_idx = t - pivot_order
        if is_pivot_low[t]:
            p_price = low[pivot_date_idx]
            gap = pivot_date_idx - trough1_idx if trough1_idx is not None else None
            if (trough1_idx is not None and peak_price is not None and not awaiting_breakout
                    and gap is not None and min_gap_days <= gap <= max_gap_days
                    and abs(p_price - trough1_price) / trough1_price <= bottom_tolerance_pct
                    and (peak_price - min(trough1_price, p_price)) / min(trough1_price, p_price) >= min_peak_pct):
                trough2_idx, trough2_price = pivot_date_idx, p_price
                neckline = peak_price
                awaiting_breakout = True
            else:
                trough1_idx, trough1_price = pivot_date_idx, p_price
                peak_price = None
                awaiting_breakout = False
        if is_pivot_high[t] and trough1_idx is not None and not awaiting_breakout:
            p_price = high[pivot_date_idx]
            if peak_price is None or p_price > peak_price:
                peak_price = p_price

        if awaiting_breakout and t > trough2_idx and close[t] > neckline:
            entry[t] = 1
            stop_price[t] = min(trough1_price, trough2_price)
            trough1_idx = trough1_price = peak_price = trough2_idx = trough2_price = neckline = None
            awaiting_breakout = False

    a = ind.atr(df, atr_period)
    atr_stop = _atr_stop_long(df, a).to_numpy()
    entry_mask = entry == 1
    final_stop = np.where(entry_mask, np.minimum(stop_price, atr_stop), np.nan)

    sig = _blank(df)
    sig.loc[entry_mask, "entry"] = 1
    sig.loc[entry_mask, "stop_price"] = final_stop[entry_mask]
    return sig


def inverse_head_and_shoulders_breakout(df: pd.DataFrame, pivot_order: int = 10,
                                        shoulder_tolerance_pct: float = 0.05,
                                        head_depth_pct: float = 0.03, min_peak_pct: float = 0.02,
                                        min_gap_days: int = 15, max_gap_days: int = 180,
                                        atr_period: int = 14) -> pd.DataFrame:
    """S20 (2026-07-24, 웹서치 발굴 — Inverse Head & Shoulders, QuantConnect/QuantInsti 등
    다수 소스가 소개하는 5점 pivot 구조: 왼쪽어깨(저점1)-목선점1(고점1)-머리(더 낮은
    저점2)-목선점2(고점2)-오른쪽어깨(저점1과 비슷한 높이의 저점3), 이후 종가가 목선을
    돌파하면 진입. `double_bottom_breakout`(S19)의 2점(저점-저점) 구조를 5점으로 확장한
    것 — 피벗 탐지·인과성(룩어헤드 없음) 로직은 동일(SOURCES.md 참고), 상태머신만 확장.

    순수 대응형(reactive): 다섯 번째 피벗(오른쪽 어깨)까지 전부 확정되고 종가가 목선을
    실제로 돌파한 날에만 진입 — 목선 방향을 미리 예측하지 않는다.

    상태 전이(피벗 저점/고점이 새로 확정될 때마다):
      0(저점1 대기) -> 저점1 확정 -> 1(고점1 대기)
      1 -> 고점1이 저점1보다 min_peak_pct 이상 높으면 확정 -> 2(머리 대기)
      2 -> 새 저점이 저점1보다 head_depth_pct 이상 더 낮으면 머리로 확정 -> 3(고점2 대기)
           아니면(충분히 안 낮으면) 이 저점을 새 저점1로 놓고 처음부터 재시작(state=1)
      3 -> 고점2가 머리보다 min_peak_pct 이상 높으면 확정 -> 4(오른쪽어깨 대기)
      4 -> 새 저점이 (a) 머리보다 head_depth_pct 이상 높고 (b) 저점1과
           shoulder_tolerance_pct 이내로 비슷하고 (c) 저점1로부터 min~max_gap_days
           이내면 오른쪽어깨로 확정 -> 5(돌파 대기)
           아니면 이 저점을 새 저점1로 놓고 재시작(state=1)
      5 -> 종가가 목선(=min(고점1,고점2), 더블바텀과 동일하게 보수적으로 낮은 쪽 채택)을
           넘는 첫날 진입, 스탑=오른쪽어깨 저점(자연스러운 무효화 지점, ATR/STOP_FLOOR_PCT
           하한과 비교해 더 넓은 쪽 사용)
    """
    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    high = df["high"].to_numpy()

    window = 2 * pivot_order + 1
    if n < window:
        return _blank(df)

    roll_min = df["low"].rolling(window).min().to_numpy()
    roll_max = df["high"].rolling(window).max().to_numpy()
    low_shifted = df["low"].shift(pivot_order).to_numpy()
    high_shifted = df["high"].shift(pivot_order).to_numpy()
    is_pivot_low = low_shifted == roll_min
    is_pivot_high = high_shifted == roll_max

    entry = np.zeros(n, dtype=int)
    stop_price = np.full(n, np.nan)

    state = 0
    shoulder1_idx = shoulder1_price = None
    peak1_price = None
    head_price = None
    peak2_price = None
    shoulder2_idx = shoulder2_price = None
    neckline = None

    def reset_to_new_trough(idx, price):
        return idx, price, None, None, None, None, None, 1

    for t in range(window - 1, n):
        pivot_date_idx = t - pivot_order

        if is_pivot_low[t]:
            p_price = low[pivot_date_idx]
            if state == 0:
                shoulder1_idx, shoulder1_price = pivot_date_idx, p_price
                state = 1
            elif state == 2:  # awaiting head
                if p_price <= shoulder1_price * (1 - head_depth_pct):
                    head_price = p_price
                    state = 3
                else:
                    (shoulder1_idx, shoulder1_price, peak1_price, head_price,
                     peak2_price, shoulder2_price, _, state) = reset_to_new_trough(pivot_date_idx, p_price)
            elif state == 4:  # awaiting right shoulder
                gap = pivot_date_idx - shoulder1_idx
                if (p_price >= head_price * (1 + head_depth_pct)
                        and abs(p_price - shoulder1_price) / shoulder1_price <= shoulder_tolerance_pct
                        and min_gap_days <= gap <= max_gap_days):
                    shoulder2_idx, shoulder2_price = pivot_date_idx, p_price
                    neckline = min(peak1_price, peak2_price)
                    state = 5
                else:
                    (shoulder1_idx, shoulder1_price, peak1_price, head_price,
                     peak2_price, shoulder2_price, _, state) = reset_to_new_trough(pivot_date_idx, p_price)
            # state 1, 3, 5: an extra trough with no intervening peak is ignored
            # (stay in the current wait state rather than restarting on noise)

        if is_pivot_high[t]:
            p_price = high[pivot_date_idx]
            if state == 1 and p_price >= shoulder1_price * (1 + min_peak_pct):
                peak1_price = p_price
                state = 2
            elif state == 3 and head_price is not None and p_price >= head_price * (1 + min_peak_pct):
                peak2_price = p_price
                state = 4

        if state == 5 and t > shoulder2_idx and close[t] > neckline:
            entry[t] = 1
            stop_price[t] = shoulder2_price
            state = 0
            shoulder1_idx = shoulder1_price = peak1_price = head_price = None
            peak2_price = shoulder2_idx = shoulder2_price = neckline = None

    a = ind.atr(df, atr_period)
    atr_stop = _atr_stop_long(df, a).to_numpy()
    entry_mask = entry == 1
    final_stop = np.where(entry_mask, np.minimum(stop_price, atr_stop), np.nan)

    sig = _blank(df)
    sig.loc[entry_mask, "entry"] = 1
    sig.loc[entry_mask, "stop_price"] = final_stop[entry_mask]
    return sig


# --------------------------------------------------------------------------- #
# 2026-08-04 (사용자 지시) — RSI(2)+200SMA / RSI+ADX+IBS: bespoke-exit screens
#
# Unlike S1-S20, these two use `exit_signal` (engine.py, 2026-08-04) rather
# than the uniform ATR-stop/RR-target exit — the user's own strategy briefs
# specify their own exit rules (5-day SMA reclaim / 200-SMA breakdown / IBS
# re-rise) as the strategy's identity, not an approximation to be replaced.
# `stop_pct`/`rr` are still exposed as sweep parameters (CLAUDE.md §3-3) and
# feed the engine's normal stop_price/target machinery ALONGSIDE the rule
# exit — whichever fires first wins (engine.py exit-priority docstring).
# --------------------------------------------------------------------------- #

def rsi2_sma200_connors_exit(df: pd.DataFrame, rsi_period: int = 2, oversold: float = 5.0,
                             trend_ma: int = 200, exit_ma: int = 5,
                             stop_pct: float = 0.075) -> pd.DataFrame:
    """S21: Larry Connors RSI(2)+200SMA, with the ORIGINAL published exit
    rule (unlike S4_rsi2_reversion, which reuses this project's uniform
    ATR-stop/3:1-target exit — see that function's docstring for the
    mismatch this strategy is built to resolve). Precondition: close>200SMA.
    Entry: RSI(2)<oversold (rising edge). Exit (via `exit_signal`, first to
    fire wins): close reclaims the 5-day SMA, OR close breaks back below the
    200-day SMA ("즉시 청산"). The 5-trading-day time stop from the user's
    brief is NOT baked in here — pass `max_hold_bars=5` to
    `engine.backtest_single_name`/`backtest_portfolio` at call time (그 인자는
    이미 엔진에 노출되어 있어 전략 함수 안에 다시 만들 필요가 없음).
    `stop_pct`/rr (rr via the engine's own `rr=` kwarg) are CLAUDE.md §3-3
    sweep variables layered on top: a hard stop_pct% loss-cap and an
    rr*stop_pct profit target compete with the two rule exits above, whichever
    triggers first."""
    r = ind.rsi(df, rsi_period)
    sma_trend = df["close"].rolling(trend_ma).mean()
    sma_exit = df["close"].rolling(exit_ma).mean()
    cond = (r < oversold) & (df["close"] > sma_trend)
    entry = cond & ~cond.shift(1, fill_value=False)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = (df["close"] * (1 - stop_pct))[entry]
    sig["exit_signal"] = (df["close"] > sma_exit) | (df["close"] < sma_trend)
    return sig


def rsi_adx_ibs(df: pd.DataFrame, rsi_period: int = 2, rsi_oversold: float = 10.0,
                adx_period: int = 14, adx_threshold: float = 20.0,
                ibs_entry: float = 0.2, ibs_exit: float = 0.75,
                stop_pct: float = 0.075) -> pd.DataFrame:
    """S22: RSI(2/3) oversold + ADX (weak/no trend, Wilder's low-ADX =
    "choppy") + IBS (closed near the day's low) triple-AND entry — no 200SMA
    precondition (user's brief explicitly drops it to keep this
    differentiated from S21/S4's trend-filtered RSI(2)). Exit (via
    `exit_signal`): IBS re-rises above `ibs_exit`. No native time stop in the
    user's brief; callers should still pass a `max_hold_bars` safety net
    (engine default) since nothing here guarantees IBS ever re-rises —
    documented assumption, see QUESTIONS.md. `stop_pct`/rr layered exactly as
    in `rsi2_sma200_connors_exit` above."""
    r = ind.rsi(df, rsi_period)
    dmi = ind.adx(df, adx_period)
    bar_ibs = ind.ibs(df)
    cond = (r < rsi_oversold) & (dmi["adx"] < adx_threshold) & (bar_ibs < ibs_entry)
    entry = cond & ~cond.shift(1, fill_value=False)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = (df["close"] * (1 - stop_pct))[entry]
    sig["exit_signal"] = bar_ibs > ibs_exit
    return sig


def macd_rsi_sma200(df: pd.DataFrame, macd_fast: int = 12, macd_slow: int = 26,
                    macd_signal: int = 9, rsi_period: int = 14, rsi_min: float = 50.0,
                    rsi_max: float = 70.0, trend_ma: int = 200,
                    stop_pct: float = 0.075) -> pd.DataFrame:
    """S25: MACD + RSI(14) + 200SMA triple-AND (사용자 브리프 "macd, rsi, 200일").
    Entry (rising edge): MACD line crosses above its signal line (bullish
    crossover) AND RSI(14) in [rsi_min, rsi_max] (momentum confirmed but not
    already overbought) AND close>200SMA (trend filter, long-only). Exit (via
    `exit_signal`): MACD line crosses back below signal (momentum trend
    reversal) OR close<200SMA (trend break) — whichever fires first, same
    two-rule-exit pattern as S21. `stop_pct`/rr (rr via engine kwarg) layered
    on top per CLAUDE.md §3-3 sweep."""
    m = ind.macd(df, macd_fast, macd_slow, macd_signal)
    r = ind.rsi(df, rsi_period)
    sma_trend = df["close"].rolling(trend_ma).mean()
    bullish_cross = (m["macd"] > m["signal"]) & ~(m["macd"].shift(1) > m["signal"].shift(1))
    cond = bullish_cross & r.between(rsi_min, rsi_max) & (df["close"] > sma_trend)
    sig = _blank(df)
    sig.loc[cond, "entry"] = 1
    sig.loc[cond, "stop_price"] = (df["close"] * (1 - stop_pct))[cond]
    sig["exit_signal"] = (m["macd"] < m["signal"]) | (df["close"] < sma_trend)
    return sig


def rsi14_sma200_dip(df: pd.DataFrame, rsi_period: int = 14, oversold: float = 30.0,
                     exit_rsi: float = 50.0, trend_ma: int = 200,
                     stop_pct: float = 0.075) -> pd.DataFrame:
    """S26: RSI(14) + 200일선 (사용자 브리프 "rsi(14) + 200일") — S21의 RSI(2)를
    RSI(14)로만 바꾼 대조 실험(더 느린/덜 극단적인 과매도 정의가 트레이드
    빈도·E[R]에 미치는 영향을 직접 비교하기 위해 나머지 로직은 동일하게 유지).
    Entry (rising edge): RSI(14)<oversold while close>200SMA (강세장 눌림목
    매수). Exit (via `exit_signal`): RSI reclaims `exit_rsi` (모멘텀 회복) OR
    close<200SMA (추세 이탈 즉시 청산). `stop_pct`/rr layered per §3-3."""
    r = ind.rsi(df, rsi_period)
    sma_trend = df["close"].rolling(trend_ma).mean()
    cond = (r < oversold) & (df["close"] > sma_trend)
    entry = cond & ~cond.shift(1, fill_value=False)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = (df["close"] * (1 - stop_pct))[entry]
    sig["exit_signal"] = (r > exit_rsi) | (df["close"] < sma_trend)
    return sig


def pairs_zscore_reversion(df: pd.DataFrame, lookback: int = 60, entry_z: float = 2.0,
                           exit_z: float = 0.0, stop_pct: float = 0.075) -> pd.DataFrame:
    """S27: 페어트레이딩(사용자 브리프 "페어트레이딩") — `pairs_trading.py`가
    두 종목 스프레드를 합성 NAV 시계열(open=high=low=close)로 만들어 이 함수에
    넘긴다. 그 합성가격의 로그값 z-score가 `entry_z` 아래로 내려가면(스프레드가
    최근 `lookback`일 평균 대비 과도하게 저평가) 진입 — 두 종목이 함께
    "롱 A/숏 B" 또는 "롱 B/숏 A"로 구성돼 있으므로 어느 스프레드든 "저평가->
    되돌림 기대" 롱 진입 하나로 양방향을 다 잡는다(호출부가 AB/BA 두 합성가격을
    모두 넣어줌). Exit(via `exit_signal`): z가 `exit_z`(기본 0, 평균 회귀 완료)
    이상으로 회복. `stop_pct`/rr는 다른 전략과 동일한 sweep 변수."""
    log_price = np.log(df["close"])
    mean = log_price.rolling(lookback).mean()
    std = log_price.rolling(lookback).std()
    z = (log_price - mean) / std
    cond = z < -entry_z
    entry = cond & ~cond.shift(1, fill_value=False)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = (df["close"] * (1 - stop_pct))[entry]
    sig["exit_signal"] = z >= exit_z
    return sig


# --------------------------------------------------------------------------- #
# 2026-08-12 (사용자 지시 "평균회귀나 되돌림전략에서 맞춤 청산 규칙을 실행해서
# 백테스트를 다시 진행해줘") — S10/S17에 원래 전략 성격에 맞는 맞춤 청산 추가.
# S4_rsi2_reversion의 맞춤청산 버전은 이미 S21_rsi2_sma200_connors_exit로
# 존재한다(같은 진입규칙 + Connors 원조 청산규칙, strategies.py:762 docstring
# 참고) — 새로 만들 필요 없음.
# --------------------------------------------------------------------------- #

def turtle_soup_reversal_custom_exit(df: pd.DataFrame, lookback: int = 20,
                                     atr_period: int = 14) -> pd.DataFrame:
    """S10b: turtle_soup_reversal과 진입규칙은 동일(실패한 신저가 돌파 반전)
    이지만, 청산을 이 프로젝트 균일 ATR스탑/고정RR 대신 전략 성격에 맞는 규칙
    으로 교체 — Turtle Soup은 "실패한 돌파가 반대 방향으로 빠르게 되돌림"을
    잡는 초단기 기법(Raschke&Connors, Street Smarts)이라, 원문처럼 명시적인
    "N일 뒤 청산" 표준 규칙은 없지만 반전이 그 국면의 중간값(최근 N일 레인지
    중앙)까지 회복하면 "되돌림이 실현됐다"고 보는 게 자연스럽다(exit_signal).
    그 되돌림이 안 오면 무기한 보유하는 걸 막기 위해 엔진의 `max_hold_bars`도
    짧게(호출부에서 10) 같이 씀 — 원 논문에 정확히 명시된 숫자가 아니라 이
    전략의 "빠른 트레이드" 성격을 반영한 근사치임을 QUESTIONS.md에 기록."""
    prior_low = df["low"].rolling(lookback).min().shift(1)
    prior_high = df["high"].rolling(lookback).max().shift(1)
    undercut = df["low"] < prior_low
    reclaim = df["close"] > prior_low
    entry = undercut & reclaim
    a = ind.atr(df, atr_period)
    atr_stop = _atr_stop_long(df, a)
    stop = np.minimum(df["low"], atr_stop)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = stop[entry]
    range_mid = (prior_low + prior_high) / 2
    sig["exit_signal"] = df["close"] > range_mid
    return sig


def fibonacci_retracement_bounce_custom_exit(df: pd.DataFrame, swing_lookback: int = 50,
                                             fib_low: float = 0.382, fib_high: float = 0.618,
                                             atr_period: int = 14) -> pd.DataFrame:
    """S17b: fibonacci_retracement_bounce와 진입규칙은 동일(골든포켓 반등)이지만
    청산을 되돌림매매의 자연스러운 두 시나리오로 교체 — (1) 원래 되돌림 매매의
    목표는 "스윙 고점 재도전/돌파"이므로 종가가 그 구간의 스윙고점을 넘으면
    익절(목표 달성), (2) 61.8% 되돌림 지지선(golden ratio 레벨) 아래로 종가가
    다시 내려가면 되돌림 가설이 깨진 것으로 보고 즉시 청산 — 둘 다 스윙
    윈도우가 매 봉마다 갱신되는 값이라 진입 시점에 고정하지 않고 실시간
    구조를 그대로 따라간다(전문 트레이더들이 되돌림 구조가 갱신되면 목표/무효화
    라인도 같이 따라가는 것과 동일한 관행)."""
    swing_high = df["high"].rolling(swing_lookback).max()
    swing_low = df["low"].rolling(swing_lookback).min()
    rng = (swing_high - swing_low).replace(0, np.nan)
    level_618 = swing_high - fib_high * rng
    level_382 = swing_high - fib_low * rng
    in_zone = (df["low"] <= level_382) & (df["low"] >= level_618)
    bullish_close = df["close"] > df["open"]
    reclaim = df["close"] > level_618
    entry = in_zone & bullish_close & reclaim
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    sig["exit_signal"] = (df["close"] < level_618) | (df["close"] >= swing_high)
    return sig


# --------------------------------------------------------------------------- #
# 2026-08-13 (사용자 지시 "c1,c2,s15,s20도 맞춤청산 설계해서 진행해줘") — 실패
# 판정난 4개 평균회귀/되돌림 전략에도 각자 성격에 맞는 맞춤청산 추가. 실패
# 판정이 청산 규칙 때문이었는지(§53에서 S10/S17에 확인된 것과 같은 패턴인지)
# 확인하는 게 목적 — 원본 실패 판정을 덮어쓰지 않고 별도 변형(b접미사)으로 병행.
# --------------------------------------------------------------------------- #

def mean_reversion_custom_exit(df: pd.DataFrame, rsi_period: int = 14, oversold: float = 30,
                               exit_rsi: float = 50.0, atr_period: int = 14) -> pd.DataFrame:
    """C1b: mean_reversion(RSI(14)<30 과매도 진입)과 진입규칙은 동일. 청산을
    RSI 기반 되돌림 매매의 표준 관행(RSI가 중립선 50을 회복하면 "과매도가
    해소됐다"고 보고 청산 — Connors류 RSI 되돌림의 완만한 버전, S21의 5일선
    회복만큼 빠르진 않지만 같은 발상)으로 교체."""
    r = ind.rsi(df, rsi_period)
    a = ind.atr(df, atr_period)
    entry = (r < oversold) & ~(r.shift(1) < oversold)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    sig["exit_signal"] = r > exit_rsi
    return sig


def support_resistance_custom_exit(df: pd.DataFrame, period: int = 20, tol: float = 0.01,
                                   atr_period: int = 14) -> pd.DataFrame:
    """C2b: support_resistance(지지선 근처 반등)와 진입규칙은 동일. 청산을
    S17b와 같은 발상으로 교체 — 지지 반등의 자연스러운 목표는 같은 구간의
    저항(최근 고점) 재도전이므로 그 고점에 닿으면 익절, 지지가 다시 깨지면
    (재진입 조건이던 그 지지선 밑으로) 가설 무효화로 즉시 청산."""
    prior_low = df["low"].rolling(period).min().shift(1)
    prior_high = df["high"].rolling(period).max().shift(1)
    a = ind.atr(df, atr_period)
    near_support = (df["close"] <= prior_low * (1 + tol)) & (df["close"] >= prior_low)
    turning_up = df["close"] > df["open"]
    entry = near_support & turning_up
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    stop = np.minimum(prior_low * (1 - tol), df["close"] * (1 - STOP_FLOOR_PCT))
    sig.loc[entry, "stop_price"] = stop[entry]
    sig["exit_signal"] = (df["close"] >= prior_high) | (df["close"] < prior_low * (1 - tol))
    return sig


def week52_low_reversal_custom_exit(df: pd.DataFrame, lookback: int = 252, low_pct_threshold: float = 0.10,
                                    rsi_period: int = 14, rsi_oversold: float = 30,
                                    range_exit_pct: float = 0.30, exit_rsi: float = 50.0,
                                    atr_period: int = 14) -> pd.DataFrame:
    """S15b: week52_low_reversal(52주 신저가권+RSI 과매도)와 진입규칙은 동일.
    진입 조건이 "52주 레인지 하위 10% AND RSI<30"라는 두 조건의 AND였으므로,
    청산도 대칭적으로 둘 중 하나라도 풀리면(더 이상 저점권이 아니거나 RSI가
    중립을 회복하면) 반등이 실현된 것으로 보고 청산 — OR 조건."""
    hi = df["high"].rolling(lookback).max()
    lo = df["low"].rolling(lookback).min()
    range_pct = (df["close"] - lo) / (hi - lo).replace(0, np.nan)
    near_low = range_pct <= low_pct_threshold
    r = ind.rsi(df, rsi_period)
    cond = near_low & (r < rsi_oversold)
    entry = cond & ~cond.shift(1, fill_value=False)
    a = ind.atr(df, atr_period)
    sig = _blank(df)
    sig.loc[entry, "entry"] = 1
    sig.loc[entry, "stop_price"] = _atr_stop_long(df, a)[entry]
    sig["exit_signal"] = (range_pct > range_exit_pct) | (r > exit_rsi)
    return sig


def inverse_head_and_shoulders_breakout_custom_exit(
        df: pd.DataFrame, pivot_order: int = 10, shoulder_tolerance_pct: float = 0.05,
        head_depth_pct: float = 0.03, min_peak_pct: float = 0.02,
        min_gap_days: int = 15, max_gap_days: int = 180, atr_period: int = 14) -> pd.DataFrame:
    """S20b: inverse_head_and_shoulders_breakout과 진입/패턴탐지 로직은 완전히
    동일(코드 중복은 상태머신이 진입 시점에만 알 수 있는 neckline/head 값을
    청산 계산에도 그대로 재사용해야 해서 불가피). 청산만 차트분석 표준 관행인
    "measured move"(목선 돌파 후 목표가 = 목선 + 패턴 높이(목선-머리)) 규칙으로
    교체 — engine.py가 signals 컬럼으로 목표가를 직접 받는 기능이 없어서
    (target_level은 항상 entry_fill+rr*stop_dist로 고정 계산됨), 진입 시점에
    계산한 목표가를 다음 진입 전까지 그대로 유지(ffill)하며 "종가가 그 값
    이상이면 청산"하는 exit_signal로 우회 구현."""
    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    high = df["high"].to_numpy()

    window = 2 * pivot_order + 1
    if n < window:
        return _blank(df)

    roll_min = df["low"].rolling(window).min().to_numpy()
    roll_max = df["high"].rolling(window).max().to_numpy()
    low_shifted = df["low"].shift(pivot_order).to_numpy()
    high_shifted = df["high"].shift(pivot_order).to_numpy()
    is_pivot_low = low_shifted == roll_min
    is_pivot_high = high_shifted == roll_max

    entry = np.zeros(n, dtype=int)
    stop_price = np.full(n, np.nan)
    measured_target = np.full(n, np.nan)

    state = 0
    shoulder1_idx = shoulder1_price = None
    peak1_price = None
    head_price = None
    peak2_price = None
    shoulder2_idx = shoulder2_price = None
    neckline = None

    def reset_to_new_trough(idx, price):
        return idx, price, None, None, None, None, None, 1

    for t in range(window - 1, n):
        pivot_date_idx = t - pivot_order

        if is_pivot_low[t]:
            p_price = low[pivot_date_idx]
            if state == 0:
                shoulder1_idx, shoulder1_price = pivot_date_idx, p_price
                state = 1
            elif state == 2:
                if p_price <= shoulder1_price * (1 - head_depth_pct):
                    head_price = p_price
                    state = 3
                else:
                    (shoulder1_idx, shoulder1_price, peak1_price, head_price,
                     peak2_price, shoulder2_price, _, state) = reset_to_new_trough(pivot_date_idx, p_price)
            elif state == 4:
                gap = pivot_date_idx - shoulder1_idx
                if (p_price >= head_price * (1 + head_depth_pct)
                        and abs(p_price - shoulder1_price) / shoulder1_price <= shoulder_tolerance_pct
                        and min_gap_days <= gap <= max_gap_days):
                    shoulder2_idx, shoulder2_price = pivot_date_idx, p_price
                    neckline = min(peak1_price, peak2_price)
                    state = 5
                else:
                    (shoulder1_idx, shoulder1_price, peak1_price, head_price,
                     peak2_price, shoulder2_price, _, state) = reset_to_new_trough(pivot_date_idx, p_price)

        if is_pivot_high[t]:
            p_price = high[pivot_date_idx]
            if state == 1 and p_price >= shoulder1_price * (1 + min_peak_pct):
                peak1_price = p_price
                state = 2
            elif state == 3 and head_price is not None and p_price >= head_price * (1 + min_peak_pct):
                peak2_price = p_price
                state = 4

        if state == 5 and t > shoulder2_idx and close[t] > neckline:
            entry[t] = 1
            stop_price[t] = shoulder2_price
            measured_target[t] = neckline + (neckline - head_price)  # measured move
            state = 0
            shoulder1_idx = shoulder1_price = peak1_price = head_price = None
            peak2_price = shoulder2_idx = shoulder2_price = neckline = None

    a = ind.atr(df, atr_period)
    atr_stop = _atr_stop_long(df, a).to_numpy()
    entry_mask = entry == 1
    final_stop = np.where(entry_mask, np.minimum(stop_price, atr_stop), np.nan)

    sig = _blank(df)
    sig.loc[entry_mask, "entry"] = 1
    sig.loc[entry_mask, "stop_price"] = final_stop[entry_mask]
    target_series = pd.Series(measured_target, index=df.index).ffill()
    sig["exit_signal"] = df["close"] >= target_series
    return sig


SINGLE_NAME = {
    "A1_volatility_breakout": volatility_breakout,
    "A2_timeseries_momentum": timeseries_momentum,
    "C1_mean_reversion": mean_reversion,
    "C2_support_resistance": support_resistance,
    "S1_gap_and_go": gap_and_go,
    "S2_vcp_breakout": vcp_breakout,
    "S3_darvas_box": darvas_box,
    "S4_rsi2_reversion": rsi2_reversion,
    "S5_high_tight_flag": high_tight_flag,
    "S6_new_high_momentum": new_high_momentum,
    "S7_ttm_squeeze": ttm_squeeze,
    "S8_lw_volatility_breakout": lw_volatility_breakout,
    "S9_ema_pullback_continuation": ema_pullback_continuation,
    "S10_turtle_soup_reversal": turtle_soup_reversal,
    "S11_golden_cross": golden_cross,
    "S12_episodic_pivot": episodic_pivot,
    "S13_nr7_breakout": nr7_breakout,
    "S14_adx_trend_breakout": adx_trend_breakout,
    "S15_week52_low_reversal": week52_low_reversal,
    "S16_turn_of_month": turn_of_month,
    "S17_fibonacci_retracement_bounce": fibonacci_retracement_bounce,
    "S18_pre_holiday_effect": pre_holiday_effect,
    "S19_double_bottom_breakout": double_bottom_breakout,
    "S20_inverse_head_and_shoulders": inverse_head_and_shoulders_breakout,
    "S21_rsi2_sma200_connors_exit": rsi2_sma200_connors_exit,
    "S22_rsi_adx_ibs": rsi_adx_ibs,
    "S25_macd_rsi_sma200": macd_rsi_sma200,
    "S26_rsi14_sma200_dip": rsi14_sma200_dip,
    "S10b_turtle_soup_custom_exit": turtle_soup_reversal_custom_exit,
    "S17b_fibonacci_bounce_custom_exit": fibonacci_retracement_bounce_custom_exit,
    "C1b_mean_reversion_custom_exit": mean_reversion_custom_exit,
    "C2b_support_resistance_custom_exit": support_resistance_custom_exit,
    "S15b_week52_low_reversal_custom_exit": week52_low_reversal_custom_exit,
    "S20b_inverse_head_and_shoulders_custom_exit": inverse_head_and_shoulders_breakout_custom_exit,
}
CROSS_SECTIONAL = {
    "A3_cross_sectional_momentum": cross_sectional_momentum,
    "C3_low_volatility": low_volatility,
}


if __name__ == "__main__":
    # Single-name synthetic: trend leg then mean-reverting leg.
    idx = pd.date_range("2023-01-01", periods=160, freq="B")
    trend = np.linspace(100, 150, 80)
    revert = 150 + 6 * np.sin(np.linspace(0, 8 * np.pi, 80))
    close = np.concatenate([trend, revert])
    rng = np.random.default_rng(1)
    d = pd.DataFrame({
        "open": close - rng.uniform(0, 0.5, len(close)),
        "high": close + rng.uniform(0.3, 1.2, len(close)),
        "low": close - rng.uniform(0.3, 1.2, len(close)),
        "close": close,
        "volume": rng.uniform(1e6, 3e6, len(close)),
    }, index=idx)

    for name, fn in SINGLE_NAME.items():
        s = fn(d)
        print(f"{name:26s} entries={int(s['entry'].sum()):3d}")

    # Cross-sectional synthetic: 4-symbol panel, one clear winner.
    panel = pd.DataFrame({
        "AAA": np.linspace(100, 180, 160),   # strong up -> momentum winner, high vol
        "BBB": np.linspace(100, 110, 160),   # mild up, low vol -> low-vol pick
        "CCC": 100 + 3 * np.sin(np.linspace(0, 10 * np.pi, 160)),  # flat, low vol
        "DDD": np.linspace(100, 60, 160),    # down -> loser
    }, index=idx)
    w_mom = cross_sectional_momentum(panel, lookback=60, top_n=2, rebalance=20)
    w_lv = low_volatility(panel, vol_period=20, bottom_n=2, rebalance=20)
    print("A3 last weights:", w_mom.iloc[-1].to_dict())
    print("C3 last weights:", w_lv.iloc[-1].to_dict())
