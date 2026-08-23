"""
indicators.py — technical indicators on the standardized OHLCV schema.

All functions take a DataFrame with columns ['open','high','low','close','volume']
and a DatetimeIndex (see data.py), and return a Series/DataFrame aligned to it.
No lookahead: every value at time t uses only data up to and including t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothing)."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR as a fraction of close — volatility screen input."""
    return atr(df, period) / df["close"]


def donchian_channels(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Donchian channel. `upper`/`lower` are shifted by 1 so a breakout compares
    today's close against the PRIOR window's extreme (no lookahead).
    """
    upper = df["high"].rolling(period).max().shift(1)
    lower = df["low"].rolling(period).min().shift(1)
    mid = (upper + lower) / 2
    return pd.DataFrame({"upper": upper, "lower": lower, "mid": mid})


def roc(df: pd.DataFrame, period: int = 90) -> pd.Series:
    """Rate of change (simple return over `period` bars) — momentum signal."""
    return df["close"].pct_change(period)


def momentum(df: pd.DataFrame, period: int = 90) -> pd.Series:
    """Alias for roc; explicit name for the momentum strategy."""
    return roc(df, period)


def bollinger_bands(df: pd.DataFrame, period: int = 20, k: float = 2.0) -> pd.DataFrame:
    """Bollinger bands + %B (position within the band)."""
    ma = df["close"].rolling(period).mean()
    sd = df["close"].rolling(period).std(ddof=0)
    upper, lower = ma + k * sd, ma - k * sd
    pct_b = (df["close"] - lower) / (upper - lower)
    return pd.DataFrame({"ma": ma, "upper": upper, "lower": lower, "pct_b": pct_b})


def keltner_channels(df: pd.DataFrame, period: int = 20, atr_mult: float = 1.5,
                     atr_period: int = 20) -> pd.DataFrame:
    """Keltner Channels: EMA(period) +/- atr_mult*ATR(atr_period). Standard
    settings (20/1.5) — feeds the TTM Squeeze (Bollinger-inside-Keltner)."""
    ema = df["close"].ewm(span=period, adjust=False).mean()
    a = atr(df, atr_period)
    return pd.DataFrame({"mid": ema, "upper": ema + atr_mult * a, "lower": ema - atr_mult * a})


def adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average Directional Index (Wilder) + DI+/DI-. Standard period=14.
    Feeds the S14 ADX/DMI trend-breakout strategy."""
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    smooth_tr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / smooth_tr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False, min_periods=period).mean() / smooth_tr
    di_sum = plus_di + minus_di
    dx = 100 * (plus_di - minus_di).abs() / di_sum.replace(0, np.nan)
    dx = dx.where(di_sum != 0, 0.0)  # no directional movement at all -> 0 trend strength, not NaN
    adx_val = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx_val})


def macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD (Gerald Appel). line = EMA(fast) - EMA(slow), signal = EMA(line,
    signal), hist = line - signal. Standard adjust=False (recursive) EMAs, no
    lookahead — each value at t uses only close[<=t]."""
    ema_fast = df["close"].ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder).

    avg_loss==0 is a real (not degenerate) case for a pure uptrend leg, so it
    is handled explicitly rather than left as the div-by-zero NaN that
    `avg_gain / avg_loss.replace(0, nan)` alone would produce: RSI=100 when
    there are gains and no losses, RSI=50 on a fully flat window.
    """
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return out


def ibs(df: pd.DataFrame) -> pd.Series:
    """Internal Bar Strength = (close-low)/(high-low), in [0,1]. Low IBS =
    closed near the day's low (weak/oversold close); high IBS = closed near
    the day's high. Uses only today's own OHLC, no lookahead. When high==low
    (e.g. a halted/illiquid bar) the ratio is undefined -> NaN rather than a
    div-by-zero artifact."""
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    return (df["close"] - df["low"]) / rng


def rvol(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Relative volume: today's volume vs its rolling average (excluding today).
    High RVOL is a core 'this name is moving' filter for the surge universe.
    """
    avg = df["volume"].rolling(period).mean().shift(1)
    return df["volume"] / avg


def dollar_volume_ma(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Trailing average dollar (won) turnover, shifted by 1 so today's fill
    price/slippage can be conditioned on liquidity known BEFORE today's bar
    (no lookahead) — feeds engine.py's dynamic slippage model.
    """
    dollar_vol = df["close"] * df["volume"]
    return dollar_vol.rolling(period).mean().shift(1)


def realized_vol(df: pd.DataFrame, period: int = 20, annualize: bool = True) -> pd.Series:
    """Rolling realized volatility of daily log returns."""
    logret = np.log(df["close"] / df["close"].shift(1))
    vol = logret.rolling(period).std(ddof=0)
    return vol * np.sqrt(252) if annualize else vol


def adr_pct(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Average Daily Range %, O'Neil/Minervini-style volatility measure used
    for ADR-based stop sizing (2026-08-05 브리프 §3.2): trailing `period`-bar
    mean of (high-low)/low, as a fraction of price (not annualized, unlike
    realized_vol). Feeds `stop_pct = adr_pct * k` as an alternative to a flat
    fixed-% stop. No extra shift beyond the rolling window itself — sizing
    happens at the close of the signal bar, where that bar's own high/low is
    already known (same convention as atr_pct)."""
    daily_range_pct = (df["high"] - df["low"]) / df["low"]
    return daily_range_pct.rolling(period).mean()


def rs_rating_percentile(panel: pd.DataFrame, trading_days_per_month: int = 21) -> pd.DataFrame:
    """Cross-sectional RS (Relative Strength) rating percentile — an
    approximation of IBD's published RS Rating (2026-08-05 브리프 §1-1, "RS
    등급 상위 30% 이내 (IBD의 RS 70 이상을 근사)"). IBD's exact formula is
    proprietary/unpublished; this uses the commonly cited public
    approximation (also used in several open-source RS-Rating
    reproductions): raw score = trailing return over 3/6/9/12 months,
    weighted 0.4/0.2/0.2/0.2 (most recent quarter double-weighted vs the
    other three), all measured from today (overlapping windows, NOT disjoint
    calendar quarters):

        raw = 0.4*R3mo + 0.2*R6mo + 0.2*R9mo + 0.2*R12mo

    `panel` = close prices (dates x symbols). Returns a 0-100 percentile
    rank computed PER DATE across the cross-section — a name with less than
    12 months of history on a given date has `raw`=NaN that day and is
    excluded from that day's ranking (`rank(..., na_option="keep")`) rather
    than being scored against a truncated window. No lookahead: each row's
    score uses only that row's own trailing closes."""
    r3 = panel.pct_change(3 * trading_days_per_month)
    r6 = panel.pct_change(6 * trading_days_per_month)
    r9 = panel.pct_change(9 * trading_days_per_month)
    r12 = panel.pct_change(12 * trading_days_per_month)
    raw = 0.4 * r3 + 0.2 * r6 + 0.2 * r9 + 0.2 * r12
    return raw.rank(axis=1, pct=True, na_option="keep") * 100


if __name__ == "__main__":
    # Synthetic OHLCV: a trend leg then a mean-reverting leg.
    idx = pd.date_range("2023-01-01", periods=120, freq="B")
    trend = np.linspace(100, 140, 60)
    revert = 140 + 5 * np.sin(np.linspace(0, 6 * np.pi, 60))
    close = np.concatenate([trend, revert])
    rng = np.random.default_rng(0)
    high = close + rng.uniform(0.2, 1.0, len(close))
    low = close - rng.uniform(0.2, 1.0, len(close))
    vol = rng.uniform(1e6, 3e6, len(close))
    d = pd.DataFrame({"open": close, "high": high, "low": low,
                      "close": close, "volume": vol}, index=idx)

    out = {
        "atr": atr(d).iloc[-1],
        "atr_pct": atr_pct(d).iloc[-1],
        "donchian_upper": donchian_channels(d)["upper"].iloc[-1],
        "roc90": roc(d, 90).iloc[-1],
        "pct_b": bollinger_bands(d)["pct_b"].iloc[-1],
        "rsi": rsi(d).iloc[-1],
        "rvol": rvol(d).iloc[-1],
        "realized_vol": realized_vol(d).iloc[-1],
    }
    for k, v in out.items():
        print(f"{k:16s} {v:.4f}")
