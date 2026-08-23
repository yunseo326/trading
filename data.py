"""
data.py — Unified market-data layer for US + KR equities.

Drop-in replacement for the ccxt/Binance adapter from the crypto futures
system. Everything downstream (indicators / strategies / engine / tournament)
consumes the SAME standardized OHLCV schema, so those modules stay untouched:

    DatetimeIndex (tz-naive, daily)
    columns: ['open', 'high', 'low', 'close', 'volume']  (lowercase)

Design notes vs. the crypto adapter
-----------------------------------
- No funding-rate term (equities have none).
- Cost model differs by market: see MARKET_COSTS. KR sell-side tax (0.20% in
  2026) is a real drag on high-turnover / tight-stop strategies (C = c/s).
- FDR is a DAILY source. Intraday needs a different backend (Alpaca / Polygon);
  fetch_ohlcv() leaves a clean extension point for that.
- StockListing() returns CURRENT constituents => SURVIVORSHIP BIAS. Read the
  warning in get_index_constituents() before trusting universe backtests.

Requires: pip install finance-datareader pandas pyarrow
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Iterable

import pandas as pd
import numpy as np
import FinanceDataReader as fdr

import indicators as ind

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

CACHE_DIR = Path("./data_cache")
CACHE_DIR.mkdir(exist_ok=True)

_KR_TICKER = re.compile(r"^\d{6}$")  # e.g. 005930 (Samsung). US tickers are alpha.

# Cost constants the engine's cost model can consume directly.
# Values are FRACTIONS of notional, applied per side unless noted.
MARKET_COSTS = {
    "US": {
        "commission": 0.0000,     # ~$0 at most retail brokers
        "sell_tax": 0.0000278,    # SEC fee, sell-side only (~0.00278%)
        "slippage": 0.0005,       # placeholder; widen for small caps / low ADV
    },
    "KR": {
        "commission": 0.00015,    # ~0.015% typical MTS, per side
        "sell_tax": 0.0020,       # 2026: KOSPI 0.05%+0.15% / KOSDAQ 0.20%, SELL only
        "slippage": 0.0010,       # placeholder; KR small caps can be worse
    },
    # 2026-08-06 (pairs trading, `pairs_trading.py`): a pairs "spread" position
    # is TWO real legs (long one name, short the other) collapsed into one
    # synthetic price series so it can run through the same single-name engine.
    # Each synthetic entry/exit fill therefore represents two real fills ->
    # commission/slippage doubled vs plain US. sell_tax left at the US level
    # (SEC fee is negligible either way); short-sale borrow cost is NOT a
    # fill-time cost so it can't live here — it's baked into the synthetic
    # spread's daily return series instead (see pairs_trading.BORROW_ANNUAL_PCT).
    # KR pairs are out of scope this round (KR short-selling has had
    # regulatory bans/restrictions for large stretches of 2020-2025 — see
    # QUESTIONS.md), so no KR_PAIRS tier is defined.
    "US_PAIRS": {
        "commission": 0.0000,
        "sell_tax": 0.0000278,
        "slippage": 0.0010,
    },
}

# Dynamic (ADV-based) slippage model — P1-3. The flat MARKET_COSTS[...]["slippage"]
# above is a placeholder the scaffold's own docstring flagged as too optimistic for
# small/thin names; this replaces it for engines that opt in
# (engine.py backtest_single_name(..., dynamic_slippage=True)). Square-root
# market-impact intuition: cost scales with 1/sqrt(ADV) relative to a reference
# large-cap liquidity level, floored at the base rate (never cheaper than the
# placeholder) and capped at SLIPPAGE_MAX_MULT so a near-zero-volume day doesn't
# blow up the fill price to something absurd.
REFERENCE_DOLLAR_VOL = {"US": 50_000_000, "KR": 50_000_000_000}  # ~ large-cap trailing ADV
SLIPPAGE_MAX_MULT = 10.0


def dynamic_slippage_pct(trailing_dollar_vol: float, market: str) -> float:
    """Slippage rate for one fill given trailing average dollar turnover (see
    indicators.dollar_volume_ma — already shifted 1 bar, no lookahead)."""
    base = MARKET_COSTS[market]["slippage"]
    if trailing_dollar_vol is None or not np.isfinite(trailing_dollar_vol) or trailing_dollar_vol <= 0:
        return base * SLIPPAGE_MAX_MULT
    ref = REFERENCE_DOLLAR_VOL[market]
    mult = min(max((ref / trailing_dollar_vol) ** 0.5, 1.0), SLIPPAGE_MAX_MULT)
    return base * mult

# Macro regimes for tournament slicing.
# WARNING: regimes are NOT identical across markets. US equities 2022 bear /
# 2023 recovery / 2024 bull maps cleanly; KOSPI 2024 was actually WEAK (down),
# not a bull. Redefine KR windows from the KOSPI index before trusting them.
REGIMES = {
    "US": {
        "bear_2022":     ("2022-01-01", "2022-12-31"),
        "recovery_2023": ("2023-01-01", "2023-12-31"),
        "bull_2024":     ("2024-01-01", "2024-12-31"),
    },
    "KR": {
        "bear_2022":     ("2022-01-01", "2022-12-31"),
        "recovery_2023": ("2023-01-01", "2023-12-31"),
        # NOTE: 2024 KOSPI was not a bull — label kept for structural parity only.
        "weak_2024":     ("2024-01-01", "2024-12-31"),
    },
}


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #

def detect_market(symbol: str) -> str:
    """Return 'KR' for 6-digit codes, else 'US'."""
    return "KR" if _KR_TICKER.match(symbol.strip()) else "US"


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce an FDR frame into the standardized OHLCV schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = df.rename(columns=str.lower)
    keep = ["open", "high", "low", "close", "volume"]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"FDR frame missing expected columns: {missing}")

    df = df[keep].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Drop rows with no trading (holidays leak in as NaN/zero occasionally)
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df


def fetch_ohlcv(
    symbol: str,
    start: str = "2022-01-01",
    end: str = "2024-12-31",
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV for one symbol (US or KR), standardized + cached.

    FDR returns adjusted prices; verify adjustment consistency if you ever
    mix sources. For intraday, branch here on a `timeframe` arg and route to
    an Alpaca/Polygon backend — the return schema stays the same.
    """
    market = detect_market(symbol)
    cache_key = f"{market}_{symbol}_{start}_{end}.parquet"
    cache_path = CACHE_DIR / cache_key

    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    raw = fdr.DataReader(symbol, start, end)
    df = _normalize(raw)
    if not df.empty:
        df.to_parquet(cache_path)
    return df


def fetch_universe(
    symbols: Iterable[str],
    start: str = "2022-01-01",
    end: str = "2024-12-31",
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Fetch a basket for cross-sectional strategies (e.g. relative momentum).
    Returns {symbol: standardized_df}. Symbols that fail/come back empty are
    dropped with a warning rather than killing the whole run.
    """
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            df = fetch_ohlcv(s, start, end, use_cache=use_cache)
            if df.empty:
                warnings.warn(f"{s}: empty, skipped")
                continue
            out[s] = df
        except Exception as e:  # noqa: BLE001 — keep the universe loop alive
            warnings.warn(f"{s}: fetch failed ({e}), skipped")
    return out


def close_panel(universe: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Align a universe into a single close-price panel (dates x symbols),
    forward-filled. Convenient input for ranking-based cross-sectional logic.
    """
    closes = {s: df["close"] for s, df in universe.items()}
    panel = pd.DataFrame(closes).sort_index().ffill()
    return panel


def get_index_constituents(index: str) -> list[str]:
    """
    Current members of an index via FDR StockListing.
    index examples: 'S&P500', 'NASDAQ', 'KOSPI', 'KOSDAQ', 'KRX'.

    !!! SURVIVORSHIP BIAS !!!
    This is the CURRENT membership. Delisted / removed names (usually the
    losers) are gone, so any universe backtest built on this will be
    optimistically biased. For honest results use a point-in-time membership
    source; otherwise treat every universe result as an upper bound and say so.
    """
    warnings.warn(
        "get_index_constituents returns CURRENT members => survivorship bias. "
        "Universe backtests on this are optimistic. Treat as upper bound.",
        stacklevel=2,
    )
    listing = fdr.StockListing(index)
    col = "Symbol" if "Symbol" in listing.columns else "Code"
    return listing[col].astype(str).tolist()


def slice_regime(df: pd.DataFrame, regime: str, market: str) -> pd.DataFrame:
    """Slice a standardized frame to one regime window for the given market."""
    start, end = REGIMES[market][regime]
    return df.loc[start:end]


def _confirm_series(raw: pd.Series, confirm_days: int):
    """
    N일 연속 확정방지(debounce) — 2026-07-22, 사용자 지시(ALPHA_LOG.md §4-4). raw`가
    `confirm_days`일 연속 같은 새 값을 유지해야 "확정된" 상태가 그 값으로 전환되고,
    그 전까지는 이전 확정값을 유지한다(NaN/None 미확정 구간은 그대로 전파). `confirm_days
    <= 0`이면 즉시반영(원본 그대로) — 기존 호출부 하위호환. 순수 상태전이 로직이라
    벡터화하지 않고 그대로 순회(한 시장 전체 기간이라 봤자 수천 행이라 비용 무시 가능).
    """
    if confirm_days <= 0:
        return raw.copy()
    values = raw.to_numpy(dtype=object)
    n = len(values)
    out = np.empty(n, dtype=object)
    current = None
    candidate = None
    candidate_count = 0
    for i in range(n):
        v = values[i]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out[i] = current
            candidate, candidate_count = None, 0
            continue
        if v == current:
            candidate, candidate_count = None, 0
        else:
            if v == candidate:
                candidate_count += 1
            else:
                candidate, candidate_count = v, 1
            if candidate_count >= confirm_days:
                current = candidate
                candidate, candidate_count = None, 0
        out[i] = current
    return pd.Series(out, index=raw.index, dtype=object)


def classify_regime(
    index_df: pd.DataFrame,
    sma_period: int = 200,
    adx_period: int = 14,
    adx_chop_threshold: float = 20.0,
    vol_short: int = 20,
    vol_long: int = 100,
    vol_ratio_threshold: float = 1.25,
    confirm_days: int = 0,
) -> pd.DataFrame:
    """
    Rule-based, POINT-IN-TIME bull/bear/sideways regime classifier (CLAUDE.md
    §8, 2026-07-20). Replaces the hand-labeled fixed `REGIMES` date windows
    (bear_2022/recovery_2023/bull_2024 — just eyeballed labels, not derived
    from any rule) with a daily label computed from ONLY `index_df`'s own
    history up to that row, so it can be queried as-of any date without
    hindsight — including inside a walk-forward fold.

    Sources (ideas only, reimplemented on our own OHLCV — 보안 규칙 §4):
    ADX<20-as-"no meaningful trend" and price-vs-200-day-SMA-as-trend-
    direction are both standard, widely-used technical conventions; see
    QUESTIONS.md §14 for the specific prior-art references consulted.

    trend_label per day (mutually exclusive):
      ADX(adx_period) < adx_chop_threshold  -> "sideways" (no directional
        strength regardless of where price sits vs the SMA)
      else close > SMA(sma_period)          -> "bull"
      else                                  -> "bear"

    high_vol (separate bool column, NOT a 4th mutually-exclusive label — a
    bear regime can be high-vol or not, which matters for stop-width/sizing
    decisions but not for which trend direction a trend-follower should
    assume): realized_vol(vol_short) / realized_vol(vol_long) >= threshold.

    `confirm_days` (2026-07-22, ALPHA_LOG.md §4-4 진단 결과 반영): the raw daily
    rule above whipsaws — a meaningful fraction of regime segments re-flip
    within a week. When `confirm_days > 0`, both `trend_label` and `high_vol`
    only actually SWITCH once the new raw reading has held for `confirm_days`
    consecutive days; until then the PREVIOUS confirmed label is reported
    (see `_confirm_series`). Default 0 = immediate/raw (backward compatible
    with every existing caller).

    All three inputs (SMA, ADX, realized-vol ratio) are backward-looking
    rolling windows — safe to compute once over an index's full history and
    then slice/query as-of any date (e.g. `regime.loc[:as_of].iloc[-1]`).
    Rows before enough history has accumulated for SMA/ADX to be defined get
    `trend_label=NaN` (caller should treat that as "unknown", not "sideways").
    """
    close = index_df["close"]
    sma = close.rolling(sma_period).mean()
    adx_df = ind.adx(index_df, period=adx_period)
    vol_ratio = ind.realized_vol(index_df, period=vol_short) / ind.realized_vol(index_df, period=vol_long)

    chop = adx_df["adx"] < adx_chop_threshold
    valid = sma.notna() & adx_df["adx"].notna()
    raw_label = np.where(chop, "sideways", np.where(close > sma, "bull", "bear"))
    trend_label = pd.Series(raw_label, index=index_df.index, dtype=object).where(valid, other=np.nan)
    high_vol_raw = pd.Series(vol_ratio >= vol_ratio_threshold, index=index_df.index, dtype=object)
    high_vol_raw = high_vol_raw.where(vol_ratio.notna(), other=np.nan)

    trend_label = _confirm_series(trend_label, confirm_days)
    high_vol = _confirm_series(high_vol_raw, confirm_days).astype("boolean")

    return pd.DataFrame({
        "trend_label": trend_label,
        "high_vol": high_vol,
        "adx": adx_df["adx"],
        "close_vs_sma_pct": close / sma - 1,
        "vol_ratio": vol_ratio,
    })


def classify_regime_drawdown(
    index_df: pd.DataFrame,
    bear_dd: float = -0.20,
    correction_dd: float = -0.10,
    bull_recovery: float = 0.20,
    confirm_days: int = 0,
) -> pd.DataFrame:
    """
    Alternative, POINT-IN-TIME regime classifier: the "20%/20% cycle-dating"
    convention (CLAUDE.md §8 — "더 나은 판별 규칙이 있는지 조사", researched
    2026-08-04, see ALPHA_LOG.md §4-11/SOURCES.md). Unlike `classify_regime`
    (trend-vs-SMA200 + ADX chop filter), this is an ABSOLUTE, hysteresis-based
    peak/trough rule — the informal convention widely used by financial media
    and research shops (e.g. Yardeni Research, Invesco's bear-market taxonomy)
    to DATE historical bull/bear cycles: a bear market starts once price closes
    20%+ below its prior peak, and doesn't end until price has rallied 20%+
    off the bear-market trough.

    State machine (single pass, mirrors `_confirm_series`'s style — a few
    thousand rows, vectorizing isn't worth the readability cost):
      state="bull": track running peak since the last bull start.
        drawdown = close/peak - 1
        drawdown <= bear_dd        -> flip to state="bear", label="bear"
        bear_dd < drawdown <= correction_dd -> label="sideways" (correction
          zone: down enough to not call it "bull" outright, not yet a
          confirmed bear) — state stays "bull" so `peak` keeps tracking (a
          renewed high before -20% cancels the correction with no bear ever
          confirmed)
        else                       -> label="bull"
      state="bear": track running trough since the bear was confirmed.
        recovery = close/trough - 1
        recovery >= bull_recovery  -> flip to state="bull" (peak resets to
          today's close), label="bull"
        else                        -> label="bear"

    Only uses `close` values up to and including row t (running peak/trough
    are expanding-window) — safe inside a walk-forward fold. Assumes the
    regime is "bull" at the very first row (arbitrary but harmless: with
    `bear_dd` at -20% it takes a real decline to ever flip away from that
    starting assumption, and any pre-flip stretch is early-history noise the
    caller can trim same as the NaN warmup rows of `classify_regime`).

    `confirm_days` reuses the same debounce as `classify_regime` — off by
    default (0) since the 20%/20% thresholds already have their own
    hysteresis and shouldn't usually need a second layer, but exposed for a
    like-for-like whipsaw comparison against the SMA/ADX classifier.
    """
    close = index_df["close"]
    values = close.to_numpy(dtype=float)
    n = len(values)
    labels = np.empty(n, dtype=object)
    drawdown_pct = np.full(n, np.nan)

    state = "bull"
    peak = values[0] if n else np.nan
    trough = np.nan
    for i in range(n):
        p = values[i]
        if np.isnan(p):
            labels[i] = None
            continue
        if state == "bull":
            peak = max(peak, p)
            dd = p / peak - 1
            drawdown_pct[i] = dd
            if dd <= bear_dd:
                state = "bear"
                trough = p
                labels[i] = "bear"
            elif dd <= correction_dd:
                labels[i] = "sideways"
            else:
                labels[i] = "bull"
        else:  # state == "bear"
            trough = min(trough, p)
            recovery = p / trough - 1
            drawdown_pct[i] = p / peak - 1
            if recovery >= bull_recovery:
                state = "bull"
                peak = p
                labels[i] = "bull"
            else:
                labels[i] = "bear"

    trend_label = pd.Series(labels, index=index_df.index, dtype=object)
    trend_label = _confirm_series(trend_label, confirm_days)
    return pd.DataFrame({
        "trend_label": trend_label,
        "drawdown_from_peak_pct": pd.Series(drawdown_pct, index=index_df.index),
    })


def classify_regime_dual_sma(
    index_df: pd.DataFrame,
    fast: int = 50,
    slow: int = 200,
    confirm_days: int = 0,
) -> pd.DataFrame:
    """
    Alternative, POINT-IN-TIME regime classifier: SMA(fast) vs SMA(slow) used
    as a coarse 2-state (bull/bear only, no "sideways") REGIME FILTER — the
    "golden cross / death cross" relationship (researched 2026-08-04, see
    ALPHA_LOG.md §4-11/SOURCES.md).

    Important distinction from the `S11_golden_cross` STRATEGY already tested
    in ALPHA_LOG.md §3 (0% survival as an entry TRIGGER — buying the day the
    cross prints is a lagging, whipsaw-prone timing signal, confirmed by
    multiple sources in the 2026-08-04 search). This function is NOT that:
    it doesn't trade the cross, it only asks "which side of the cross are we
    on today" as a background regime label to feed `regime_overlay.py`,
    exactly the "establish the regime first, then time entries separately"
    usage pattern the sources describe as the sound way to use this
    indicator — same relationship, different (and previously untested) role.

    bull: SMA(fast) > SMA(slow); bear: SMA(fast) <= SMA(slow). No chop/
    sideways state — deliberately simpler than `classify_regime`'s ADX gate,
    to test whether the extra ADX filter is pulling its weight or whether a
    plain dual-SMA read gives comparably (in)stable regime segments.
    """
    close = index_df["close"]
    sma_fast = close.rolling(fast).mean()
    sma_slow = close.rolling(slow).mean()
    valid = sma_fast.notna() & sma_slow.notna()
    raw_label = np.where(sma_fast > sma_slow, "bull", "bear")
    trend_label = pd.Series(raw_label, index=index_df.index, dtype=object).where(valid, other=np.nan)
    trend_label = _confirm_series(trend_label, confirm_days)
    return pd.DataFrame({
        "trend_label": trend_label,
        "sma_fast": sma_fast,
        "sma_slow": sma_slow,
        "sma_gap_pct": sma_fast / sma_slow - 1,
    })


def classify_regime_breadth(
    universe: dict[str, pd.DataFrame],
    index_df: pd.DataFrame,
    sma_period: int = 200,
    bull_threshold: float = 0.70,
    bear_threshold: float = 0.30,
    confirm_days: int = 0,
) -> pd.DataFrame:
    """
    Alternative, POINT-IN-TIME regime classifier: market BREADTH — what
    fraction of a universe of individual names is trading above its OWN
    200-day SMA today (researched 2026-08-04, ALPHA_LOG.md §4-12/SOURCES.md;
    the 70%/30% "bullish/weak" thresholds are the widely-cited convention).
    Unlike every other `classify_regime*` here, this one is NOT derived from
    the benchmark index's own price at all — it's a cross-sectional read on
    how many *individual stocks* actually participate in the trend, which is
    exactly the gap the other classifiers can't see (an index can keep
    grinding to new highs on a handful of mega-caps while breadth already
    rolls over underneath it — the classic "narrowing rally" warning).

    `universe`: {symbol: standardized OHLCV df} for a broad basket (e.g.
    `fetch_universe(get_index_constituents("S&P500"), ...)`) — caller's
    responsibility to build/cache; this function only computes breadth from
    it. Uses `close_panel()` (already forward-filled) reindexed onto
    `index_df`'s own trading calendar so the output aligns 1:1 with the
    other classifiers here.

    A name only counts toward the day's denominator once it has `sma_period`
    days of its own history (pre-listing/IPO gap correctly falls OUT of the
    ratio rather than silently counting as "below its SMA") — so `breadth_pct`
    is only ever computed over names that actually have a defined SMA that
    day, same NaN-until-warmed-up discipline as the other classifiers.

    bull: breadth_pct >= bull_threshold; bear: breadth_pct <= bear_threshold;
    else "sideways". Point-in-time: each day's SMA/ratio uses only that
    day's and earlier closes (rolling window + forward-fill of PAST values
    only), safe inside a walk-forward fold as long as `universe` itself was
    fetched with a point-in-time-safe symbol list (the current-constituents
    caveat on `get_index_constituents` still applies to which NAMES are in
    the basket, same survivorship caveat as any breadth index over CURRENT
    membership — this function's own math has no lookahead regardless of
    which names it's handed).
    """
    panel = close_panel(universe).reindex(index_df.index).ffill()
    sma = panel.rolling(sma_period).mean()
    valid = sma.notna() & panel.notna()
    above = (panel > sma) & valid
    n_valid = valid.sum(axis=1)
    breadth_pct = above.sum(axis=1) / n_valid.replace(0, np.nan)

    raw_label = np.where(breadth_pct >= bull_threshold, "bull",
                 np.where(breadth_pct <= bear_threshold, "bear", "sideways"))
    trend_label = pd.Series(raw_label, index=index_df.index, dtype=object).where(breadth_pct.notna(), other=np.nan)
    trend_label = _confirm_series(trend_label, confirm_days)
    return pd.DataFrame({
        "trend_label": trend_label,
        "breadth_pct": breadth_pct,
        "n_valid": n_valid,
    })


def classify_regime_hmm(
    index_df: pd.DataFrame,
    n_states: int = 3,
    lookback: int = 750,
    refit_every: int = 126,
    min_history: int = 500,
    random_state: int = 0,
    confirm_days: int = 0,
) -> pd.DataFrame:
    """
    Alternative, POINT-IN-TIME regime classifier: unsupervised Gaussian HMM
    over (log return, 20d realized vol), refit periodically walk-forward-safe
    (researched + implemented 2026-08-04, ALPHA_LOG.md §4-12/SOURCES.md —
    §4-1 had flagged HMM as a candidate but deferred it specifically because
    "매 폴드 재학습 시 룩어헤드 방지 설계가 복잡해진다"; this is that design).

    Point-in-time discipline (this is the part that makes it safe to use
    inside a walk-forward fold, and the reason it's a periodic-refit design
    rather than one global fit over the whole history):
      1. At each refit checkpoint t (every `refit_every` trading days,
         starting once `min_history` days of returns exist), fit a fresh
         `GaussianHMM(n_states)` on ONLY the trailing `lookback` days of
         (logret, vol20) ending at t — data the model could actually have
         seen as of that date.
      2. That FROZEN model then labels every day from t+1 up to the NEXT
         checkpoint via Viterbi decoding on an EXPANDING window that only
         reaches from the checkpoint up to the day being labeled — NOT one
         batch `.predict()` call over the whole stretch. Batch Viterbi finds
         the single best state path for the ENTIRE window jointly, so a
         label for day t could shift based on days after t within the same
         window — a real (if subtle) lookahead leak. Re-decoding a growing
         prefix each day and keeping only the last state costs more compute
         but guarantees day t's label only ever depends on day t and earlier.
      3. hmmlearn's states are unordered/arbitrary per fit, so state->label
         mapping is re-derived fresh at EACH checkpoint from that fit's own
         `means_` (mean daily log return per state): mean > 0 -> "bull",
         mean < 0 -> "bear", mean == 0 -> "sideways". Deliberately a sign
         THRESHOLD on each state's own mean, not a forced top/bottom rank
         split — a monotonic downtrend can legitimately fit two states that
         are BOTH negative-mean (e.g. "steep decline" vs "mild decline");
         rank-based labeling would still call the less-bad one "bull", which
         is wrong. This mapping only uses information already inside the
         just-fitted model, not anything about future price action.
    A checkpoint whose fit fails to converge (degenerate/too-short window)
    or raises leaves that stretch unlabeled (NaN) rather than guessing.

    Works for any `n_states` (not just 2/3) since the mapping is per-state
    sign-of-mean, not a rank split — 3 (the vocabulary every other
    classifier here uses) is the intended default.
    """
    from hmmlearn.hmm import GaussianHMM  # optional heavy dep, imported lazily

    warnings.filterwarnings("ignore", message="Model is not converging")

    close = index_df["close"]
    logret = np.log(close / close.shift(1))
    vol20 = logret.rolling(20).std(ddof=0)
    features = pd.DataFrame({"logret": logret, "vol20": vol20})

    n = len(index_df)
    labels = pd.Series([None] * n, index=index_df.index, dtype=object)
    if min_history >= n:
        trend_label = _confirm_series(labels, confirm_days)
        return pd.DataFrame({"trend_label": trend_label})

    checkpoints = list(range(min_history, n, refit_every))
    for ci, start_idx in enumerate(checkpoints):
        train_start = max(0, start_idx - lookback)
        train = features.iloc[train_start:start_idx].dropna()
        end_idx = checkpoints[ci + 1] if ci + 1 < len(checkpoints) else n
        apply_slice = features.iloc[start_idx:end_idx].dropna()
        if len(train) < 50 or apply_slice.empty:
            continue
        try:
            model = GaussianHMM(n_components=n_states, covariance_type="diag",
                                n_iter=100, random_state=random_state)
            model.fit(train.to_numpy())
            apply_arr = apply_slice.to_numpy()
            # Causal (expanding-prefix) Viterbi: day k's label uses only
            # apply_arr[:k+1], never later rows in this window (see docstring).
            state_seq = [model.predict(apply_arr[:k + 1])[-1] for k in range(len(apply_arr))]
            means = model.means_[:, 0]
            # Threshold on each state's OWN mean sign, not a forced top/bottom
            # rank split -- a monotonic downtrend can legitimately fit two
            # states that are BOTH negative-mean (e.g. "steep decline" vs
            # "mild decline"); ranking would still force the less-bad one to
            # be called "bull", which is wrong. Both should read "bear".
            state_to_label = {
                s: ("bull" if m > 0 else "bear" if m < 0 else "sideways")
                for s, m in enumerate(means)
            }
            labels.loc[apply_slice.index] = [state_to_label[s] for s in state_seq]
        except Exception:  # noqa: BLE001 — one bad refit window shouldn't kill the whole run
            continue

    trend_label = _confirm_series(labels, confirm_days)
    return pd.DataFrame({"trend_label": trend_label})


FEAR_GREED_LEVELS = ("extreme_fear", "fear", "neutral", "greed", "extreme_greed")


def classify_regime_fear_greed(
    index_df: pd.DataFrame,
    universe: dict[str, pd.DataFrame] | None = None,
    momentum_period: int = 125,
    vol_short: int = 20,
    vol_long: int = 100,
    breadth_sma_period: int = 200,
    lookback: int = 252,
    confirm_days: int = 0,
    labels: tuple[str, str, str, str, str] = FEAR_GREED_LEVELS,
) -> pd.DataFrame:
    """
    5-level "탐욕/공포 지수" regime classifier (researched + implemented
    2026-08-05, user request "탐욕 공포 지수처럼 5단계로" — see ALPHA_LOG.md
    §4-14/SOURCES.md). Reimplements the CNN Fear & Greed Index's actual
    METHOD (equal-weighted 0-100 composite of several sub-gauges, each
    normalized by how far it sits from its own recent range) on OUR OWN
    data rather than CNN's 7 inputs — 3 of CNN's 7 sub-gauges need data this
    project doesn't have (options put/call ratio, high-yield credit spreads,
    treasury-vs-equity safe-haven flows) and are honestly omitted rather
    than faked. What IS reused directly:

      - **momentum**: close vs its own `momentum_period`-day SMA (125 by
        default) — this is CNN's own "Market Momentum" sub-gauge verbatim
        (S&P500 vs 125-day MA), just computed on our OHLCV.
      - **volatility**: `vol_short`/`vol_long`-day realized-vol ratio,
        SIGN-FLIPPED so high value = calm = greedy (CNN uses VIX vs its
        50-day MA the same directional way: rising vol = fear). Reuses
        `indicators.realized_vol`, same inputs as `classify_regime`'s
        `high_vol` flag.
      - **drawdown** (substitute for CNN's "stock price strength" 52w-high/
        low gauge, which we can't build without a full historical-high/low
        universe scan): 1 + drawdown-from-peak — 0% off the peak reads
        "greediest", further off reads "more fearful". Reuses the same
        peak-tracking idea as `classify_regime_drawdown` but doesn't need
        its hysteresis (this is a continuous score, not a discrete regime).
      - **breadth** (optional, only if `universe` is passed — CNN's "Stock
        Price Breadth" sub-gauge): % of `universe` names above their own
        `breadth_sma_period`-day SMA, i.e. `classify_regime_breadth`'s own
        `breadth_pct` column, reused directly.

    Each raw component is converted to a 0-100 score via its **trailing
    `lookback`-day (default 252 = 1 trading year) percentile rank** — CNN's
    own normalization principle ("how far the indicator has moved from its
    average vs. how much it typically moves"), just implemented as a rolling
    percentile rather than a z-score (equivalent in spirit, avoids assuming
    normality). Percentile rank at day t only uses days
    [t-lookback+1, t] — point-in-time safe, no lookahead. The composite score
    is the EQUAL-WEIGHTED mean of whichever components are available (3 if
    no `universe`, 4 if one is passed — CNN also equal-weights whatever
    sub-gauges it has), so it stays on the same 0-100 scale either way.

    5-level label from the composite (CNN's own published thresholds):
      score <  25            -> "extreme_fear"
      25   <= score <  45     -> "fear"
      45   <= score <  55     -> "neutral"
      55   <= score <  75     -> "greed"
      score >= 75            -> "extreme_greed"

    `confirm_days` reuses the same debounce as every other classifier here
    (default 0 = raw/immediate) — exposed for a like-for-like stability
    comparison against the 3-state classifiers, though a 5-level score is
    naturally going to cross more boundaries than a 3-state one just from
    having more boundaries to cross.

    `labels`: the 5 output strings for the same 5 score bands, in ascending
    order (score<25 first ... score>=75 last). The composite itself measures
    trend strength/participation, not literal sentiment — `FEAR_GREED_LEVELS`
    is the default vocabulary, but `classify_regime_trend_strength` (below)
    is the same function under a bull/bear-strength vocabulary for callers
    who want "how strong is this trend" framing instead of "how greedy is
    this market" framing (2026-08-05, ALPHA_LOG.md §9 — identical math,
    different label set for a different use case).
    """
    close = index_df["close"]

    def _pctrank(raw: pd.Series) -> pd.Series:
        return raw.rolling(lookback, min_periods=lookback).apply(
            lambda w: 100.0 * (w <= w[-1]).sum() / len(w), raw=True
        )

    momentum_raw = close / close.rolling(momentum_period).mean() - 1
    vol_ratio = ind.realized_vol(index_df, period=vol_short) / ind.realized_vol(index_df, period=vol_long)
    volatility_raw = -vol_ratio
    drawdown_raw = 1.0 + (close / close.cummax() - 1.0)

    components = {
        "momentum": _pctrank(momentum_raw),
        "volatility": _pctrank(volatility_raw),
        "drawdown": _pctrank(drawdown_raw),
    }
    if universe is not None:
        panel = close_panel(universe).reindex(index_df.index).ffill()
        sma = panel.rolling(breadth_sma_period).mean()
        valid = sma.notna() & panel.notna()
        breadth_raw = ((panel > sma) & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan)
        components["breadth"] = _pctrank(breadth_raw)

    comp_df = pd.DataFrame(components)
    score = comp_df.mean(axis=1, skipna=False)  # any component still NaN (warmup) -> score NaN, not a silent partial average

    raw_label = pd.Series(np.select(
        [score < 25, score < 45, score < 55, score < 75],
        list(labels[:4]),
        default=labels[4],
    ), index=index_df.index, dtype=object).where(score.notna(), other=np.nan)
    label = _confirm_series(raw_label, confirm_days)

    out = pd.DataFrame({"score": score, "trend_label": label})
    return pd.concat([out, comp_df.add_suffix("_pctrank")], axis=1)


TREND_STRENGTH_LEVELS = ("extreme_bear", "bear", "neutral", "bull", "extreme_bull")


def classify_regime_trend_strength(index_df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    `classify_regime_fear_greed` under a bull/bear-STRENGTH vocabulary
    instead of a sentiment vocabulary (2026-08-05, user request "탐욕 공포
    지수말고 강세장과 약세장을 판단하는 기준을 5단계로" — ALPHA_LOG.md §9).
    Identical composite (momentum vs its own SMA, inverted realized-vol
    ratio, drawdown-from-peak, optional breadth), identical 252-day rolling
    percentile-rank normalization, identical 25/45/55/75 score thresholds —
    only the label strings differ: extreme_bear/bear/neutral/bull/
    extreme_bull instead of extreme_fear/fear/neutral/greed/extreme_greed.
    Kept as a separate function (not just a caller-supplied `labels=`) so
    the vocabulary matches the caller's intent at the call site rather than
    every caller having to remember to pass the right tuple.
    """
    return classify_regime_fear_greed(index_df, labels=TREND_STRENGTH_LEVELS, **kwargs)


# --------------------------------------------------------------------------- #
# High-volatility ("surge") universe screener — P0
# --------------------------------------------------------------------------- #

# Benchmark index per market, used for beta. FDR tickers.
BENCHMARK = {"US": "US500", "KR": "KS11"}


def _beta(symbol_close: pd.Series, bench_close: pd.Series) -> float:
    """OLS beta of daily log returns vs the market benchmark, aligned on dates."""
    sret = np.log(symbol_close / symbol_close.shift(1))
    bret = np.log(bench_close / bench_close.shift(1))
    joined = pd.concat([sret, bret], axis=1, join="inner").dropna()
    if len(joined) < 20:
        return np.nan
    x, y = joined.iloc[:, 1].values, joined.iloc[:, 0].values
    var_x = x.var()
    if var_x == 0:
        return np.nan
    return float(np.cov(x, y, ddof=0)[0, 1] / var_x)


def screen_surge_universe(
    candidates: Iterable[str] | None,
    market: str,
    start: str = "2022-01-01",
    end: str = "2024-12-31",
    lookback: int = 60,
    top_n: int = 50,
    min_avg_dollar_vol: float = 1_000_000,
    use_cache: bool = True,
    universe: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """
    Rank `candidates` for Group-A "surge capture" suitability using the most
    recent `lookback` bars as of `end`: ATR% (volatility), RVOL (attention/
    participation), average |overnight gap| (gap-risk exposure — also feeds
    the slippage assumption in engine.py), and beta vs the market benchmark.

    Liquidity floor (`min_avg_dollar_vol`) is applied first so illiquid names
    can't win on ATR%/RVOL alone (both are noisier and easier to spike when
    volume is thin). Composite score = mean of z-scored atr_pct, rvol_avg,
    avg_gap_pct (all "more surge" = higher = better) among names that pass
    the floor. Returns the top_n, sorted by score descending.

    Pass pre-fetched full-history data via `universe` (dict[symbol, df]) to
    screen point-in-time WITHOUT re-fetching per as-of date: each df is
    sliced to `.loc[:end]` here, so calling this repeatedly with the same
    `universe` but different `end` dates (e.g. once per regime start, for a
    walk-forward-style rolling universe) reuses one network fetch. When
    `universe` is omitted, candidates are fetched fresh via fetch_universe
    (original single-shot behavior) and `candidates` must be given.

    NOTE: `candidates`/`universe` still inherit whatever selection bias went
    into building that candidate pool (e.g. current index membership is
    survivorship-biased, current market-cap ranking isn't point-in-time).
    This function's OWN ranking introduces no additional lookahead as long
    as `end` is the backtest's actual as-of date — see get_index_constituents()
    and QUESTIONS.md for the residual candidate-pool-level caveats.
    """
    bench_full = fetch_ohlcv(BENCHMARK[market], start, end, use_cache=use_cache)
    bench = bench_full.loc[:end]
    if universe is not None:
        pool = {s: df.loc[:end] for s, df in universe.items()}
    else:
        pool = fetch_universe(candidates, start, end, use_cache=use_cache)

    rows = []
    for sym, df in pool.items():
        if len(df) < lookback + 20:
            continue
        tail = df.tail(lookback)
        dollar_vol = (tail["close"] * tail["volume"]).mean()
        if dollar_vol < min_avg_dollar_vol:
            continue
        atr_pct_last = ind.atr_pct(df).iloc[-1]
        rvol_avg = ind.rvol(df).tail(lookback).mean()
        gap_pct = ((tail["open"] - df["close"].shift(1).reindex(tail.index)).abs()
                   / df["close"].shift(1).reindex(tail.index)).mean()
        beta = _beta(df["close"], bench["close"])
        rows.append({
            "symbol": sym, "atr_pct": atr_pct_last, "rvol_avg": rvol_avg,
            "avg_gap_pct": gap_pct, "beta": beta, "dollar_vol": dollar_vol,
        })

    out = pd.DataFrame(rows).set_index("symbol")
    if out.empty:
        return out

    z = lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) else s * 0
    out["score"] = pd.concat(
        [z(out["atr_pct"]), z(out["rvol_avg"]), z(out["avg_gap_pct"])], axis=1
    ).mean(axis=1)
    return out.sort_values("score", ascending=False).head(top_n)


# --------------------------------------------------------------------------- #
# Smoke test (run locally where network is open — FDR needs Naver/Yahoo access)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    for sym in ["AAPL", "005930"]:  # Apple (US), Samsung (KR)
        d = fetch_ohlcv(sym, "2023-01-01", "2023-06-30")
        mkt = detect_market(sym)
        print(f"\n{sym} [{mkt}]  rows={len(d)}  cost={MARKET_COSTS[mkt]}")
        print(d.tail(3))
