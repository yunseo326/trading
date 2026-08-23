"""
tournament.py — strategy x market x regime tournament (P4), then Group-B
sizing tournament on the winning single-name edge (§8).

Universe: point-in-time screened via data.screen_surge_universe(), re-run once
per regime using ONLY data available before that regime's start date (see
`_regime_universe`). This replaces an earlier hand-curated static ticker list
that risked hindsight bias (picking names like NVDA/COIN/MSTR partly because
their 2023-2024 returns were already known) — see QUESTIONS.md for the prior
version's caveat and what's still imperfect about the fix (candidate-pool
selection itself: S&P500 current membership / KOSPI current market-cap
ranking are not fully point-in-time either).

Candidate pool (P1-2, expanded from the original single-run version — see
QUESTIONS.md #1 for what's still not point-in-time): US = S&P500 constituents
(index membership as the selection criterion, not stock-picking); KR = FULL
KOSPI + FULL KOSDAQ (~2,700+ names combined) rather than the earlier
top-200-by-market-cap KOSPI cutoff, per TASKS.md P1-2's explicit ask to widen
the KR pool to catch the small/mid-cap "surge" names a market-cap cutoff would
exclude. US is NOT similarly widened to Russell 2000 / non-S&P Nasdaq in this
pass — that would add several thousand more tickers and push the one-time
candidate fetch from ~tens of minutes to multiple hours; deferred as a
cost/benefit call, same treatment TASKS.md gives point-in-time paid index data
(see QUESTIONS.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import strategies as strat

CANDIDATE_START = "2014-09-01"  # aligned with walkforward.py's fetch window so both scripts
                                # share the same parquet cache (data.py caches by exact
                                # symbol/start/end key) instead of each triggering its own
                                # ~3,000-ticker fetch. REGIMES only spans 2022-2024 and
                                # _slice_and_metrics filters trades to those bounds regardless
                                # of how much extra history backs the indicator warmup, so this
                                # widening doesn't change any P4 result — it only avoids a
                                # second redundant network fetch.
START, END = "2022-01-01", "2024-12-31"
SCREEN_LOOKBACK = 60
TOP_N = {"US": 40, "KR": 25}
MIN_DOLLAR_VOL = {"US": 10_000_000, "KR": 1_000_000_000}  # KRW for KR, roughly comparable liquidity bar
# US 2026-07-21: $1M -> $10M (QUESTIONS.md §18). $1M was calibrated for an
# S&P500-only candidate pool (503 names, all already large/mid-cap by
# construction) — every candidate cleared it trivially, so it never actually
# filtered anything. Once the pool expanded to the full NASDAQ+NYSE+AMEX
# listing (§16-1), that same $1M floor barely excludes anything either, and
# screen_surge_universe's composite score (ATR%/RVOL/gap — all "more surge
# = better") started surfacing penny-stock biotechs and micro-caps (e.g.
# WVE/IBIO/CRVO/OCGN/SOS/TNXP — confirmed by direct inspection) instead of
# the quality large/mid-caps the strategies were validated on. $10M/day is a
# more realistic "tradable at meaningful size without excessive market
# impact" floor for a broad-market screen. KR's KRW floor is untouched — its
# candidate pool (KOSPI+KOSDAQ full listing) didn't change in this round.


def _looks_like_common_stock(symbol: str) -> bool:
    """Best-effort filter for FDR's raw NASDAQ/NYSE/AMEX listings, which mix
    in warrants/units/rights/preferred-share classes alongside ordinary common
    stock (QUESTIONS.md — heuristic, not exhaustive; the downstream liquidity
    screen in screen_surge_universe catches most remaining junk anyway since
    thinly-traded SPAC shells rarely clear MIN_DOLLAR_VOL)."""
    s = symbol.strip().upper()
    if not s or "." in s or "-" in s:
        return False  # share classes (BRK.A) / when-issued or unit tickers
    if len(s) == 5 and s[-1] in ("W", "U", "R"):
        return False  # common FDR/Nasdaq suffix convention: Warrant/Unit/Right
    return True


def build_candidate_pool(include_full_us_market: bool = False) -> dict[str, list[str]]:
    """US pool. **2026-07-21 기본값을 S&P500 전용으로 되돌림** (QUESTIONS.md §19) —
    2026-07-20에 사용자 지시로 S&P500+전체 NASDAQ/NYSE/AMEX(6,629종목)로 확장했었으나,
    두 차례의 정식 walk-forward 전체 재검증(유동성 하한 $1M, $10M/일 둘 다)에서 **US
    생존 전략이 11개→0개로 붕괴**하는 걸 확인 — 원인은 스크리닝 점수(변동성·관심도·갭이
    클수록 고득점)가 유동성 하한을 아무리 올려도 S&P500이 암묵적으로 강제하는 "품질"
    (수익성·지배구조·존속연수 등 지수委 심사 기준)까지는 대체 못 하고, 여전히 페니스톡·
    스토리주·투기적 종목을 우대하기 때문으로 판단(ALPHA_LOG.md §3-10/§3-11 상세). 즉
    이 프로젝트의 전략들이 가진 엣지는 **S&P500급 대형/중형 우량주 유니버스에 국한된
    것으로 보인다** — CLAUDE.md §1이 명시적으로 인정하는 "특정 종목군에서만 통해도 유효한
    전략" 범위에 해당하므로 실패가 아니라 유효한 결론. `include_full_us_market=True`로
    호출하면 이전 확장 동작(전체 거래소 리스팅)을 그대로 재현 가능 — 새로운 유동성/품질
    기준을 찾는 후속 실험용으로 남겨둠(TASKS.md), 기본 파이프라인에서는 안 씀."""
    sp500 = dt.get_index_constituents("S&P500")
    if include_full_us_market:
        nasdaq = dt.get_index_constituents("NASDAQ")
        nyse = dt.get_index_constituents("NYSE")
        amex = dt.get_index_constituents("AMEX")
        us_all = {s for s in (set(sp500) | set(nasdaq) | set(nyse) | set(amex))
                 if _looks_like_common_stock(s)}
    else:
        us_all = set(sp500)
    kospi = dt.get_index_constituents("KOSPI")
    kosdaq = dt.get_index_constituents("KOSDAQ")
    return {"US": sorted(us_all), "KR": sorted(set(kospi) | set(kosdaq))}


UNIVERSE = None  # populated at runtime by build_candidate_pool() + prefetch — see __main__


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _regime_of(date: pd.Timestamp, market: str) -> str | None:
    for name, (start, end) in dt.REGIMES[market].items():
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return name
    return None


def _regime_universe(candidate_data: dict[str, pd.DataFrame], market: str, regime: str) -> dict[str, pd.DataFrame]:
    """Point-in-time top-N universe for one regime: screened using ONLY data
    through the day before that regime starts, so no future information (not
    even from the same regime) leaks into which symbols get traded."""
    start, _ = dt.REGIMES[market][regime]
    screen_end = (pd.Timestamp(start) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ranked = dt.screen_surge_universe(
        None, market, start=CANDIDATE_START, end=screen_end,
        lookback=SCREEN_LOOKBACK, top_n=TOP_N[market],
        min_avg_dollar_vol=MIN_DOLLAR_VOL[market], universe=candidate_data,
    )
    return {s: candidate_data[s] for s in ranked.index}


def _blend_equity_curves(curves: dict[str, pd.Series], initial_equity: float = 100_000.0) -> pd.Series:
    """Equal-weight average of per-symbol daily returns, recompounded. Symbols
    missing a given date contribute a 0% return that day (approximation noted
    in QUESTIONS.md)."""
    rets = pd.DataFrame({s: c.pct_change() for s, c in curves.items()}).fillna(0.0)
    blended = rets.mean(axis=1)
    equity = initial_equity * (1 + blended).cumprod()
    equity.iloc[0] = initial_equity
    return equity


def _slice_and_metrics(trades: list[eng.Trade], equity: pd.Series, market: str,
                       regime: str, risk_pct: float = eng.DEFAULT_RISK_PCT) -> dict:
    start, end = dt.REGIMES[market][regime]
    eq_slice = equity.loc[start:end]
    regime_trades = [t for t in trades if pd.Timestamp(start) <= t.entry_date <= pd.Timestamp(end)]
    if len(eq_slice) < 2 or len(regime_trades) == 0:
        return {"n_trades": 0}
    return eng.compute_metrics(regime_trades, eq_slice, risk_pct=risk_pct,
                               initial_equity=float(eq_slice.iloc[0]))


# --------------------------------------------------------------------------- #
# Group A: strategy x market x regime tournament
# --------------------------------------------------------------------------- #

def run_single_name_cell(strategy_name: str, fn, market: str, regime: str,
                         regime_universe: dict[str, pd.DataFrame]) -> tuple[dict, dict]:
    """Backtest `fn` on this regime's point-in-time universe as ONE shared-
    capital portfolio (eng.backtest_portfolio, 2026-07-21 — QUESTIONS.md
    §16-3/§17), then slice to the regime window. Returns (result_row,
    payload) — payload carries the trades/universe so Group-B can reuse the
    winning cell without recomputing.

    2026-07-21 이전에는 종목별로 독립 백테스트(각자 무제한 자본 가정)해서 트레이드를
    사후 풀링하고 등가곡선을 사후 평균(`_blend_equity_curves`)했다 — 이제
    `backtest_portfolio`가 모든 종목이 하나의 현금 계좌를 두고 경쟁하는 진짜 포트폴리오
    시뮬레이션을 한 번에 수행하므로 그 단순화가 필요 없어짐. Group B의 베팅비율 sweep은
    (risk_pct 무관성을 이용한 부트스트랩 재사용 기법이라) 이 base_trades를 그대로
    재사용하지만, 그 무관성 가정은 원래 "종목별 독립 복리" 전제에서 나온 것이라 공유자본
    맥락에서는 근사치임 — QUESTIONS.md에 caveat 기록, 후속 정밀화는 TASKS.md."""
    if not regime_universe:
        return {"strategy": strategy_name, "market": market, "regime": regime,
               "type": "single_name", "n_trades": 0}, {}

    signals = {sym: fn(df) for sym, df in regime_universe.items()}
    all_trades, equity = eng.backtest_portfolio(regime_universe, signals, market=market,
                                                dynamic_slippage=True)
    m = _slice_and_metrics(all_trades, equity, market, regime)
    m.update({"strategy": strategy_name, "market": market, "regime": regime,
              "type": "single_name", "n_symbols": len(regime_universe)})
    return m, {"trades": all_trades, "universe": regime_universe}


def run_cross_sectional_cell(strategy_name: str, fn, market: str, regime: str,
                             regime_universe: dict[str, pd.DataFrame]) -> dict:
    """Weight-based (A3/C3) backtest on this regime's point-in-time universe,
    real per-symbol OHLC execution (P1-5). win_rate_p/expectancy now come from
    actual closed CrossSectionalTrade round-trips (pnl>0 fraction, mean
    r_like) rather than a rebalance-period portfolio-return-sign proxy — a
    real trade-level measure, though r_like (pnl_pct / realized vol at entry)
    is still only a rough analog to single-name R (no explicit per-position
    stop exists for weight strategies) — see QUESTIONS.md. p_star_nominal
    stays at 0.5 (coin-flip baseline) since there's no RR=3 analog here."""
    if not regime_universe:
        return {"strategy": strategy_name, "market": market, "regime": regime,
               "type": "cross_sectional", "n_trades": 0}

    panel = dt.close_panel(regime_universe)
    weights = fn(panel)
    equity, trades = eng.backtest_cross_sectional(regime_universe, weights, market=market)

    start, end = dt.REGIMES[market][regime]
    eq_slice = equity.loc[start:end]
    regime_trades = [t for t in trades if pd.Timestamp(start) <= t.exit_date <= pd.Timestamp(end)]
    if len(eq_slice) < 2 or not regime_trades:
        return {"strategy": strategy_name, "market": market, "regime": regime,
               "type": "cross_sectional", "n_trades": 0}

    pnls = np.array([t.pnl for t in regime_trades])
    r_likes = np.array([t.r_like for t in regime_trades if not np.isnan(t.r_like)])
    win_rate = float((pnls > 0).mean())
    max_dd, longest_dd = eng._max_drawdown(eq_slice)
    return {
        "strategy": strategy_name, "market": market, "regime": regime,
        "type": "cross_sectional", "n_trades": len(regime_trades),
        "cagr": eng._cagr(eq_slice), "sharpe": eng._sharpe(eq_slice),
        "max_drawdown": max_dd, "longest_drawdown_bars": longest_dd,
        "win_rate_p": win_rate, "p_star_nominal": 0.5,
        "p_star_realized_cost_adjusted": np.nan,
        "margin_over_p_star": win_rate - 0.5,
        "expectancy_R": float(r_likes.mean()) if len(r_likes) else np.nan,
        "risk_of_ruin": np.nan,
        "time_to_double_days": eng._time_to_double(eq_slice),
        "final_equity": float(eq_slice.iloc[-1]),
    }


def run_group_a_tournament(candidate_data: dict[str, dict[str, pd.DataFrame]]) -> tuple[pd.DataFrame, dict]:
    all_rows = []
    cell_cache = {}  # (strategy, market, regime) -> payload for single-name cells

    for market, pool in candidate_data.items():
        for regime in dt.REGIMES[market]:
            regime_universe = _regime_universe(pool, market, regime)
            print(f"  {market}/{regime}: point-in-time universe = {len(regime_universe)} symbols "
                  f"(screened as of {(pd.Timestamp(dt.REGIMES[market][regime][0]) - pd.Timedelta(days=1)).date()})")

            for name, fn in strat.SINGLE_NAME.items():
                row, payload = run_single_name_cell(name, fn, market, regime, regime_universe)
                all_rows.append(row)
                cell_cache[(name, market, regime)] = payload
            for name, fn in strat.CROSS_SECTIONAL.items():
                all_rows.append(run_cross_sectional_cell(name, fn, market, regime, regime_universe))

    results = pd.DataFrame(all_rows)
    return results, cell_cache


# --------------------------------------------------------------------------- #
# Group B: bet-size x entry-style sizing tournament on the winning single-name
# edge (§8, 2026-07-20 방향전환)
#
# 레버리지 sweep(구 B1)과 켈리 강제 사이징(구 B3)은 "레버리지는 손해, N=R/s를
# 안 바꾸고 청산위험만 키운다"는 결론이 이미 나서 폐기됐다 (CLAUDE.md §3-7,
# ALPHA_LOG.md) — 다시 돌리지 않는다. 베팅비율(risk_pct)은 순수 sweep 변수로
# 남고, 새로 진입방식(올인 vs 분할진입 2/3-way)이 축으로 추가됐다. 모든 결과는
# bootstrap_sizing_paths의 *_return_pct_of_principal 필드로 원금 환산해 report.
# --------------------------------------------------------------------------- #

RISK_FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20]
ENTRY_STYLES = [("all_in", 1), ("scaled_2way", 2), ("scaled_3way", 3)]


def pick_best_group_a_edge(results: pd.DataFrame) -> pd.Series | None:
    """Best single-name (A1/A2 only — Group B's N=R/s needs a stop-defined R,
    which cross-sectional weight strategies (A3) don't have; see QUESTIONS.md)
    cell by E[R] (기대수익률, 2026-07-20 판정기준 전환 — 구 margin_over_p_star
    랭킹 폐기), requiring the ALPHA_LOG.md §1 minimum-sample floor so a single
    lucky trade can't top the ranking."""
    candidates = results[
        (results["type"] == "single_name")
        & (results["strategy"].str.startswith("A"))
        & (results["n_trades"] >= eng.MIN_SAMPLE_OOS)
    ].copy()
    if candidates.empty:
        return None
    candidates = candidates.sort_values("expected_return_R", ascending=False)
    return candidates.iloc[0]


def run_group_b_tournament(strategy_name: str, fn, market: str, regime: str,
                           regime_universe: dict[str, pd.DataFrame],
                           base_trades: list[eng.Trade], base_p: float) -> tuple[pd.DataFrame, dict]:
    """`base_trades` (entry_tranches=1, i.e. "all_in") and every scaled-entry
    re-run come from `regime_universe` only, AND are filtered to `regime`'s
    date window — the winning Group-A cell was picked FOR that specific
    strategy/market/regime (point-in-time-screened) combo, so sizing it up on
    a different symbol set OR blending in trades from other regimes
    (backtest_single_name walks each symbol's full history for indicator
    warmup, so it naturally produces trades outside the regime window too —
    those must be dropped here) would answer a different question than "how
    should you size the edge you just found." `base_p` is kept for the
    result row's diagnostic win-rate column only (no longer feeds any sizing
    formula — Kelly is retired). Returns (result_df, trades_by_style) — the
    caller (dashboard's Monte Carlo panel) reuses trades_by_style so it
    doesn't have to re-run backtest_single_name for the entry_style it ends
    up recommending."""
    start, end = dt.REGIMES[market][regime]

    def _in_regime(trades):
        return [t for t in trades if pd.Timestamp(start) <= t.entry_date <= pd.Timestamp(end)]

    rows = []
    trades_by_style: dict[str, list[eng.Trade]] = {}

    for style_name, k in ENTRY_STYLES:
        if k == 1:
            trades_style = base_trades
        else:
            # Tranche count changes the trade list itself (different share
            # counts / avg cost basis per trade), so each entry_style needs
            # its own re-run on the real price series — unlike risk_pct,
            # which is invariant post-hoc (see bootstrap_sizing_paths docstring).
            trades_style = []
            for sym, df in regime_universe.items():
                sig = fn(df)
                t, _ = eng.backtest_single_name(df, sig, market=market, risk_pct=eng.DEFAULT_RISK_PCT,
                                                entry_tranches=k, dynamic_slippage=True)
                trades_style.extend(t)
            trades_style = _in_regime(trades_style)
        trades_by_style[style_name] = trades_style

        for rp in RISK_FRACTIONS:
            stats = eng.bootstrap_sizing_paths(trades_style, risk_pct=rp)
            stats.update({"sweep": "risk_pct_x_entry_style", "entry_style": style_name,
                          "param": rp, "n_trades": len(trades_style)})
            rows.append(stats)

    df = pd.DataFrame(rows)
    df.insert(0, "strategy", strategy_name)
    df.insert(1, "market", market)
    df.attrs["base_p"] = base_p
    return df, trades_by_style


# --------------------------------------------------------------------------- #
# Group C: risk_pct sweep across the walk-forward-validated US survivors
# (2026-07-22, 사용자 지시) — reuses Group B's bootstrap_sizing_paths machinery
# but on the 11 strategies walkforward.py already certified "생존"
# (ALPHA_LOG.md §3-0), each with its own promoted RR/ATR_MULT, rather than a
# single Group-A winner.
#
# Trade source: like Group B (run_group_b_tournament), this does NOT re-run
# the full point-in-time walk-forward rescreening (44 folds x 21 strategies,
# hours of compute) — the edge itself was already validated that way. Instead
# it screens the candidate pool ONCE (today's snapshot, `screen_surge_universe`
# as of the most recent date) and runs one full-history `backtest_portfolio`
# per strategy over 2007-2024, matching the precedent Group B already set
# (single regime-universe snapshot for sizing, not a fresh edge-validation
# pass). This does introduce mild forward-looking survivorship (today's top-40
# surge names weren't all listed/liquid across the whole 2007-2024 window) —
# fine for a SIZING exercise (bootstrap resampling of realized R-multiples),
# not a re-validation of the edge.
# --------------------------------------------------------------------------- #

SURVIVOR_PARAMS = {
    # strategy -> (rr, atr_mult). Source: ALPHA_LOG.md §3-0 최종 table (2026-07-21
    # RR=4.0 promotion campaign, §3-5/§3-7/§3-8). atr_mult omitted (None) means
    # "기본값 유지"(strategies.ATR_MULT=2.5).
    "S4_rsi2_reversion": (4.0, None),
    "S18_pre_holiday_effect": (4.0, None),
    "S16_turn_of_month": (4.0, None),
    "S10_turtle_soup_reversal": (4.0, 1.5),
    "A1_volatility_breakout": (4.0, None),
    "S8_lw_volatility_breakout": (4.0, None),
    "A2_timeseries_momentum": (4.0, None),
    "S14_adx_trend_breakout": (3.0, None),
    "S17_fibonacci_retracement_bounce": (3.0, None),
    "S13_nr7_breakout": (3.0, None),
    "S3_darvas_box": (3.0, None),
}
SURVIVOR_RISK_FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
SIZING_SWEEP_HORIZONS_MONTHS = {"1y": 12, "2y": 24}


def get_survivor_trades(market: str = "US", screen_end: str = "2024-12-30",
                        candidate_start: str = "2006-09-01",
                        end: str = "2024-12-31") -> dict[str, list[eng.Trade]]:
    """Screen the candidate pool once (as of `screen_end`) and run one
    full-history `backtest_portfolio` per SURVIVOR_PARAMS strategy. Returns
    {strategy_name: [Trade, ...]} filtered to entry_date >= 2010-01-01 (the
    US walk-forward's first_oos_start, so this pool only contains trades from
    dates the OOS validation actually covered)."""
    pools = build_candidate_pool()
    candidate_data = dt.fetch_universe(pools[market], candidate_start, end)
    ranked = dt.screen_surge_universe(
        None, market, start=candidate_start, end=screen_end,
        lookback=SCREEN_LOOKBACK, top_n=TOP_N[market],
        min_avg_dollar_vol=MIN_DOLLAR_VOL[market], universe=candidate_data)
    universe = {s: candidate_data[s] for s in ranked.index}

    trades_by_strategy = {}
    min_entry = pd.Timestamp("2010-01-01") if market == "US" else pd.Timestamp("2018-01-01")
    for name, (rr, atr_mult) in SURVIVOR_PARAMS.items():
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in universe.items()}
        trades, _ = eng.backtest_portfolio(universe, signals, market=market, rr=rr, dynamic_slippage=True)
        trades_by_strategy[name] = [t for t in trades if t.entry_date >= min_entry]
    return trades_by_strategy


def run_survivor_sizing_sweep(trades_by_strategy: dict[str, list[eng.Trade]],
                              risk_fractions: list[float] = SURVIVOR_RISK_FRACTIONS,
                              n_sims: int = 1000, full_history_years: float = 15.0) -> pd.DataFrame:
    """For each (strategy, risk_pct): runs three `bootstrap_sizing_paths` calls
    on that strategy's OWN trades — the default (n_trades = full realized
    history, for CAGR/MaxDD/practical ruin) and two horizon-specific calls
    (n_trades scaled to ~1y/~2y using the trade list's own realized
    days-per-trade) for the 1y/2y final-equity fields.

    Also adds one "COMBINED_11_SURVIVORS" row per risk_pct using
    `eng.bootstrap_multi_strategy_paths` (equal-capital-split, each strategy
    kept at its OWN real trade frequency) — **not** a naive pool of every
    strategy's R-multiples into one array. That naive approach was tried
    first and produces nonsense (ALPHA_LOG.md §3-13: it inflates the
    simulated trade frequency to the SUM of all strategies' frequencies,
    e.g. treating an 11-strategy blend as if it fires ~11x as often per unit
    time as any single strategy really does, which explodes compounding to
    absurd numbers)."""
    rows = []
    for name, trades in trades_by_strategy.items():
        valid = [t for t in trades if not np.isnan(t.r_multiple)]
        if len(valid) < 2:
            continue
        span_days = (max(t.exit_date for t in valid) - min(t.entry_date for t in valid)).days
        days_per_trade = span_days / len(valid) if span_days > 0 else np.nan

        for rp in risk_fractions:
            full = eng.bootstrap_sizing_paths(valid, risk_pct=rp, n_sims=n_sims)
            row = {
                "strategy": name, "n_trades_realized": len(valid), "risk_pct": rp,
                "median_cagr": full["cagr"],
                "median_max_drawdown": full["median_max_drawdown"],
                "risk_of_ruin": full["risk_of_ruin"],
                "practical_risk_of_ruin": full["practical_risk_of_ruin"],
                "median_return_pct_of_principal_full_history": full["median_return_pct_of_principal"],
                "mean_return_pct_of_principal_full_history": full["mean_return_pct_of_principal"],
            }
            for label, months in SIZING_SWEEP_HORIZONS_MONTHS.items():
                n_trades_h = max(1, round(months / 12 * 365 / days_per_trade)) if not np.isnan(days_per_trade) else len(valid)
                h = eng.bootstrap_sizing_paths(valid, risk_pct=rp, n_sims=n_sims, n_trades=n_trades_h)
                row[f"median_final_equity_{label}"] = h["median_final_equity"]
                row[f"mean_final_equity_{label}"] = h["mean_final_equity"]
                row[f"n_trades_simulated_{label}"] = n_trades_h
            rows.append(row)

    for rp in risk_fractions:
        full = eng.bootstrap_multi_strategy_paths(trades_by_strategy, risk_pct=rp,
                                                   years=full_history_years, n_sims=n_sims)
        if "error" in full:
            continue
        cagr = ((1 + full["median_return_pct_of_principal"]) ** (1 / full_history_years) - 1
                if full["median_return_pct_of_principal"] > -1 else np.nan)
        row = {
            "strategy": "COMBINED_11_SURVIVORS",
            "n_trades_realized": sum(full["trades_per_strategy"].values()), "risk_pct": rp,
            "median_cagr": cagr,
            "median_max_drawdown": full["median_max_drawdown"],
            "risk_of_ruin": np.nan,  # bootstrap_multi_strategy_paths only tracks the practical (DD-based) ruin metric
            "practical_risk_of_ruin": full["practical_risk_of_ruin"],
            "median_return_pct_of_principal_full_history": full["median_return_pct_of_principal"],
            "mean_return_pct_of_principal_full_history": full["mean_return_pct_of_principal"],
        }
        for label, months in SIZING_SWEEP_HORIZONS_MONTHS.items():
            h = eng.bootstrap_multi_strategy_paths(trades_by_strategy, risk_pct=rp,
                                                    years=months / 12, n_sims=n_sims)
            row[f"median_final_equity_{label}"] = h.get("median_final_equity", np.nan)
            row[f"mean_final_equity_{label}"] = h.get("mean_final_equity", np.nan)
            row[f"n_trades_simulated_{label}"] = sum(h.get("trades_per_strategy", {}).values())
        rows.append(row)

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    print("Building candidate pools (S&P500 for US, KOSPI+KOSDAQ for KR)...")
    pools = build_candidate_pool()
    for mkt, syms in pools.items():
        print(f"  {mkt}: {len(syms)} candidates")

    print("Fetching full candidate history (cached after first run)...")
    candidate_data = {mkt: dt.fetch_universe(syms, CANDIDATE_START, END) for mkt, syms in pools.items()}
    for mkt, u in candidate_data.items():
        print(f"  {mkt}: {len(u)}/{len(pools[mkt])} candidates fetched")

    print("Running Group A tournament (strategy x market x regime, point-in-time universe)...")
    results, cell_cache = run_group_a_tournament(candidate_data)
    results.to_csv("tournament_group_a.csv", index=False)
    print(results.to_string())

    best = pick_best_group_a_edge(results)
    if best is None:
        print("\nNo Group-A single-name edge cleared the min-trade-count bar; skipping Group B.")
    else:
        print(f"\nBest single-name edge for Group B: {best['strategy']} / {best['market']} "
              f"/ {best['regime']}  (E[R]={best['expected_return_R']:.4f}, n={best['n_trades']})")
        strategy_name, market, regime = best["strategy"], best["market"], best["regime"]
        fn = strat.SINGLE_NAME[strategy_name]
        payload = cell_cache[(strategy_name, market, regime)]
        start, end = dt.REGIMES[market][regime]
        base_trades = [t for t in payload["trades"]
                       if pd.Timestamp(start) <= t.entry_date <= pd.Timestamp(end)]
        base_p = len([t for t in base_trades if t.r_multiple > 0]) / len(base_trades)

        b_results, trades_by_style = run_group_b_tournament(
            strategy_name, fn, market, regime, payload["universe"], base_trades, base_p)
        b_results.to_csv("tournament_group_b.csv", index=False)
        print(b_results.to_string())

        # Monte Carlo probability-distribution panel (CLAUDE.md §10): pick the
        # sweep cell with the best median return-on-principal among cells
        # whose practical risk of ruin stays under 20% (a prudence filter —
        # otherwise the "best" cell is always the most reckless one), falling
        # back to the single lowest-ruin cell if none clear that bar.
        safe = b_results[b_results["practical_risk_of_ruin"] <= 0.20]
        pool = safe if not safe.empty else b_results
        rank_col = "median_return_pct_of_principal" if not safe.empty else "practical_risk_of_ruin"
        ascending = safe.empty  # lowest ruin if nothing cleared the 20% bar, else highest return
        best_cell = pool.sort_values(rank_col, ascending=ascending).iloc[0]
        mc = eng.bootstrap_return_distribution(
            trades_by_style[best_cell["entry_style"]], risk_pct=float(best_cell["param"]))
        mc_row = {"strategy": strategy_name, "market": market, "regime": regime,
                 "entry_style": best_cell["entry_style"], "risk_pct": float(best_cell["param"]),
                 **mc["percentiles"], "prob_profit": mc["prob_profit"],
                 "prob_loss_50pct_or_worse": mc["prob_loss_50pct_or_worse"],
                 "n_sims": mc["n_sims"], "n_trades": mc["n_trades"]}
        pd.DataFrame([mc_row]).to_csv("montecarlo_distribution.csv", index=False)
        print(f"\nMonte Carlo panel (recommended cell: {best_cell['entry_style']} @ "
              f"risk_pct={float(best_cell['param']):.2%}):")
        print(mc_row)
