"""
swing_screens.py — 2026-08-04 (사용자 지시): 4개 신규 스윙 스크리닝 전략
(RSI2+200SMA/RSI+ADX+IBS는 strategies.py S21/S22로 구현됨; 이 파일은 나머지 둘,
크로스섹션 포트폴리오 성격의 12-1 모멘텀 / 52주 신고가 근접도를 구현한다.

왜 기존 engine.backtest_cross_sectional을 재사용하지 않았나: 그 함수는 순수
weight-기반 리밸런싱만 지원한다(스탑/타겟 없음, "다음 리밸런싱까지 그대로 보유"가
유일한 청산 경로) — 이번 요청은 "각 전략의 손익비를 1:1~1:4로, 손절가는 -5~-10%로
측정"을 12-1/52주고가 스크리닝에도 적용하라는 것이라 종목별(포지션별) 스탑/타겟이
필요하다. ARCHITECTURE.md §5(letf_*.py 선례)와 같은 원칙 — 프레임이 안 맞으면
새 모듈을 만들되 engine.py의 비용모델/체결관례(t+1 시가 체결, MARKET_COSTS)는
그대로 재사용한다. 반환 타입도 `engine.Trade`로 통일해 `engine.compute_metrics`를
그대로 쓸 수 있게 한다(승률/E[R]/수익률이 전부 그 함수에서 나옴).

가중치 방식: 사용자 브리프는 "등가중 vs 시가총액가중"을 요구했으나 FDR에는 시가총액
컬럼이 없다(StockListing('S&P500')은 Symbol/Name/Sector/Industry뿐 — data.py에서
직접 확인). 시가총액 대신 거래대금(달러 볼륨) 가중을 시가총액가중의 근사치로
사용한다 — 유동성이 큰 대형주일수록 거래대금도 크다는 상관관계에 기댄 대체이지
동일한 지표는 아니다(QUESTIONS.md에 기록). 사후분석의 "시총구간별" 요구도 동일한
이유로 거래대금 3분위(tercile)로 근사한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import indicators as ind

TRADING_DAYS_PER_MONTH = 21


# --------------------------------------------------------------------------- #
# Formation / screening
# --------------------------------------------------------------------------- #

def formation_return_12_1(panel: pd.DataFrame, lookback_months: int = 12,
                          skip_months: int = 1) -> pd.DataFrame:
    """t-12mo .. t-1mo trailing return (skips the most recent `skip_months`,
    the classic Jegadeesh-Titman 12-1 formation — the skip avoids 1-month
    reversal contaminating the momentum signal). Both offsets are in TRADING
    days (21/mo approximation), computed once as a full panel so callers can
    just .loc[] it at any rebalance date with no lookahead (each row uses
    only data at/ before that row's own date)."""
    lb_days = lookback_months * TRADING_DAYS_PER_MONTH
    skip_days = skip_months * TRADING_DAYS_PER_MONTH
    far = panel.shift(lb_days)
    near = panel.shift(skip_days)
    return near / far - 1


_FREQ_MAP = {"M": "ME", "Q": "QE"}  # pandas>=2.2 renamed month/quarter-END offset aliases


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "M") -> pd.DatetimeIndex:
    """First trading day of each calendar month (freq='M') or quarter
    (freq='Q'). Uses only the calendar grid already present in `index` (no
    lookahead — this is the SAME index the strategy already has data
    through)."""
    period = index.to_series().resample(_FREQ_MAP.get(freq, freq)).first().dropna()
    return pd.DatetimeIndex(sorted(set(period.values)))


def momentum_12_1_selections(panel: pd.DataFrame, top_pct: float = 0.20,
                             freq: str = "M") -> dict[pd.Timestamp, list[str]]:
    """S23: at each rebalance date, rank the universe by trailing 12-1
    formation return and select the top `top_pct` fraction (rising-edge
    percentile screen — CLAUDE.md brief's '상위 20~30%'). Formation return at
    date d uses only price data up to d (see formation_return_12_1), so no
    lookahead across the rebalance grid."""
    formation = formation_return_12_1(panel)
    dates = rebalance_dates(panel.index, freq)
    out = {}
    for d in dates:
        if d not in formation.index:
            continue
        row = formation.loc[d].dropna()
        if row.empty:
            continue
        n_pick = max(1, int(np.ceil(len(row) * top_pct)))
        out[d] = row.nlargest(n_pick).index.tolist()
    return out


def week52_high_proximity_selections(universe: dict[str, pd.DataFrame],
                                     band_low_pct: float = 0.05, band_high_pct: float = 0.10,
                                     freq: str = "M") -> dict[pd.Timestamp, list[str]]:
    """S24: at each rebalance date, select symbols whose close sits within
    [-band_high_pct, -band_low_pct] of their trailing 252-day high (e.g.
    band_low=5%/band_high=10% -> the -5%..-10%-off-high band from the user's
    brief). 252-day high uses `.rolling(252).max()` — backward-looking only."""
    highs = {s: df["high"].rolling(252).max() for s, df in universe.items()}
    closes = {s: df["close"] for s, df in universe.items()}
    hi_panel = pd.DataFrame(highs).sort_index().ffill()
    close_panel = pd.DataFrame(closes).sort_index().ffill()
    proximity = close_panel / hi_panel - 1  # <=0, 0 = at the 52w high

    dates = rebalance_dates(close_panel.index, freq)
    out = {}
    for d in dates:
        if d not in proximity.index:
            continue
        row = proximity.loc[d].dropna()
        band = row[(row <= -band_low_pct) & (row >= -band_high_pct)]
        if not band.empty:
            out[d] = band.index.tolist()
    return out


# --------------------------------------------------------------------------- #
# Weighting schemes
# --------------------------------------------------------------------------- #

def equal_weights(selection: list[str]) -> dict[str, float]:
    if not selection:
        return {}
    w = 1.0 / len(selection)
    return {s: w for s in selection}


def dollar_volume_weights(selection: list[str], dollar_vol_row: pd.Series) -> dict[str, float]:
    """Market-cap-weight proxy (see module docstring): weight proportional to
    trailing dollar turnover among the selected names."""
    if not selection:
        return {}
    vals = dollar_vol_row.reindex(selection).clip(lower=0).fillna(0)
    total = vals.sum()
    if total <= 0:
        return equal_weights(selection)
    return (vals / total).to_dict()


# --------------------------------------------------------------------------- #
# Per-holding stop/RR backtest — shared cash pool, engine.Trade-compatible
# --------------------------------------------------------------------------- #

def backtest_periodic_selection(
    universe: dict[str, pd.DataFrame],
    selections: dict[pd.Timestamp, list[str]],
    market: str,
    weight_scheme: str = "equal",
    dollar_vol_panel: pd.DataFrame | None = None,
    stop_pct: float = 0.075,
    rr: float = 3.0,
    initial_equity: float = 100_000.0,
) -> tuple[list[eng.Trade], pd.Series]:
    """
    Walks every symbol's calendar together (like engine.backtest_portfolio),
    sharing ONE cash pool. A position opened at a rebalance date gets its own
    hard stop (stop_pct% below entry) and target (rr*stop_pct% above entry) —
    exactly the engine's t-signal/t+1-open-fill convention, except here the
    "signal" IS the rebalance date itself (selection already decided using
    only data through that date, see momentum_12_1_selections /
    week52_high_proximity_selections) so the fill is that SAME date's open
    (one bar earlier than the entry-t-1/fill-t single-name convention, since
    there's no separate prior-bar signal here — the rebalance date already
    IS "today, act now").

    Exit priority per open position, each subsequent bar (mirrors
    engine.backtest_single_name): gap through stop -> stop&target same bar
    (stop wins) -> stop -> target -> still open at the NEXT rebalance date
    when it's no longer in the new selection -> exit at that date's open
    (exit_reason="rebalance_rotate_out"). A name that stays selected across
    consecutive rebalances is simply left alone (stop/target from its
    ORIGINAL entry are not reset) rather than forced through a round-trip
    every period — truer to how the strategy is actually run, and it means
    holding periods are naturally variable-length rather than fixed at one
    rebalance interval.
    """
    costs = dt.MARKET_COSTS[market]
    commission, sell_tax, slippage = costs["commission"], costs["sell_tax"], costs["slippage"]

    symbols = sorted(universe.keys())
    master_index = pd.DatetimeIndex(sorted(set().union(*(df.index for df in universe.values()))))
    open_p = pd.DataFrame({s: universe[s]["open"].reindex(master_index) for s in symbols})
    high_p = pd.DataFrame({s: universe[s]["high"].reindex(master_index) for s in symbols})
    low_p = pd.DataFrame({s: universe[s]["low"].reindex(master_index) for s in symbols})
    close_p = pd.DataFrame({s: universe[s]["close"].reindex(master_index) for s in symbols})

    reb_dates = sorted(selections.keys())
    reb_set = set(reb_dates)

    cash = initial_equity
    positions: dict[str, dict] = {}
    trades: list[eng.Trade] = []
    equity_curve = pd.Series(index=master_index, dtype=float)

    def _fill(raw: float, side: str) -> float:
        return raw * (1 + slippage) if side == "buy" else raw * (1 - slippage)

    def _close_position(sym: str, date: pd.Timestamp, exit_price: float, reason: str):
        nonlocal cash
        pos = positions.pop(sym)
        shares = pos["shares"]
        entry_cost = shares * pos["entry_price"] * (1 + commission)
        sell_proceeds = shares * exit_price * (1 - commission - sell_tax)
        pnl = sell_proceeds - entry_cost
        cash += sell_proceeds
        r_multiple = pnl / pos["risk_dollars"] if pos["risk_dollars"] else np.nan
        trades.append(eng.Trade(
            entry_date=pos["entry_date"], exit_date=date,
            entry_price=pos["entry_price"], exit_price=exit_price,
            stop_level=pos["stop_level"], target_level=pos["target_level"],
            shares=shares, leverage=1.0, pnl=pnl, r_multiple=r_multiple,
            exit_reason=reason, equity_after=cash, symbol=sym,
        ))

    for i, date in enumerate(master_index):
        # 1) exit checks for every open position, today's bar
        for sym in list(positions):
            o, h, l = open_p.at[date, sym], high_p.at[date, sym], low_p.at[date, sym]
            if pd.isna(o) or pd.isna(h) or pd.isna(l):
                continue
            pos = positions[sym]
            stop, target = pos["stop_level"], pos["target_level"]
            exit_price, reason = None, None
            if o <= stop:
                exit_price, reason = _fill(o, "sell"), "gap_stop"
            elif o >= target:
                exit_price, reason = _fill(o, "sell"), "gap_target"
            elif l <= stop and h >= target:
                exit_price, reason = _fill(stop, "sell"), "stop"
            elif l <= stop:
                exit_price, reason = _fill(stop, "sell"), "stop"
            elif h >= target:
                exit_price, reason = _fill(target, "sell"), "target"
            if exit_price is not None:
                _close_position(sym, date, exit_price, reason)

        # 2) rebalance: rotate out names no longer selected, then buy new picks
        if date in reb_set:
            selection = selections[date]
            sel_set = set(selection)
            for sym in list(positions):
                if sym not in sel_set:
                    o = open_p.at[date, sym]
                    if not pd.isna(o):
                        _close_position(sym, date, _fill(o, "sell"), "rebalance_rotate_out")

            if weight_scheme == "equal":
                weights = equal_weights(selection)
            elif weight_scheme == "dollar_vol":
                dv_row = dollar_vol_panel.loc[date] if dollar_vol_panel is not None and date in dollar_vol_panel.index else pd.Series(dtype=float)
                weights = dollar_volume_weights(selection, dv_row)
            else:
                raise ValueError(f"unknown weight_scheme {weight_scheme!r}")

            port_value = cash + sum(
                positions[s]["shares"] * close_p.at[date, s] for s in positions
                if not pd.isna(close_p.at[date, s])
            )
            for sym, w in weights.items():
                if sym in positions or w <= 0:
                    continue
                o = open_p.at[date, sym]
                if pd.isna(o) or o <= 0:
                    continue
                entry_fill = _fill(o, "buy")
                stop_level = entry_fill * (1 - stop_pct)
                target_level = entry_fill * (1 + rr * stop_pct)
                alloc = min(w * port_value, cash)
                if alloc <= 0:
                    continue
                shares = alloc / (entry_fill * (1 + commission))
                cost = shares * entry_fill * (1 + commission)
                if cost > cash or shares <= 0:
                    continue
                cash -= cost
                positions[sym] = dict(
                    entry_date=date, entry_price=entry_fill, shares=shares,
                    stop_level=stop_level, target_level=target_level,
                    risk_dollars=shares * (entry_fill - stop_level),
                )

        mtm = cash + sum(
            positions[s]["shares"] * close_p.at[date, s] for s in positions
            if not pd.isna(close_p.at[date, s])
        )
        equity_curve.iloc[i] = mtm

    equity_curve = equity_curve.ffill().fillna(initial_equity)
    return trades, equity_curve
