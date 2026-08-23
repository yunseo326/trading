"""
engine.py — backtester: full cost model, gap-aware ATR stops, R:R 3:1 targets,
pluggable sizing overlay (fixed-fractional / leverage / partial-Kelly), and
performance metrics including bootstrap probability of ruin.

Two backtest entry points, mirroring strategies.py's two signal interfaces:

    backtest_single_name(df, signals, market, ...)      -> A1/A2/C1/C2
    backtest_cross_sectional(universe, weights, market, ...) -> A3/C3

Both are cost-inclusive per CLAUDE.md 고정 규칙 #1 (data.MARKET_COSTS, no exceptions)
and fill at t+1 (no lookahead, 고정 규칙 #6). Position sizing is always
risk-based off the CURRENT (compounding) equity: N = R/s, R = equity * risk_pct
(고정 규칙 §6 수식 앵커) — leverage does not change N, it only changes how close a
price move gets to triggering a broker maintenance-margin call (liquidation),
per CLAUDE.md §8's B1 hypothesis. The liquidation price uses a real broker
maintenance-margin formula (P1-4, MAINTENANCE_MARGIN=25% default, FINRA/Reg-T
minimum) rather than the crypto-perpetual "100%-of-margin-lost" convention this
project originally ported from (§5) — see backtest_single_name's docstring for
the derivation, and QUESTIONS.md for what's still simplified (e.g. no
asset-specific margin requirement, no forced-sale slippage beyond the normal
model).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as _stats

import data as dt
import indicators as ind

RR = 3.0  # 2026-07-20부터 고정값 아님 — 기본값일 뿐, 실험 그리드로 sweep 대상 (CLAUDE.md §3-3)
DEFAULT_RISK_PCT = 0.01  # 마찬가지로 기본값일 뿐 — 베팅비율은 순수 sweep 변수 (CLAUDE.md §3-7)
MAX_HOLD_BARS = 60  # housekeeping exit if neither stop nor target fires — see QUESTIONS.md
MIN_SAMPLE_OOS = 30  # QUESTIONS.md §12-2: 최소 표본 방어선(임시), ALPHA_LOG.md §1 근거

# P1-4: realistic broker maintenance-margin rate (FINRA/Reg-T federal minimum
# is 25%; many brokers run 30-40% on volatile names — 25% is the defensible
# floor default). Replaces the old crypto-perpetual-style "100% of margin"
# liquidation assumption (that was the mm=0 special case of the formula below).
MAINTENANCE_MARGIN = 0.25
PRACTICAL_RUIN_DD = 0.90  # "실질적 파산": MaxDD beyond this is ruin in all but name

# 2026-08-08 사이징버그 수정(QUESTIONS.md §35/§37, 다른 세션이 S25/S26에서 발견,
# S21/S22 재현 확인 — ALPHA_LOG.md §8-5): stop_level은 신호봉(entry-1) 종가 기준으로
# 고정되는데, 신호봉과 체결일(t+1 시가) 사이에 극단적 변동성이 끼면 entry_fill이
# 우연히 stop_level에 바짝 붙어(stop_dist_pct가 의도한 stop_pct가 아니라 1~2%
# 미만으로 압축) `shares = risk_dollars/stop_dist` 사이징이 수십~수백 배로 부풀 수
# 있다(실측 사례: META 2024-08-05 R=+588.5, TSLA 2020-02-28 R=+41.7 등 — 전부
# 역사적으로 알려진 급변동일과 일치). entry_fill<=stop_level(완전 갭관통)은 이미
# "degenerate, 트레이드 무효"로 처리돼 있었으니, 그 경계값 바로 위(스탑거리가
# 명목상 stop_pct보다 훨씬 압축된 구간)도 같은 원칙으로 처리한다 — 실전이라면
# 이런 우연한 근접을 "그날의 진짜 리스크 단위"로 삼아 왕창 베팅하지 않고 트레이드를
# 건너뛸 것이다. 임계값 2%는 s25_s26_capacity.py가 사후분석에서 이미 검증적으로
# 채택한 값을 엔진 레벨로 승격한 것(QUESTIONS.md §35).
MIN_STOP_DIST_PCT = 0.02


# --------------------------------------------------------------------------- #
# Single-name backtest (A1, A2, C1, C2)
# --------------------------------------------------------------------------- #

@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    stop_level: float
    target_level: float
    shares: float
    leverage: float
    pnl: float
    r_multiple: float          # pnl / (equity risked on entry), i.e. realized R
    exit_reason: str           # "stop" | "target" | "gap_stop" | "gap_target" | "time" | "liquidation"
    equity_after: float
    symbol: str = ""           # 2026-08-04: which name this trade was in ("" for
                                # backtest_single_name's default — caller already
                                # knows, since it only ever sees one symbol per call;
                                # backtest_portfolio always fills it in, needed for
                                # post-hoc per-symbol slicing, e.g. dollar-volume
                                # tercile sub-analysis — QUESTIONS.md 2026-08-04)


def _fill_price(raw_price: float, side: str, slippage: float) -> float:
    """side='buy' worsens (higher) price by slippage; side='sell' worsens (lower)."""
    return raw_price * (1 + slippage) if side == "buy" else raw_price * (1 - slippage)


def backtest_single_name(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    market: str,
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    leverage: float = 1.0,
    rr: float = RR,
    max_hold_bars: int = MAX_HOLD_BARS,
    dynamic_slippage: bool = False,
    maintenance_margin: float = MAINTENANCE_MARGIN,
    entry_tranches: int = 1,
    replace_with_better: bool = False,
    symbol: str = "",
) -> tuple[list[Trade], pd.Series]:
    """
    Walk `df` bar by bar. On an `entry` signal at bar t (t's close already
    baked into the signal by strategies.py), fill at t+1's open. Position
    sizing uses CURRENT equity (compounding, required for the Kelly overlay
    in §8 B3 to mean anything): N = (equity * risk_pct) / (entry_fill - stop_level).

    Exit priority each bar once a position is open (checked in this order):
      1. open gaps through the stop  -> exit at open (worst case, gap risk realized)
      2. rule-based `exit_signal` fired on the PRIOR bar's close (see below) -> exit at open
      3. open gaps through the target -> exit at open (best case)
      4. both stop and target touched intrabar (no gap) -> conservative: stop first
      5. only stop touched intrabar -> exit at stop_level
      6. only target touched intrabar -> exit at target_level
      7. max_hold_bars elapsed with no exit -> exit at that bar's close

    `signals["exit_signal"]` (2026-08-04, optional column — every existing
    caller omits it and gets byte-identical behavior to before): a bool
    series meaning "this strategy's own rule says close the position",
    e.g. Connors RSI(2)'s 5-day-SMA reclaim, a 200-SMA breakdown, or IBS
    re-rising above a threshold (CLAUDE.md 2026-08-04 request — RSI(2)+200SMA
    and RSI+ADX+IBS screens have bespoke exit rules that don't fit the
    uniform ATR-stop/RR-target model the other 20 strategies share). Read at
    bar i-1 (same t-close-signal/t+1-open-fill convention as `entry`) and
    exits at bar i's open with `exit_reason="rule"` — checked after the hard
    stop (a real risk-loss protection always wins) but before the profit
    target, so a strategy's own designed exit can still capture a partial
    winner even on a bar that would also have hit the RR target intrabar.

    Costs (data.MARKET_COSTS[market]): commission both sides, slippage both
    sides, KR sell tax on the SELL side only (고정 규칙 #1). Leverage does not
    change N; a long is marked "liquidation" if the bar's low breaches the
    broker maintenance-margin call price (P1-4):

        liq_level = entry_fill * (1 - 1/leverage) / (1 - maintenance_margin)

    Derivation: posted margin = N*entry/leverage, debt = N*entry*(1-1/leverage);
    mark-to-market equity in the position at price P is N*(P - entry*(1-1/leverage));
    liquidation triggers when that equity / current notional (N*P) falls below
    `maintenance_margin`. Solving for P gives the formula above — it collapses
    to the naive "100%-of-margin-lost" crypto-perpetual convention this project
    ported from (§5) exactly when maintenance_margin=0. At maintenance_margin=0.25
    (FINRA/Reg-T minimum), leverage beyond 1/0.25=4x is under-margined from the
    moment the trade opens (any adverse tick liquidates almost immediately) —
    that is not a bug, it is the honest real-broker consequence of the leverage
    sweep CLAUDE.md §8 asks for testing at up to 20x.

    `dynamic_slippage=True` (P1-3) replaces the flat MARKET_COSTS slippage
    with data.dynamic_slippage_pct() driven by each bar's trailing 20-day
    dollar volume (indicators.dollar_volume_ma, already lookahead-safe) —
    thin names get charged materially more than the flat placeholder rate.

    `entry_tranches` (2026-07-20, 고정 규칙 §3-7 분할진입 실험): when >1, a
    single entry signal is built up over up to `entry_tranches` consecutive
    bars instead of filled all at once ("전액 베팅" vs "분할 진입" — a
    different axis from leverage, not to be confused with pyramiding into a
    winning position). `stop_level` stays fixed at the value the ORIGINAL
    signal set; `target_level` is fixed from the FIRST tranche's fill price
    (entry_fill_1 + rr*stop_dist_1) so later tranches don't keep resetting
    the target. Each tranche risks `risk_pct/entry_tranches` of equity at
    that tranche's own stop distance; the running position's cost basis is a
    share-weighted average. If price gaps through `stop_level` before the
    position is fully built, remaining tranches are skipped (the shares
    already held are still managed normally) — a deliberate simplification
    over waiting for a fresh signal.

    `replace_with_better=True` (2026-07-20, 고정 규칙 §3-4 "더 좋은 기회로
    교체"): while a position is open, if a FRESH entry signal fires on this
    SAME symbol (this function only ever sees one symbol) with a tighter
    stop distance — implying a materially better risk:reward setup than the
    one currently held (stop_dist_pct at least 10% tighter) — the open
    position is closed at that bar's open (exit_reason="replaced") and the
    new signal is opened in its place using the same tranche logic above.
    This is scoped to same-symbol replacement, not a portfolio-level
    capital-reallocation engine across symbols (deferred, see TASKS.md).

    Returns (trades, equity_curve). equity_curve is indexed on every bar in
    `df` (forward-filled between trade-closing events) so callers can compute
    time-series metrics (Sharpe, MaxDD) without re-deriving bar dates.
    """
    costs = dt.MARKET_COSTS[market]
    commission, sell_tax, flat_slippage = costs["commission"], costs["sell_tax"], costs["slippage"]

    if dynamic_slippage:
        adv = ind.dollar_volume_ma(df, period=20)
        slippage_series = adv.apply(lambda v: dt.dynamic_slippage_pct(v, market)).to_numpy()
    else:
        slippage_series = None

    def slip_at(i: int) -> float:
        return float(slippage_series[i]) if slippage_series is not None else flat_slippage

    trades: list[Trade] = []
    equity = initial_equity
    equity_curve = pd.Series(index=df.index, dtype=float)

    has_exit_signal = "exit_signal" in signals.columns
    exit_signal_arr = signals["exit_signal"].to_numpy() if has_exit_signal else None

    def rule_exit_due(i: int) -> bool:
        return bool(has_exit_signal and i >= 1 and bool(exit_signal_arr[i - 1]))

    open_pos = None  # dict with entry_idx, cost_basis_sum, total_shares, stop_level, target_level, risk_dollars, ...
    dates = df.index
    n = len(df)
    k_tranches = max(1, int(entry_tranches))

    def _open_first_tranche(idx: int, cur_equity: float, stop_level: float, entry_fill: float) -> dict | None:
        """Fill tranche 1 of up to k_tranches; fixes stop_level and target_level
        for the whole position. Returns None if degenerate (gapped through stop)."""
        if entry_fill <= stop_level:
            return None
        stop_dist = entry_fill - stop_level
        if stop_dist / entry_fill < MIN_STOP_DIST_PCT:
            return None  # 신호봉-체결일 갭으로 스탑거리 압축 — 사이징 폭주 방지 (위 §35/§37)
        risk_dollars_total = cur_equity * risk_pct
        shares = (risk_dollars_total / k_tranches) / stop_dist
        entry_cost = shares * entry_fill * (1 + commission)
        if entry_cost * k_tranches > cur_equity * leverage:
            # Not enough buying power for the full intended build -> cap this tranche.
            shares = (cur_equity * leverage / k_tranches) / (entry_fill * (1 + commission))
        target_level = entry_fill + rr * stop_dist
        liq_level = (entry_fill * (1 - 1.0 / leverage) / (1 - maintenance_margin)
                    if leverage > 1 else -np.inf)
        return dict(
            entry_idx=idx, entry_date=dates[idx],
            stop_level=stop_level, target_level=target_level, liq_level=liq_level,
            total_shares=shares, cost_basis_sum=shares * entry_fill,
            risk_dollars=shares * stop_dist,
            risk_dollars_per_tranche=risk_dollars_total / k_tranches,
            tranches_filled=1, tranches_target=k_tranches,
        )

    i = 0
    while i < n:
        equity_curve.iloc[i] = equity

        if open_pos is None:
            # Can we open on this bar? Signal formed on bar i-1's close, filled
            # at bar i's open (i.e. signals.iloc[i-1]['entry']==1 -> enter at df.iloc[i]).
            if i >= 1 and signals["entry"].iloc[i - 1] == 1 and not np.isnan(signals["stop_price"].iloc[i - 1]):
                stop_level = float(signals["stop_price"].iloc[i - 1])
                entry_fill = _fill_price(df["open"].iloc[i], "buy", slip_at(i))
                open_pos = _open_first_tranche(i, equity, stop_level, entry_fill)
                # Degenerate case (gapped through the stop before the trade even
                # opens) intentionally skips this signal rather than sizing a
                # position with non-positive risk-per-share.
            i += 1
            continue

        # We have an open position — first, "더 좋은 기회로 교체" (§3-4): a
        # fresh same-symbol signal with a meaningfully tighter stop replaces
        # the current position outright, closed+reopened at this bar's open.
        replaced = False
        if replace_with_better and i >= 1 and signals["entry"].iloc[i - 1] == 1 \
                and not np.isnan(signals["stop_price"].iloc[i - 1]):
            cand_stop = float(signals["stop_price"].iloc[i - 1])
            cand_entry_fill = _fill_price(df["open"].iloc[i], "buy", slip_at(i))
            if cand_entry_fill > cand_stop:
                cand_stop_pct = (cand_entry_fill - cand_stop) / cand_entry_fill
                cur_avg_price = open_pos["cost_basis_sum"] / open_pos["total_shares"]
                cur_stop_pct = (cur_avg_price - open_pos["stop_level"]) / cur_avg_price
                if cand_stop_pct < cur_stop_pct * 0.9:  # >=10% tighter = "meaningfully better"
                    exit_price = _fill_price(df["open"].iloc[i], "sell", slip_at(i))
                    shares = open_pos["total_shares"]
                    entry_cost = open_pos["cost_basis_sum"] * (1 + commission)
                    sell_proceeds = shares * exit_price * (1 - commission - sell_tax)
                    pnl = sell_proceeds - entry_cost
                    equity += pnl
                    r_multiple = pnl / open_pos["risk_dollars"] if open_pos["risk_dollars"] else np.nan
                    trades.append(Trade(
                        entry_date=open_pos["entry_date"], exit_date=dates[i],
                        entry_price=cur_avg_price, exit_price=exit_price,
                        stop_level=open_pos["stop_level"], target_level=open_pos["target_level"],
                        shares=shares, leverage=leverage, pnl=pnl, r_multiple=r_multiple,
                        exit_reason="replaced", equity_after=equity, symbol=symbol,
                    ))
                    open_pos = None
                    if equity > 0:
                        open_pos = _open_first_tranche(i, equity, cand_stop, cand_entry_fill)
                    replaced = True

        if replaced and open_pos is None:
            # Ruined mid-replacement (equity hit 0 on the close-out) -> stop.
            equity = 0.0
            equity_curve.iloc[i] = equity
            equity_curve.iloc[i:] = 0.0
            break
        if replaced:
            i += 1
            continue

        bar = df.iloc[i]

        # Split-entry build-out: add the next tranche at this bar's open,
        # unless price already gapped through the stop (then stop building —
        # the shares already held are still managed normally below).
        if open_pos["tranches_filled"] < open_pos["tranches_target"]:
            if bar["open"] > open_pos["stop_level"]:
                t_entry_fill = _fill_price(bar["open"], "buy", slip_at(i))
                t_stop_dist = t_entry_fill - open_pos["stop_level"]
                if t_stop_dist > 0 and t_stop_dist / t_entry_fill >= MIN_STOP_DIST_PCT:
                    t_shares = open_pos["risk_dollars_per_tranche"] / t_stop_dist
                    t_cost = t_shares * t_entry_fill * (1 + commission)
                    if t_cost <= equity * leverage:
                        open_pos["total_shares"] += t_shares
                        open_pos["cost_basis_sum"] += t_shares * t_entry_fill
                        open_pos["risk_dollars"] += t_shares * t_stop_dist
                    open_pos["tranches_filled"] += 1
            else:
                open_pos["tranches_target"] = open_pos["tranches_filled"]

        exit_price = None
        exit_reason = None

        # Liquidation check takes priority over the strategy's own stop: it
        # represents the broker force-closing the position regardless of
        # where the ATR stop sits.
        if leverage > 1 and bar["low"] <= open_pos["liq_level"]:
            exit_price = _fill_price(min(bar["open"], open_pos["liq_level"]), "sell", slip_at(i))
            exit_reason = "liquidation"
        elif bar["open"] <= open_pos["stop_level"]:
            exit_price = _fill_price(bar["open"], "sell", slip_at(i))
            exit_reason = "gap_stop"
        elif rule_exit_due(i):
            exit_price = _fill_price(bar["open"], "sell", slip_at(i))
            exit_reason = "rule"
        elif bar["open"] >= open_pos["target_level"]:
            exit_price = _fill_price(bar["open"], "sell", slip_at(i))
            exit_reason = "gap_target"
        elif bar["low"] <= open_pos["stop_level"] and bar["high"] >= open_pos["target_level"]:
            exit_price = _fill_price(open_pos["stop_level"], "sell", slip_at(i))
            exit_reason = "stop"
        elif bar["low"] <= open_pos["stop_level"]:
            exit_price = _fill_price(open_pos["stop_level"], "sell", slip_at(i))
            exit_reason = "stop"
        elif bar["high"] >= open_pos["target_level"]:
            exit_price = _fill_price(open_pos["target_level"], "sell", slip_at(i))
            exit_reason = "target"
        elif i - open_pos["entry_idx"] >= max_hold_bars:
            exit_price = _fill_price(bar["close"], "sell", slip_at(i))
            exit_reason = "time"

        if exit_price is not None:
            shares = open_pos["total_shares"]
            avg_entry_price = open_pos["cost_basis_sum"] / shares
            entry_cost = open_pos["cost_basis_sum"] * (1 + commission)
            sell_proceeds = shares * exit_price * (1 - commission - sell_tax)
            pnl = sell_proceeds - entry_cost
            equity += pnl
            r_multiple = pnl / open_pos["risk_dollars"] if open_pos["risk_dollars"] else np.nan
            trades.append(Trade(
                entry_date=open_pos["entry_date"], exit_date=dates[i],
                entry_price=avg_entry_price, exit_price=exit_price,
                stop_level=open_pos["stop_level"], target_level=open_pos["target_level"],
                shares=shares, leverage=leverage, pnl=pnl, r_multiple=r_multiple,
                exit_reason=exit_reason, equity_after=equity, symbol=symbol,
            ))
            open_pos = None
            if equity <= 0:
                equity = 0.0
                equity_curve.iloc[i] = equity
                # Ruined: no capital left to size further trades.
                equity_curve.iloc[i:] = 0.0
                break

        i += 1

    equity_curve = equity_curve.ffill().fillna(initial_equity)
    return trades, equity_curve


# --------------------------------------------------------------------------- #
# Portfolio-level shared-capital backtest — 2026-07-21 (사용자 지시, QUESTIONS.md §16-3/§17)
# --------------------------------------------------------------------------- #

def backtest_portfolio(
    universe: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    market: str,
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    rr: float = RR,
    max_hold_bars: int = MAX_HOLD_BARS,
    dynamic_slippage: bool = False,
    entry_tranches: int = 1,
    use_chandelier_exit: bool = False,
    chandelier_mult: float = 3.0,
    chandelier_period: int = 22,
    trailing_ma_period: int | None = None,
    single_name_cap_pct: float | None = None,
    portfolio_heat_cap_pct: float | None = None,
) -> tuple[list[Trade], pd.Series]:
    """
    Multi-symbol portfolio simulation sharing ONE cash pool — unlike
    `backtest_single_name`, which backtests each symbol independently (as if
    it had its own unlimited separate account) and lets callers pool the
    resulting trades post-hoc, this walks every symbol's signals together in
    calendar order so that capital already committed to open positions is
    correctly reflected in every subsequent sizing decision:

        risk_dollars = CASH(현재 가용 현금, 열린 포지션에 묶이지 않은 금액) * risk_pct

    i.e. position size is a fraction of FREE capital, not of total equity
    (cash + mark-to-market value of open positions). The more capital is
    already tied up in open positions, the smaller `cash` is, and the smaller
    every subsequent new position gets — with no leverage, running out of
    cash naturally blocks further entries rather than requiring an explicit
    concurrent-position cap. This directly fixes the gap the old
    per-symbol-independent approach had: pooling trades from N separately-
    backtested symbols implicitly assumes N separate unlimited accounts, so
    it never accounts for one position's capital reducing what's available
    for another.

    Each calendar day (the union of every symbol's own index): (1) exits are
    processed FIRST for every open position (same stop/target/gap/time-based
    logic as `backtest_single_name`), freeing cash that's immediately
    reusable the same day; (2) THEN fresh entries are processed for symbols
    without an open position, in a fixed alphabetical order — a deterministic
    stand-in for a same-day capital-priority rule (the strategy signal
    interface doesn't carry a signal-strength score to rank on; documented
    simplification, see QUESTIONS.md §17).

    Known limitations vs `backtest_single_name` (kept for this first version
    to bound scope — see TASKS.md): no `replace_with_better` support (that
    logic was same-symbol-only; generalizing it to a multi-symbol capital
    reallocation decision is out of scope here), no leverage (consistent with
    고정 규칙 §3-7's leverage-sweep retirement — always effectively 1x).

    `use_chandelier_exit=True` (2026-07-21, 사용자 지시 — "예측 대신 대응하는 방식"):
    replaces the fixed RR-target exit with Charles Le Beau's Chandelier Exit,
    a purely REACTIVE trailing stop that only ever ratchets favorably (never
    anticipates a target level in advance — it just follows the highest high
    reached SINCE entry, at a fixed ATR distance below it, tightening the
    leash only as the trade actually proves itself):

        stop_level = max(stop_level, highest_high_since_entry - chandelier_mult * ATR(chandelier_period))

    `target_level` is disabled (set to +inf) in this mode — there's no fixed
    profit target to anticipate; the position rides the trend until price
    actually reverses enough to hit the trailing stop, or `max_hold_bars`.
    `rr` is ignored when this mode is on.

    `trailing_ma_period=N` (2026-08-05, 급등주 모멘텀 브리프 — "추적 손절에
    사용할 이동평균 기간"): alternative trailing-stop mode to the chandelier
    exit above, ratcheting the stop up to the N-day SMA of close instead of
    an ATR-multiple off the highest high:

        stop_level = max(stop_level, SMA_N(close) as of the PRIOR bar)

    Same "only ever rises, never lowers, uses yesterday's value only" no-
    lookahead discipline as the chandelier branch, and likewise disables the
    fixed RR target (target_level=+inf, `rr` ignored) — a trailing-stop exit
    and a fixed take-profit target are two different exit philosophies the
    brief asks to compare, not to combine in the same run. Mutually
    exclusive with `use_chandelier_exit` (raises ValueError if both are set)
    — pick one trailing-stop mode per backtest call.

    `single_name_cap_pct` (브리프 §3.2 "포지션_비중이 단일 종목 상한선을
    넘으면 상한선으로 캡"): caps a new position's intended total cost
    (across all `entry_tranches`) at `single_name_cap_pct` of the CURRENT
    total portfolio value (cash + mark-to-market of open positions, same
    valuation `_portfolio_value` uses for the end-of-day equity curve) —
    shrinks `shares` if the risk-based size would exceed it, same shrink
    pattern already used for the cash-affordability check just above it.

    `portfolio_heat_cap_pct` (브리프 §3.2 "포트폴리오 히트... 상한선...
    초과 시 개별 트레이드당 리스크%를 자동으로 축소"): caps the SUM of
    `risk_dollars` across all currently-open positions plus this new one at
    `portfolio_heat_cap_pct` of current total portfolio value. When opening
    a new position, the remaining heat budget
    (`cap*port_value - sum(open risk_dollars)`) directly scales down THIS
    trade's `risk_dollars_total` (hence its `risk_pct` is effectively
    reduced, never increased) — if the budget is already exhausted (<=0),
    the entry is skipped entirely rather than opened at zero size. Because
    every position is sized off free cash already (no leverage), 5 positions
    can never sum past 100% of capital structurally — this cap addresses the
    SEPARATE, tighter risk-of-simultaneous-stops concern the brief raises
    (e.g. 5 names x 2% risk = 10% > an 6-8% heat ceiling).

    Returns (trades, equity_curve). equity_curve = cash + mark-to-market
    value of open positions (at that day's close, or at cost basis if a
    symbol has no bar that day), recorded once per date in the master index.
    """
    if use_chandelier_exit and trailing_ma_period is not None:
        raise ValueError("use_chandelier_exit and trailing_ma_period are mutually exclusive "
                         "trailing-stop modes — pick one per backtest call")

    costs = dt.MARKET_COSTS[market]
    commission, sell_tax, flat_slippage = costs["commission"], costs["sell_tax"], costs["slippage"]

    master_index = pd.DatetimeIndex(sorted(set().union(*(df.index for df in universe.values()))))

    atr_series: dict[str, pd.Series] = {}
    if use_chandelier_exit:
        for sym, df in universe.items():
            atr_series[sym] = ind.atr(df, period=chandelier_period)

    ma_series: dict[str, pd.Series] = {}
    if trailing_ma_period is not None:
        for sym, df in universe.items():
            ma_series[sym] = df["close"].rolling(trailing_ma_period).mean()

    slippage_series: dict[str, pd.Series] = {}
    if dynamic_slippage:
        for sym, df in universe.items():
            adv = ind.dollar_volume_ma(df, period=20)
            slippage_series[sym] = adv.apply(lambda v: dt.dynamic_slippage_pct(v, market))

    def slip_at(sym: str, date) -> float:
        if dynamic_slippage:
            v = slippage_series[sym].get(date, np.nan)
            if not np.isnan(v):
                return float(v)
        return flat_slippage

    cash = initial_equity
    open_positions: dict[str, dict] = {}
    trades: list[Trade] = []
    equity_curve = pd.Series(index=master_index, dtype=float)
    k_tranches = max(1, int(entry_tranches))
    symbols_sorted = sorted(universe.keys())

    def _portfolio_value(date) -> float:
        """cash + mark-to-market of every open position, same valuation the
        end-of-day equity curve uses (step 3 below) — used mid-day by the
        single-name/portfolio-heat caps so they scale off a live total, not
        a stale prior-day snapshot."""
        val = cash
        for sym2, pos2 in open_positions.items():
            df2 = universe[sym2]
            if date in df2.index:
                val += pos2["total_shares"] * df2.loc[date, "close"]
            else:
                val += pos2["total_shares"] * (pos2["cost_basis_sum"] / pos2["total_shares"])
        return val

    for date in master_index:
        # Snapshot BEFORE exits: a symbol that closes today must NOT also be
        # eligible to re-enter today (backtest_single_name's while-loop never
        # checks entry and exit for the same symbol on the same bar — entry
        # is only evaluated when flat at the START of that bar; matching that
        # here, else a same-day exit+re-entry cycle can fire that single-name
        # structurally can't, silently changing trade counts/timing).
        flat_before_today = [sym for sym in symbols_sorted if sym not in open_positions]

        # 1) Exits first, so same-day freed cash is reusable by step 2 below.
        for sym in list(open_positions.keys()):
            df = universe[sym]
            if date not in df.index:
                continue
            pos = open_positions[sym]
            bar = df.loc[date]
            i = df.index.get_loc(date)
            slip = slip_at(sym, date)
            exit_price = exit_reason = None

            # Chandelier trailing stop: ratchet up using YESTERDAY's high/ATR
            # only (never today's — that would be lookahead, same convention
            # as the entry stop being set from the signal bar's own close).
            # Only ever moves up, matching Le Beau's "never lowers" rule.
            if use_chandelier_exit and i > pos["entry_idx"]:
                prev_high = df["high"].iloc[i - 1]
                pos["highest_high_since_entry"] = max(pos["highest_high_since_entry"], prev_high)
                prev_atr = atr_series[sym].iloc[i - 1]
                if not np.isnan(prev_atr):
                    candidate_stop = pos["highest_high_since_entry"] - chandelier_mult * prev_atr
                    pos["stop_level"] = max(pos["stop_level"], candidate_stop)

            # MA trailing stop (2026-08-05): ratchet the stop up to yesterday's
            # N-day SMA of close — never lowers, never looks at today's own bar.
            if trailing_ma_period is not None and i > pos["entry_idx"]:
                prev_ma = ma_series[sym].iloc[i - 1]
                if not np.isnan(prev_ma):
                    pos["stop_level"] = max(pos["stop_level"], prev_ma)

            if bar["open"] <= pos["stop_level"]:
                exit_price, exit_reason = _fill_price(bar["open"], "sell", slip), "gap_stop"
            elif bar["open"] >= pos["target_level"]:
                exit_price, exit_reason = _fill_price(bar["open"], "sell", slip), "gap_target"
            elif bar["low"] <= pos["stop_level"] and bar["high"] >= pos["target_level"]:
                exit_price, exit_reason = _fill_price(pos["stop_level"], "sell", slip), "stop"
            elif bar["low"] <= pos["stop_level"]:
                exit_price, exit_reason = _fill_price(pos["stop_level"], "sell", slip), "stop"
            elif bar["high"] >= pos["target_level"]:
                exit_price, exit_reason = _fill_price(pos["target_level"], "sell", slip), "target"
            elif i - pos["entry_idx"] >= max_hold_bars:
                exit_price, exit_reason = _fill_price(bar["close"], "sell", slip), "time"

            if exit_price is not None:
                shares = pos["total_shares"]
                avg_entry_price = pos["cost_basis_sum"] / shares
                entry_cost = pos["cost_basis_sum"] * (1 + commission)
                sell_proceeds = shares * exit_price * (1 - commission - sell_tax)
                pnl = sell_proceeds - entry_cost
                cash += sell_proceeds
                r_multiple = pnl / pos["risk_dollars"] if pos["risk_dollars"] else np.nan
                trades.append(Trade(
                    entry_date=pos["entry_date"], exit_date=date,
                    entry_price=avg_entry_price, exit_price=exit_price,
                    stop_level=pos["stop_level"], target_level=pos["target_level"],
                    shares=shares, leverage=1.0, pnl=pnl, r_multiple=r_multiple,
                    exit_reason=exit_reason, equity_after=cash, symbol=sym,
                ))
                del open_positions[sym]
                continue

            # Split-entry build-out (same mechanics as backtest_single_name).
            if pos["tranches_filled"] < pos["tranches_target"]:
                if bar["open"] > pos["stop_level"]:
                    t_entry_fill = _fill_price(bar["open"], "buy", slip)
                    t_stop_dist = t_entry_fill - pos["stop_level"]
                    if t_stop_dist > 0 and t_stop_dist / t_entry_fill >= MIN_STOP_DIST_PCT:
                        t_shares = pos["risk_dollars_per_tranche"] / t_stop_dist
                        t_cost = t_shares * t_entry_fill * (1 + commission)
                        if t_cost <= cash:
                            pos["total_shares"] += t_shares
                            pos["cost_basis_sum"] += t_shares * t_entry_fill
                            pos["risk_dollars"] += t_shares * t_stop_dist
                            cash -= t_cost
                    pos["tranches_filled"] += 1
                else:
                    pos["tranches_target"] = pos["tranches_filled"]

        # 2) New entries, sized off CURRENT cash (free capital) — the core fix.
        #    Only symbols flat at the START of today are eligible (see snapshot above).
        for sym in flat_before_today:
            df = universe[sym]
            sig = signals.get(sym)
            if sig is None or date not in df.index:
                continue
            i = df.index.get_loc(date)
            if i < 1:
                continue
            if sig["entry"].iloc[i - 1] != 1 or np.isnan(sig["stop_price"].iloc[i - 1]):
                continue
            stop_level = float(sig["stop_price"].iloc[i - 1])
            slip = slip_at(sym, date)
            entry_fill = _fill_price(df["open"].iloc[i], "buy", slip)
            if entry_fill <= stop_level or cash <= 0:
                continue
            stop_dist = entry_fill - stop_level
            if stop_dist / entry_fill < MIN_STOP_DIST_PCT:
                continue  # 신호봉-체결일 갭으로 스탑거리 압축 — 사이징 폭주 방지 (위 §35/§37)
            risk_dollars_total = cash * risk_pct  # <- free capital, not total equity

            port_value_now = None  # lazily computed — only needed if a cap is set
            if portfolio_heat_cap_pct is not None:
                port_value_now = _portfolio_value(date)
                current_heat = sum(p["risk_dollars"] for p in open_positions.values())
                heat_budget = portfolio_heat_cap_pct * port_value_now - current_heat
                if heat_budget <= 0:
                    continue
                risk_dollars_total = min(risk_dollars_total, heat_budget)

            shares = (risk_dollars_total / k_tranches) / stop_dist
            entry_cost = shares * entry_fill * (1 + commission)
            if entry_cost * k_tranches > cash:
                shares = (cash / k_tranches) / (entry_fill * (1 + commission))
                entry_cost = shares * entry_fill * (1 + commission)

            if single_name_cap_pct is not None:
                if port_value_now is None:
                    port_value_now = _portfolio_value(date)
                max_value = single_name_cap_pct * port_value_now
                if entry_cost * k_tranches > max_value:
                    shares = (max_value / k_tranches) / (entry_fill * (1 + commission))
                    entry_cost = shares * entry_fill * (1 + commission)

            if shares <= 0 or entry_cost > cash:
                continue
            # Chandelier/MA-trailing modes have no fixed target (ride the trend
            # until the trailing stop catches it) — disable the target-hit branches.
            target_level = (np.inf if (use_chandelier_exit or trailing_ma_period is not None)
                            else entry_fill + rr * stop_dist)
            cash -= entry_cost
            open_positions[sym] = dict(
                entry_idx=i, entry_date=date,
                stop_level=stop_level, target_level=target_level,
                total_shares=shares, cost_basis_sum=shares * entry_fill,
                risk_dollars=shares * stop_dist,
                risk_dollars_per_tranche=risk_dollars_total / k_tranches,
                tranches_filled=1, tranches_target=k_tranches,
                highest_high_since_entry=entry_fill,
            )

        # 3) Mark-to-market equity for today.
        mtm = cash
        for sym, pos in open_positions.items():
            df = universe[sym]
            if date in df.index:
                mtm += pos["total_shares"] * df.loc[date, "close"]
            else:
                mtm += pos["total_shares"] * (pos["cost_basis_sum"] / pos["total_shares"])
        equity_curve.loc[date] = mtm

        if mtm <= 0 and not open_positions:
            equity_curve.loc[date:] = 0.0
            break

    equity_curve = equity_curve.ffill().fillna(initial_equity)
    return trades, equity_curve


# --------------------------------------------------------------------------- #
# Pyramiding (불타기) portfolio backtest — 2026-08-13, 사용자 지시 "최초만
# 신호로 보는게 아니라 추가로 신호가 오면...추가매수를 실행해보는거지...다른
# 날짜에 매수한 같은 종목은 개수를 1개로 가정하는게 아니라 2개로 가정"
# --------------------------------------------------------------------------- #

def backtest_portfolio_pyramid(
    universe: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    market: str,
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    rr: float = RR,
    max_hold_bars: int = MAX_HOLD_BARS,
    dynamic_slippage: bool = False,
) -> tuple[list[Trade], pd.Series]:
    """`backtest_portfolio`의 자매함수 — 유일한 차이는 "종목당 포지션 1개"
    제약을 없앤 것뿐이다(원본은 절대 건드리지 않음, 회귀 위험 없이 별도
    함수로 병행). 원본은 `flat_before_today`로 이미 열린 포지션이 있는
    종목의 재신호를 통째로 무시하지만, 여기서는 같은 종목이라도 재신호가
    뜨면 완전히 독립된 새 포지션(자기 진입가/스탑/목표가/리스크사이징)을
    추가로 연다 — "불타기"(pyramiding). `open_positions`를 심볼이 아니라
    `(symbol, entry_idx)` 튜플로 키잉해서 같은 심볼의 포지션이 여러 개
    동시에 열려있을 수 있게 한 것 말고는 원본과 동일한 비용모델/사이징
    (현재 가용현금 기준 risk_pct)/체결규칙(t+1 시가)을 그대로 쓴다.

    exit_signal 컬럼(§53 맞춤청산 전략, S17b 등)도 backtest_single_name과
    동일한 규칙(전날 종가 기준 확인, stop보다는 뒤지고 target보다는 앞선
    우선순위)으로 지원 — RR 개념이 없는 동적청산 전략도 이 함수로 피라미딩
    실험 가능.

    capacity(동시보유 개수 제한)는 이 함수의 책임이 아니다(원본과 동일하게
    "자연실행" — 현금이 자연스럽게 신규진입을 제약) — 동시보유 5/10/15
    제한은 이 함수가 만든 trades를 `capacity_grid_lib`의 pyramid 인식
    버전(build_candidates_generic_pyramid/simulate_pyramid)에 넣어 후처리.
    """
    costs = dt.MARKET_COSTS[market]
    commission, sell_tax, flat_slippage = costs["commission"], costs["sell_tax"], costs["slippage"]

    master_index = pd.DatetimeIndex(sorted(set().union(*(df.index for df in universe.values()))))

    slippage_series: dict[str, pd.Series] = {}
    if dynamic_slippage:
        for sym, df in universe.items():
            adv = ind.dollar_volume_ma(df, period=20)
            slippage_series[sym] = adv.apply(lambda v: dt.dynamic_slippage_pct(v, market))

    def slip_at(sym: str, date) -> float:
        if dynamic_slippage:
            v = slippage_series[sym].get(date, np.nan)
            if not np.isnan(v):
                return float(v)
        return flat_slippage

    has_exit_signal: dict[str, bool] = {sym: "exit_signal" in sig.columns for sym, sig in signals.items()}

    cash = initial_equity
    open_positions: dict[tuple, dict] = {}  # (symbol, entry_idx) -> position
    trades: list[Trade] = []
    equity_curve = pd.Series(index=master_index, dtype=float)
    symbols_sorted = sorted(universe.keys())
    next_pos_id = 0

    for date in master_index:
        # 1) Exits first (same-day freed cash reusable by step 2).
        for key in list(open_positions.keys()):
            sym, _ = key
            df = universe[sym]
            if date not in df.index:
                continue
            pos = open_positions[key]
            bar = df.loc[date]
            i = df.index.get_loc(date)
            slip = slip_at(sym, date)
            exit_price = exit_reason = None

            rule_exit_due = False
            if has_exit_signal.get(sym) and i >= 1 and i - 1 > pos["entry_idx"] - 1:
                sig = signals[sym]
                j = i - 1
                if j >= 0 and j < len(sig):
                    rule_exit_due = bool(sig["exit_signal"].iloc[j])

            if bar["open"] <= pos["stop_level"]:
                exit_price, exit_reason = _fill_price(bar["open"], "sell", slip), "gap_stop"
            elif rule_exit_due:
                exit_price, exit_reason = _fill_price(bar["open"], "sell", slip), "rule"
            elif bar["open"] >= pos["target_level"]:
                exit_price, exit_reason = _fill_price(bar["open"], "sell", slip), "gap_target"
            elif bar["low"] <= pos["stop_level"] and bar["high"] >= pos["target_level"]:
                exit_price, exit_reason = _fill_price(pos["stop_level"], "sell", slip), "stop"
            elif bar["low"] <= pos["stop_level"]:
                exit_price, exit_reason = _fill_price(pos["stop_level"], "sell", slip), "stop"
            elif bar["high"] >= pos["target_level"]:
                exit_price, exit_reason = _fill_price(pos["target_level"], "sell", slip), "target"
            elif i - pos["entry_idx"] >= max_hold_bars:
                exit_price, exit_reason = _fill_price(bar["close"], "sell", slip), "time"

            if exit_price is not None:
                shares = pos["total_shares"]
                entry_cost = pos["cost_basis_sum"] * (1 + commission)
                sell_proceeds = shares * exit_price * (1 - commission - sell_tax)
                pnl = sell_proceeds - entry_cost
                cash += sell_proceeds
                r_multiple = pnl / pos["risk_dollars"] if pos["risk_dollars"] else np.nan
                trades.append(Trade(
                    entry_date=pos["entry_date"], exit_date=date,
                    entry_price=pos["cost_basis_sum"] / shares, exit_price=exit_price,
                    stop_level=pos["stop_level"], target_level=pos["target_level"],
                    shares=shares, leverage=1.0, pnl=pnl, r_multiple=r_multiple,
                    exit_reason=exit_reason, equity_after=cash, symbol=sym,
                ))
                del open_positions[key]

        # 2) New entries — 원본과 달리 "이미 이 종목에 열린 포지션이 있어도"
        #    오늘 신호가 뜨면 독립된 새 포지션을 추가로 연다(불타기).
        for sym in symbols_sorted:
            df = universe[sym]
            sig = signals.get(sym)
            if sig is None or date not in df.index:
                continue
            i = df.index.get_loc(date)
            if i < 1:
                continue
            if sig["entry"].iloc[i - 1] != 1 or np.isnan(sig["stop_price"].iloc[i - 1]):
                continue
            stop_level = float(sig["stop_price"].iloc[i - 1])
            slip = slip_at(sym, date)
            entry_fill = _fill_price(df["open"].iloc[i], "buy", slip)
            if entry_fill <= stop_level or cash <= 0:
                continue
            stop_dist = entry_fill - stop_level
            if stop_dist / entry_fill < MIN_STOP_DIST_PCT:
                continue
            risk_dollars_total = cash * risk_pct
            shares = risk_dollars_total / stop_dist
            entry_cost = shares * entry_fill * (1 + commission)
            if entry_cost > cash:
                shares = cash / (entry_fill * (1 + commission))
                entry_cost = shares * entry_fill * (1 + commission)
            if shares <= 0 or entry_cost > cash:
                continue
            target_level = entry_fill + rr * stop_dist
            cash -= entry_cost
            next_pos_id += 1
            open_positions[(sym, i)] = dict(
                entry_idx=i, entry_date=date,
                stop_level=stop_level, target_level=target_level,
                total_shares=shares, cost_basis_sum=shares * entry_fill,
                risk_dollars=shares * stop_dist,
            )

        # 3) Mark-to-market equity for today.
        mtm = cash
        for (sym, _), pos in open_positions.items():
            df = universe[sym]
            if date in df.index:
                mtm += pos["total_shares"] * df.loc[date, "close"]
            else:
                mtm += pos["total_shares"] * (pos["cost_basis_sum"] / pos["total_shares"])
        equity_curve.loc[date] = mtm

        if mtm <= 0 and not open_positions:
            equity_curve.loc[date:] = 0.0
            break

    equity_curve = equity_curve.ffill().fillna(initial_equity)
    return trades, equity_curve


# --------------------------------------------------------------------------- #
# Cross-sectional backtest (A3, C3) — P1-5
# --------------------------------------------------------------------------- #

@dataclass
class CrossSectionalTrade:
    """One symbol's full round-trip within a weight-based (A3/C3) portfolio —
    opened when its target weight first goes from 0 to >0, closed when it
    goes back to 0. `r_like` is a volatility-normalized pnl analog to
    single-name Trade.r_multiple (pnl_pct / trailing realized vol at entry)
    so cross-sectional and single-name cells can be compared on a rough
    common footing — NOT identical to R (no explicit stop exists here), see
    QUESTIONS.md for the caveat."""
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: float
    pnl: float
    ret_pct: float
    r_like: float


def backtest_cross_sectional(
    universe: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    market: str,
    initial_equity: float = 100_000.0,
    vol_lookback: int = 20,
) -> tuple[pd.Series, list[CrossSectionalTrade]]:
    """
    Real per-symbol OHLC portfolio backtest. A weight decided using data
    through bar i-1 (`weights.iloc[i-1]`, per strategies.py — no lookahead)
    fills at bar i's OPEN for each symbol individually, matching the
    t-close-signal / t+1-open-fill convention single-name trades use (고정
    규칙 §6) — this replaces the earlier close-to-close 1-bar-lag
    approximation. Sell tax is charged EXACTLY on each symbol's sold notional
    (weight decreasing), never on notional being bought — no more 50/50
    turnover split.

    `universe[sym]` strategies.py's own cross_sectional_momentum/low_volatility
    reset non-winners to weight 0 and set winners to an equal weight each
    rebalance (binary in/out per name, not a gradual glide) — see those
    functions — so most weight changes are clean full entries/exits, which
    this function turns into CrossSectionalTrade records. The rare case where
    a continuing winner's weight merely adjusts (e.g. fewer than top_n names
    available at some rebalance, changing 1/top_n) is treated as a share-count
    top-up/trim on the SAME open position (no new trade record) — a
    simplification flagged in QUESTIONS.md rather than full weighted-average
    cost-basis lot accounting.

    Returns (equity_curve, trades).
    """
    costs = dt.MARKET_COSTS[market]
    commission, sell_tax, slippage = costs["commission"], costs["sell_tax"], costs["slippage"]

    symbols = [s for s in weights.columns if s in universe]
    dates = weights.index
    n = len(dates)

    open_p = pd.DataFrame({s: universe[s]["open"].reindex(dates) for s in symbols})
    close_p = pd.DataFrame({s: universe[s]["close"].reindex(dates) for s in symbols})
    vol_p = pd.DataFrame({s: ind.realized_vol(universe[s], period=vol_lookback).reindex(dates)
                          for s in symbols})

    cash = initial_equity
    shares = {s: 0.0 for s in symbols}
    open_positions: dict[str, dict] = {}  # sym -> entry_date/entry_price/entry_vol
    trades: list[CrossSectionalTrade] = []
    equity_curve = pd.Series(index=dates, dtype=float)
    current_w = pd.Series(0.0, index=symbols)

    for i in range(n):
        if i >= 1:
            target_w = weights.iloc[i - 1].reindex(symbols).fillna(0.0)
            if not target_w.equals(current_w):
                port_value = cash + sum(
                    shares[s] * open_p[s].iloc[i] for s in symbols
                    if not pd.isna(open_p[s].iloc[i])
                )
                for s in symbols:
                    raw_price = open_p[s].iloc[i]
                    if pd.isna(raw_price) or raw_price <= 0:
                        continue
                    tgt_shares = (target_w[s] * port_value) / raw_price
                    delta = tgt_shares - shares[s]
                    if abs(delta) < 1e-9:
                        continue
                    if delta > 0:
                        fill = raw_price * (1 + slippage)
                        cash -= delta * fill * (1 + commission)
                        if shares[s] <= 1e-9:
                            open_positions[s] = {
                                "entry_date": dates[i], "entry_price": fill,
                                "entry_vol": vol_p[s].iloc[i],
                            }
                        shares[s] = tgt_shares
                    else:
                        sold = -delta
                        fill = raw_price * (1 - slippage)
                        cash += sold * fill * (1 - commission - sell_tax)
                        shares[s] = tgt_shares
                        if tgt_shares <= 1e-9 and s in open_positions:
                            pos = open_positions.pop(s)
                            pnl = sold * (fill - pos["entry_price"])
                            ret_pct = fill / pos["entry_price"] - 1
                            r_like = (ret_pct / pos["entry_vol"]
                                     if pos["entry_vol"] and not np.isnan(pos["entry_vol"])
                                     and pos["entry_vol"] > 0 else np.nan)
                            trades.append(CrossSectionalTrade(
                                symbol=s, entry_date=pos["entry_date"], exit_date=dates[i],
                                entry_price=pos["entry_price"], exit_price=fill, shares=sold,
                                pnl=pnl, ret_pct=ret_pct, r_like=r_like,
                            ))
                current_w = target_w.copy()

        mtm = cash + sum(
            shares[s] * close_p[s].iloc[i] for s in symbols if not pd.isna(close_p[s].iloc[i])
        )
        equity_curve.iloc[i] = mtm

    return equity_curve, trades


# --------------------------------------------------------------------------- #
# Sizing overlays — Group B (§8)
# --------------------------------------------------------------------------- #

def kelly_fraction(p: float, rr: float = RR) -> float:
    """f* = (p(RR+1) - 1) / RR — 고정 규칙 §6."""
    return (p * (rr + 1) - 1) / rr


def sizing_overlay(kind: str, **kwargs) -> dict:
    """
    Build a (risk_pct, leverage) pair for one Group-B sweep cell.

    kind='leverage'  kwargs: leverage           -> risk_pct fixed at 1%
    kind='risk_frac' kwargs: risk_pct            -> leverage fixed at 1x
    kind='kelly'      kwargs: kelly_mult, p, rr  -> risk_pct = kelly_mult * f*(p, rr), leverage 1x
    """
    if kind == "leverage":
        return {"risk_pct": DEFAULT_RISK_PCT, "leverage": kwargs["leverage"]}
    if kind == "risk_frac":
        return {"risk_pct": kwargs["risk_pct"], "leverage": 1.0}
    if kind == "kelly":
        f_star = kelly_fraction(kwargs["p"], kwargs.get("rr", RR))
        return {"risk_pct": max(kwargs["kelly_mult"] * f_star, 1e-6), "leverage": 1.0}
    raise ValueError(f"unknown overlay kind: {kind}")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def _cagr(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return np.nan
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0 or equity.iloc[-1] <= 0:
        return -1.0 if equity.iloc[-1] <= 0 else np.nan
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def _max_drawdown(equity: pd.Series) -> tuple[float, int]:
    """Returns (max_drawdown_pct, longest_drawdown_bars)."""
    running_max = equity.cummax()
    dd = equity / running_max - 1
    max_dd = dd.min() if len(dd) else np.nan

    in_dd = equity < running_max
    longest = cur = 0
    for flag in in_dd:
        cur = cur + 1 if flag else 0
        longest = max(longest, cur)
    return float(max_dd), int(longest)


def _sharpe(equity: pd.Series, periods_per_year: int = 252) -> float:
    rets = equity.pct_change().dropna()
    if rets.std(ddof=0) == 0 or len(rets) < 2:
        return np.nan
    return float(rets.mean() / rets.std(ddof=0) * np.sqrt(periods_per_year))


def _time_to_double(equity: pd.Series) -> float:
    target = equity.iloc[0] * 2
    hit = equity[equity >= target]
    if hit.empty:
        return np.nan
    first_date = hit.index[0]
    return (first_date - equity.index[0]).days


def bootstrap_ruin_probability(
    trades: list[Trade],
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    n_sims: int = 1000,
    n_trades: int | None = None,
    ruin_threshold: float = 0.0,
    seed: int = 42,
) -> float:
    """
    Resample realized R-multiples (with replacement) into `n_sims` alternate
    trade sequences, compounding equity at `risk_pct` of CURRENT equity per
    trade (equity_{k+1} = equity_k * (1 + risk_pct * R_k)) — the standard
    Kelly-relevant ruin estimate. Returns the fraction of paths that ever
    drop to <= ruin_threshold * initial_equity.
    """
    r_multiples = np.array([t.r_multiple for t in trades if not np.isnan(t.r_multiple)])
    if len(r_multiples) == 0:
        return np.nan
    n_trades = n_trades or len(r_multiples)
    rng = np.random.default_rng(seed)
    ruined = 0
    for _ in range(n_sims):
        path = rng.choice(r_multiples, size=n_trades, replace=True)
        equity = initial_equity
        for r in path:
            equity *= (1 + risk_pct * r)
            if equity <= ruin_threshold * initial_equity:
                ruined += 1
                break
    return ruined / n_sims


def bootstrap_practical_ruin_probability(
    trades: list[Trade],
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    n_sims: int = 1000,
    n_trades: int | None = None,
    dd_threshold: float = PRACTICAL_RUIN_DD,
    seed: int = 42,
) -> float:
    """
    P1-4: "실질적 파산" — bootstrap_ruin_probability only counts equity
    hitting exactly <= 0, which understates real-world ruin: a path that
    draws down 95% and technically has $5,000 of a $100,000 stake left is
    not meaningfully different from broke. This resamples the same way but
    reports the fraction of paths whose max drawdown breaches `dd_threshold`
    (default PRACTICAL_RUIN_DD=90%) at any point — always >= the strict
    risk_of_ruin, report the two side by side (§8 "파산확률을 항상 병기").
    """
    r_multiples = np.array([t.r_multiple for t in trades if not np.isnan(t.r_multiple)])
    if len(r_multiples) == 0:
        return np.nan
    n_trades = n_trades or len(r_multiples)
    rng = np.random.default_rng(seed)
    breached = 0
    for _ in range(n_sims):
        path = rng.choice(r_multiples, size=n_trades, replace=True)
        equity = initial_equity
        running_max = initial_equity
        for r in path:
            equity = max(equity * (1 + risk_pct * r), 0.0)
            running_max = max(running_max, equity)
            dd = equity / running_max - 1 if running_max > 0 else 0.0
            if -dd >= dd_threshold:
                breached += 1
                break
    return breached / n_sims


def bootstrap_sizing_paths(
    trades: list[Trade],
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    n_sims: int = 1000,
    n_trades: int | None = None,
    ruin_threshold: float = 0.0,
    practical_ruin_dd: float = PRACTICAL_RUIN_DD,
    seed: int = 42,
) -> dict:
    """
    Group-B (§8) sizing-cell report generator. Resamples realized R-multiples
    (with replacement, preserving whatever exit-reason mix — including
    leverage-forced "liquidation" trades already baked into `trades` if the
    caller ran backtest_single_name with leverage>1) into `n_sims` compounding
    equity paths at `risk_pct`. Reusing the SAME base trades' R-multiples
    across a risk_pct/kelly_mult sweep is valid because, at fixed leverage,
    r_multiple = pnl / (equity*risk_pct) is invariant to risk_pct — both the
    P&L and the cost terms scale linearly with position size (see
    test_engine.py::test_sizing_scales_with_current_equity_not_initial for the
    underlying sizing formula this relies on). A leverage sweep, by contrast,
    must re-run backtest_single_name per leverage level first (liquidation
    risk changes the R-multiple distribution itself, not just the compounding
    rate) and pass each leverage's own `trades` in here.

    Returns median/mean final equity, CAGR (using the historical average
    days-per-trade from `trades` to convert trade-count to elapsed time),
    median max-drawdown, median longest-drawdown streak (in trades), formal
    risk of ruin (equity<=0) AND practical risk of ruin (P1-4: fraction of
    paths whose max drawdown breaches `practical_ruin_dd`, e.g. a path that
    technically ends with $5,000 of a $100,000 stake left is not meaningfully
    different from broke — QUESTIONS.md #3), and median time-to-double (in
    trades). `median/mean_return_pct_of_principal` (final_equity/initial_equity
    - 1) is the 원금 기준 환산 field required by 고정 규칙 §3-7 so partial-
    capital / scaled-entry cells stay comparable to full-principal ones.
    """
    r_multiples = np.array([t.r_multiple for t in trades if not np.isnan(t.r_multiple)])
    empty = {
        "median_final_equity": np.nan, "mean_final_equity": np.nan, "cagr": np.nan,
        "median_max_drawdown": np.nan, "median_longest_drawdown_trades": np.nan,
        "risk_of_ruin": np.nan, "practical_risk_of_ruin": np.nan,
        "median_time_to_double_trades": np.nan,
        "median_return_pct_of_principal": np.nan, "mean_return_pct_of_principal": np.nan,
    }
    if len(r_multiples) == 0:
        return empty
    n_trades = n_trades or len(r_multiples)
    rng = np.random.default_rng(seed)

    finals, maxdds, longest_dds, ttds = [], [], [], []
    ruined = practically_ruined = 0
    for _ in range(n_sims):
        path = rng.choice(r_multiples, size=n_trades, replace=True)
        equity = initial_equity
        curve = np.empty(len(path) + 1)
        curve[0] = equity
        double_at = np.nan
        for k, r in enumerate(path, start=1):
            equity = max(equity * (1 + risk_pct * r), 0.0)
            curve[k] = equity
            if np.isnan(double_at) and equity >= 2 * initial_equity:
                double_at = k

        running_max = np.maximum.accumulate(curve)
        with np.errstate(invalid="ignore", divide="ignore"):
            dd = np.where(running_max > 0, curve / running_max - 1, 0.0)
        in_dd = curve < running_max
        longest = cur = 0
        for flag in in_dd:
            cur = cur + 1 if flag else 0
            longest = max(longest, cur)

        finals.append(equity)
        maxdds.append(dd.min())
        longest_dds.append(longest)
        ttds.append(double_at)
        if equity <= ruin_threshold * initial_equity:
            ruined += 1
        if -dd.min() >= practical_ruin_dd:
            practically_ruined += 1

    if len(trades) >= 2:
        span_days = (trades[-1].exit_date - trades[0].entry_date).days
        days_per_trade = span_days / len(trades) if span_days > 0 else np.nan
    else:
        days_per_trade = np.nan

    finals = np.array(finals)
    median_final = float(np.median(finals))
    if not np.isnan(days_per_trade) and median_final > 0:
        years = n_trades * days_per_trade / 365.25
        cagr = (median_final / initial_equity) ** (1 / years) - 1 if years > 0 else np.nan
    else:
        cagr = np.nan

    return {
        "median_final_equity": median_final,
        "mean_final_equity": float(np.mean(finals)),
        "cagr": cagr,
        "median_max_drawdown": float(np.median(maxdds)),
        "median_longest_drawdown_trades": float(np.median(longest_dds)),
        "risk_of_ruin": ruined / n_sims,
        "practical_risk_of_ruin": practically_ruined / n_sims,
        "median_time_to_double_trades": (float(np.nanmedian(ttds))
                                         if not np.all(np.isnan(ttds)) else np.nan),
        "median_return_pct_of_principal": median_final / initial_equity - 1,
        "mean_return_pct_of_principal": float(np.mean(finals)) / initial_equity - 1,
    }


def bootstrap_multi_strategy_paths(
    strategies: dict[str, list[Trade]],
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    years: float = 1.0,
    n_sims: int = 1000,
    practical_ruin_dd: float = PRACTICAL_RUIN_DD,
    percentiles: tuple[float, ...] = (5, 25, 50, 75, 95),
    seed: int = 42,
) -> dict:
    """
    Bootstrap-sizing for a portfolio of MULTIPLE strategies run together
    (2026-07-22, "포트폴리오 합산" — 사용자 지시 §2/§3).

    **This is NOT just pooling every strategy's R-multiples into one array and
    feeding it to `bootstrap_sizing_paths`** — that was tried first (§3-13,
    ALPHA_LOG.md) and produces nonsense: pooling N strategies' trade lists
    into one stream makes the simulated trade FREQUENCY the SUM of all N
    strategies' real frequencies (e.g. 11 strategies each firing ~150
    trades/year pools into ~1,650 "trades"/year), as if the combined account
    could compound through 11x as many trades per unit time as any single
    strategy actually trades — the exact "each independently-backtested
    strategy secretly assumes its own unlimited separate capital" bug that
    motivated `backtest_portfolio` in the first place (§17), just recreated
    one level up at the strategy-portfolio layer.

    Correct approach used here: split `initial_equity` equally across the N
    strategies (1/N each, static — no rebalancing modeled) and simulate each
    strategy's own sub-account independently AT ITS OWN REAL TRADE FREQUENCY,
    time-aligning them via a shared "round" counter — each round, strategy i
    fires a trade with probability (its own trades-per-round-window /
    max trades-per-round-window across the N strategies) rather than
    unconditionally, so over `max_rounds` rounds each strategy fires
    approximately its own realized trade count for the requested horizon.
    Final blended equity per simulated path = sum of the N sub-account
    equities; MaxDD/ruin are computed on that summed path.

    `strategies`: {name: [Trade, ...]} — each strategy's own realized trades
    (NOT pre-pooled). `years`: horizon length (converts each strategy's own
    realized days-per-trade into an expected trade count for this horizon).
    """
    names = [n for n in strategies if len([t for t in strategies[n] if not np.isnan(t.r_multiple)]) >= 2]
    n = len(names)
    if n == 0:
        return {"error": "insufficient_trades"}

    r_arrays, trades_per_strategy = [], []
    for name in names:
        valid = [t for t in strategies[name] if not np.isnan(t.r_multiple)]
        r_arrays.append(np.array([t.r_multiple for t in valid]))
        span_days = (max(t.exit_date for t in valid) - min(t.entry_date for t in valid)).days
        days_per_trade = span_days / len(valid) if span_days > 0 else np.nan
        tpy = 365.25 / days_per_trade if not np.isnan(days_per_trade) and days_per_trade > 0 else 0.0
        trades_per_strategy.append(max(1, round(tpy * years)))

    max_rounds = max(trades_per_strategy)
    fire_prob = np.array([tps / max_rounds for tps in trades_per_strategy])

    rng = np.random.default_rng(seed)
    cap_i = initial_equity / n
    finals = np.empty(n_sims)
    maxdds = np.empty(n_sims)
    ruined = 0
    for s in range(n_sims):
        eq = np.full(n, cap_i)
        running_max = eq.sum()
        maxdd = 0.0
        for _ in range(max_rounds):
            fires = rng.random(n) < fire_prob
            for i in np.flatnonzero(fires):
                r = r_arrays[i][rng.integers(len(r_arrays[i]))]
                eq[i] = max(eq[i] * (1 + risk_pct * r), 0.0)
            total = eq.sum()
            if total > running_max:
                running_max = total
            dd = total / running_max - 1 if running_max > 0 else 0.0
            if dd < maxdd:
                maxdd = dd
        finals[s] = eq.sum()
        maxdds[s] = maxdd
        if -maxdd >= practical_ruin_dd:
            ruined += 1

    returns_pct = finals / initial_equity - 1
    return {
        "n_strategies": n, "max_rounds": max_rounds,
        "trades_per_strategy": dict(zip(names, trades_per_strategy)),
        "median_final_equity": float(np.median(finals)),
        "mean_final_equity": float(np.mean(finals)),
        "median_max_drawdown": float(np.median(maxdds)),
        "practical_risk_of_ruin": ruined / n_sims,
        "median_return_pct_of_principal": float(np.median(returns_pct)),
        "mean_return_pct_of_principal": float(np.mean(returns_pct)),
        "percentiles": {f"p{int(p)}": float(np.percentile(returns_pct, p)) for p in percentiles},
        "prob_profit": float((returns_pct > 0).mean()),
    }


def bootstrap_multi_strategy_paths_capital_constrained(
    strategies: dict[str, list[Trade]],
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    years: float = 1.0,
    n_sims: int = 500,
    practical_ruin_dd: float = PRACTICAL_RUIN_DD,
    percentiles: tuple[float, ...] = (5, 25, 50, 75, 95),
    seed: int = 42,
) -> dict:
    """
    Capital-constrained sibling of `bootstrap_multi_strategy_paths` (2026-07-23,
    discovered via a user-requested scenario walkthrough — see ALPHA_LOG.md
    §3-17). The plain version compounds each sub-account's TOTAL equity by
    `(1 + risk_pct * r)` per fired trade, with no notion of position VALUE
    (shares x price) or capital being tied up for a trade's holding period —
    it implicitly assumes a strategy can run unlimited simultaneous positions
    for free. Checking the real data: a strategy's own trades overlap ~90%+
    of the time (their holding periods routinely intersect), so that
    assumption is not a minor edge case.

    This version actually walks a chronological entry/exit timeline per
    sub-account and enforces `N = risk_dollars / stop_distance` position
    sizing (고정 규칙 §6): a new entry only fires if its full position VALUE
    (shares * entry_price) fits inside that sub-account's currently FREE cash
    (not tied up in still-open positions) — otherwise it's skipped entirely
    (no partial fill, no cross-strategy reallocation). This is frequently a
    binding constraint when `risk_pct / stop_pct > 1` (a tight-stop trade's
    required position value can exceed the WHOLE sub-account on its own,
    no matter how much cash is freed elsewhere) — expect materially lower
    growth than `bootstrap_multi_strategy_paths` reports, especially at
    higher risk_pct.

    Uses each Trade's real `entry_price`/`stop_level`/`(exit_date-entry_date)`
    (already realized history, no lookahead) instead of just `r_multiple` —
    needs slightly richer trade data than the plain version but nothing not
    already on the `Trade` dataclass. Commission/slippage are NOT modeled
    here (matching the plain version's scope) — this isolates the capital-
    constraint effect specifically, not a full re-costing.
    """
    names = [name for name in strategies
            if len([t for t in strategies[name] if not np.isnan(t.r_multiple)]) >= 2]
    n = len(names)
    if n == 0:
        return {"error": "insufficient_trades"}

    trade_pools, trades_per_strategy = {}, {}
    for name in names:
        valid = [t for t in strategies[name] if not np.isnan(t.r_multiple)
                and t.entry_price > t.stop_level]
        trade_pools[name] = valid
        span_days = (max(t.exit_date for t in valid) - min(t.entry_date for t in valid)).days
        days_per_trade = span_days / len(valid) if span_days > 0 else np.nan
        tpy = 365.25 / days_per_trade if not np.isnan(days_per_trade) and days_per_trade > 0 else 0.0
        trades_per_strategy[name] = max(1, round(tpy * years))

    max_rounds = max(trades_per_strategy.values())
    horizon_days = 365.25 * years
    cap_i = initial_equity / n

    rng = np.random.default_rng(seed)
    finals = np.empty(n_sims)
    maxdds = np.empty(n_sims)
    ruined = 0

    for s in range(n_sims):
        # Each strategy's own step-function equity curve: (day, total_value)
        # where total_value = free_cash + cost-basis of still-open positions
        # (positions are valued at cost, not mark-to-market, between events).
        strategy_curves = []
        for name in names:
            n_trades = trades_per_strategy[name]
            fire_prob = n_trades / max_rounds
            pool = trade_pools[name]
            free_cash = cap_i
            open_positions = []  # dicts: exit_day, buy_value, risk_amount, r_multiple
            day_points = [(0.0, free_cash)]
            for r in range(max_rounds):
                day = r / max_rounds * horizon_days
                remaining = []
                for pos in open_positions:
                    if pos["exit_day"] <= day:
                        proceeds = pos["buy_value"] + pos["risk_amount"] * pos["r_multiple"]
                        free_cash += max(proceeds, 0.0)
                    else:
                        remaining.append(pos)
                open_positions = remaining
                if rng.random() < fire_prob:
                    t = pool[rng.integers(len(pool))]
                    stop_pct = (t.entry_price - t.stop_level) / t.entry_price
                    if stop_pct > 0:
                        risk_amount = free_cash * risk_pct
                        shares = risk_amount / (t.entry_price * stop_pct)
                        buy_value = shares * t.entry_price
                        if 0 < buy_value <= free_cash:
                            free_cash -= buy_value
                            hold_days = max((t.exit_date - t.entry_date).days, 1)
                            open_positions.append({
                                "exit_day": day + hold_days, "buy_value": buy_value,
                                "risk_amount": risk_amount, "r_multiple": t.r_multiple,
                            })
                day_points.append((day, free_cash + sum(p["buy_value"] for p in open_positions)))
            # settle any still-open positions at horizon end using their own
            # r_multiple (equivalent to letting them run to their natural exit)
            for pos in open_positions:
                proceeds = pos["buy_value"] + pos["risk_amount"] * pos["r_multiple"]
                free_cash += max(proceeds, 0.0)
            day_points.append((horizon_days, free_cash))
            strategy_curves.append(day_points)

        # merge strategies' step curves onto a common day grid (union of
        # breakpoints) to get one blended total-equity path for this sim.
        all_days = sorted({d for curve in strategy_curves for d, _ in curve})
        latest = [cap_i] * n
        cursor = [0] * n
        total_series = []
        for day in all_days:
            for idx, curve in enumerate(strategy_curves):
                while cursor[idx] < len(curve) and curve[cursor[idx]][0] <= day:
                    latest[idx] = curve[cursor[idx]][1]
                    cursor[idx] += 1
            total_series.append(sum(latest))

        total_series = np.array(total_series)
        running_max = np.maximum.accumulate(np.concatenate(([initial_equity], total_series)))
        dd = np.concatenate(([initial_equity], total_series)) / running_max - 1
        finals[s] = total_series[-1] if len(total_series) else initial_equity
        maxdds[s] = float(dd.min())
        if -maxdds[s] >= practical_ruin_dd:
            ruined += 1

    returns_pct = finals / initial_equity - 1
    return {
        "n_strategies": n, "max_rounds": max_rounds,
        "trades_per_strategy": trades_per_strategy,
        "median_final_equity": float(np.median(finals)),
        "mean_final_equity": float(np.mean(finals)),
        "median_max_drawdown": float(np.median(maxdds)),
        "practical_risk_of_ruin": ruined / n_sims,
        "median_return_pct_of_principal": float(np.median(returns_pct)),
        "mean_return_pct_of_principal": float(np.mean(returns_pct)),
        "percentiles": {f"p{int(p)}": float(np.percentile(returns_pct, p)) for p in percentiles},
        "prob_profit": float((returns_pct > 0).mean()),
    }


def bootstrap_return_distribution(
    trades: list[Trade],
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    n_sims: int = 2000,
    n_trades: int | None = None,
    seed: int = 42,
    percentiles: tuple[float, ...] = (5, 10, 25, 50, 75, 90, 95),
) -> dict:
    """
    2026-07-20, CLAUDE.md §10: Monte Carlo PROBABILITY DISTRIBUTION of final
    return (% of principal) after `n_trades`, for the HTML dashboard's
    headline panel — explicitly NOT a single deterministic number, so a
    reader can't mistake a backtest for a guarantee ("이 원금으로 이만큼 벌/
    잃을 확률이 X%" 형태). Same bootstrap-resampling machinery as
    bootstrap_sizing_paths (resamples `trades`' R-multiples with replacement
    into `n_sims` compounding equity paths at `risk_pct`) but returns the
    FULL final-return distribution (requested percentiles + probability of a
    profit / of a >=50% loss) instead of collapsing to median/mean only.
    """
    r_multiples = np.array([t.r_multiple for t in trades if not np.isnan(t.r_multiple)])
    if len(r_multiples) == 0:
        return {"percentiles": {}, "prob_profit": np.nan, "prob_loss_50pct_or_worse": np.nan,
                "n_sims": n_sims, "n_trades": 0}
    n_trades = n_trades or len(r_multiples)
    rng = np.random.default_rng(seed)

    finals = np.empty(n_sims)
    for i in range(n_sims):
        path = rng.choice(r_multiples, size=n_trades, replace=True)
        equity = initial_equity
        for r in path:
            equity = max(equity * (1 + risk_pct * r), 0.0)
        finals[i] = equity

    returns_pct = finals / initial_equity - 1
    return {
        "percentiles": {f"p{int(p)}": float(np.percentile(returns_pct, p)) for p in percentiles},
        "prob_profit": float((returns_pct > 0).mean()),
        "prob_loss_50pct_or_worse": float((returns_pct <= -0.5).mean()),
        "n_sims": n_sims,
        "n_trades": n_trades,
    }


def predict_investment_outcome(
    trades: list[Trade],
    initial_equity: float = 100_000.0,
    risk_pct: float = DEFAULT_RISK_PCT,
    months: float = 12.0,
    n_sims: int = 2000,
    seed: int = 42,
) -> dict:
    """
    "내 투자 방식 예측기" (2026-07-22, 사용자 지시). 시작자본/베팅비율/투자기간(개월)을
    입력받아, `trades`(하나 또는 여러 전략의 R-multiple을 미리 풀링해 넘기면 됨 — 여러
    전략 병행은 tournament.run_survivor_sizing_sweep의 COMBINED 행과 같은 균등가중
    다각화 근사) 기준으로 `bootstrap_sizing_paths`(CAGR/최종자산/MaxDD/파산확률)와
    `bootstrap_return_distribution`(퍼센타일 분포)을 재사용해 하나의 결과 dict로 합친다.

    `months`를 실제 트레이드 횟수로 바꾸는 변환은 `trades`가 실제로 커버한 기간
    (첫 entry_date~마지막 exit_date)의 realized days-per-trade를 그대로 쓴다 — 이
    비율이 미래에도 유지된다는 암묵적 가정이며, 전략/시장 상황이 바뀌면 깨질 수 있다
    (대시보드 패널에 이 가정을 명시할 것).
    """
    valid = [t for t in trades if not np.isnan(t.r_multiple)]
    if len(valid) < 2:
        return {"error": "insufficient_trades", "n_trades_realized_history": len(valid)}

    span_days = (max(t.exit_date for t in valid) - min(t.entry_date for t in valid)).days
    days_per_trade = span_days / len(valid) if span_days > 0 else np.nan
    if not np.isnan(days_per_trade) and days_per_trade > 0:
        n_trades = max(1, round(months * 30.44 / days_per_trade))
    else:
        n_trades = len(valid)

    sizing = bootstrap_sizing_paths(valid, initial_equity=initial_equity, risk_pct=risk_pct,
                                    n_sims=n_sims, n_trades=n_trades, seed=seed)
    dist = bootstrap_return_distribution(valid, initial_equity=initial_equity, risk_pct=risk_pct,
                                         n_sims=n_sims, n_trades=n_trades, seed=seed)
    p = dist["percentiles"]

    return {
        "n_trades_realized_history": len(valid),
        "days_per_trade_realized": days_per_trade,
        "n_trades_simulated": n_trades,
        "months": months,
        "initial_equity": initial_equity,
        "risk_pct": risk_pct,
        "median_cagr": sizing["cagr"],
        "median_final_equity": sizing["median_final_equity"],
        "mean_final_equity": sizing["mean_final_equity"],
        "final_equity_p5": initial_equity * (1 + p.get("p5", np.nan)),
        "final_equity_p95": initial_equity * (1 + p.get("p95", np.nan)),
        "return_pct_p5": p.get("p5", np.nan) * 100,
        "return_pct_p25": p.get("p25", np.nan) * 100,
        "return_pct_p50": p.get("p50", np.nan) * 100,
        "return_pct_p75": p.get("p75", np.nan) * 100,
        "return_pct_p95": p.get("p95", np.nan) * 100,
        "median_max_drawdown": sizing["median_max_drawdown"],
        "risk_of_ruin": sizing["risk_of_ruin"],
        "practical_risk_of_ruin": sizing["practical_risk_of_ruin"],
        "prob_profit": dist["prob_profit"],
        "prob_loss_50pct_or_worse": dist["prob_loss_50pct_or_worse"],
    }


def binomial_edge_pvalue(n_wins: int, n_trades: int, p_star: float) -> float:
    """
    P1-1: one-sided exact binomial test of H0: true win rate <= p_star vs
    H1: true win rate > p_star. A realized win rate above p_star could just be
    sampling noise on a small trade count; this quantifies how surprising the
    observed win count would be under the no-edge null. Returns the p-value
    (small = "probably a real edge, not luck").
    """
    if n_trades == 0:
        return np.nan
    return float(_stats.binomtest(n_wins, n_trades, p_star, alternative="greater").pvalue)


def compute_metrics(
    trades: list[Trade],
    equity_curve: pd.Series,
    rr: float = RR,
    risk_pct: float = DEFAULT_RISK_PCT,
    initial_equity: float = 100_000.0,
    include_ruin_bootstrap: bool = True,
) -> dict:
    """
    All headline stats for one tournament cell: CAGR, Sharpe, MaxDD (+longest
    DD streak), expectancy / E[R] (mean R per trade — 2026-07-20부터 이것이
    1차 판정 기준, CLAUDE.md §1), a principal-normalized companion
    (`expected_return_pct_of_principal` = E[R] * risk_pct, i.e. expected P&L
    per trade as a fraction of account equity — 고정 규칙 §3-7 "원금 기준
    환산" 요구사항), a min-sample-gated `verdict` (ALPHA_LOG.md §0/§1),
    formal + practical probability of ruin (bootstrap, P1-4 — see
    bootstrap_practical_ruin_probability), time-to-double, and win rate `p` /
    nominal `p* = 1/(1+rr)` / cost-adjusted realized `p*` / one-sided
    binomial p-value — these last four are now REPORTED DIAGNOSTICS ONLY
    (2026-07-20 방향전환으로 판정 게이트에서 제외, QUESTIONS.md #11 참고),
    kept because they're still informative about a strategy's win/loss shape.

    `include_ruin_bootstrap=False` skips both ruin bootstraps (2x1000-sim
    resampling loops over `trades`, the dominant cost of this function at
    scale — e.g. walkforward.py calls this twice per fold per strategy per
    market, and doesn't use the ruin fields in its fold verdicts at all).
    Sizing-focused callers (tournament.py's Group B) should keep the default.
    """
    n = len(trades)
    if n == 0:
        return {"n_trades": 0, "min_sample_ok": False, "verdict": "실패"}

    r_mults = np.array([t.r_multiple for t in trades])
    wins = r_mults[r_mults > 0]
    losses = r_mults[r_mults <= 0]
    p_realized = len(wins) / n
    avg_win = wins.mean() if len(wins) else np.nan
    avg_loss = -losses.mean() if len(losses) else np.nan  # positive magnitude
    p_star_nominal = 1 / (1 + rr)
    p_star_realized = (avg_loss / (avg_win + avg_loss)
                        if len(wins) and len(losses) and (avg_win + avg_loss) > 0
                        else np.nan)

    max_dd, longest_dd = _max_drawdown(equity_curve)

    expectancy_R = float(r_mults.mean())
    min_sample_ok = n >= MIN_SAMPLE_OOS
    if expectancy_R > 0:
        verdict = "생존" if min_sample_ok else "참고용(표본부족)"
    else:
        verdict = "실패"

    out = {
        "n_trades": n,
        "cagr": _cagr(equity_curve),
        "sharpe": _sharpe(equity_curve),
        "max_drawdown": max_dd,
        "longest_drawdown_bars": longest_dd,
        "win_rate_p": p_realized,
        "p_star_nominal": p_star_nominal,
        "p_star_realized_cost_adjusted": p_star_realized,
        "margin_over_p_star": p_realized - p_star_nominal,
        "expectancy_R": expectancy_R,
        "expected_return_R": expectancy_R,
        "expected_return_pct_of_principal": expectancy_R * risk_pct,
        "min_sample_ok": min_sample_ok,
        "verdict": verdict,
        "binomial_pvalue_vs_p_star": binomial_edge_pvalue(len(wins), n, p_star_nominal),
        "time_to_double_days": _time_to_double(equity_curve),
        "final_equity": float(equity_curve.iloc[-1]),
    }
    if include_ruin_bootstrap:
        out["risk_of_ruin"] = bootstrap_ruin_probability(
            trades, initial_equity=initial_equity, risk_pct=risk_pct
        )
        out["practical_risk_of_ruin"] = bootstrap_practical_ruin_probability(
            trades, initial_equity=initial_equity, risk_pct=risk_pct
        )
    else:
        out["risk_of_ruin"] = np.nan
        out["practical_risk_of_ruin"] = np.nan
    return out


if __name__ == "__main__":
    import strategies as strat

    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-03", periods=500, freq="B")
    close = 100 * np.cumprod(1 + rng.normal(0.0006, 0.02, len(idx)))
    open_ = close * (1 + rng.normal(0, 0.003, len(idx)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, len(idx)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, len(idx)))
    vol = rng.uniform(1e6, 3e6, len(idx))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": vol}, index=idx)

    sig = strat.volatility_breakout(df)
    trades, curve = backtest_single_name(df, sig, market="US")
    m = compute_metrics(trades, curve)
    print(f"A1 on synthetic US series: {len(trades)} trades")
    for k, v in m.items():
        print(f"  {k:28s} {v}")
