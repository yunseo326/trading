"""
letf_strategies.py — 레버리지 ETF 자산배분/로테이션 전략 구현 (ALPHA_LOG.md §5).

각 전략 함수는 (nav: pd.Series, extra: dict)를 반환한다. extra에는 전략별 부가 로그
(로테이션 이력, 리밸런싱 이력, 신호 타임라인 등)를 담는다. weights는 함수 내부에서
이미 shift(1)까지 끝낸 상태로 engine.simulate_nav에 넘긴다(letf_engine.py 헤더 참고).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import letf_engine as eng

DEFAULT_COST = eng.DEFAULT_ROUNDTRIP_COST


# ---------------------------------------------------------------------------
# 전략 1: 단순 매수-보유
# ---------------------------------------------------------------------------

def strategy1_buy_hold(panel: pd.DataFrame, symbol: str, start: str | None = None,
                        cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """symbol을 start(없으면 그 종목 자기 상장일)부터 지금까지 매수 후 보유."""
    px = panel[symbol].dropna()
    if start is not None:
        px = px.loc[start:]
    r = eng.returns_from_prices(px.to_frame(symbol))
    w = pd.DataFrame({symbol: 1.0}, index=px.index)
    nav, turnover = eng.simulate_nav(r, w, cost_pct_roundtrip=cost_pct_roundtrip)
    return nav, dict(symbol=symbol, start=px.index[0], end=px.index[-1])


# ---------------------------------------------------------------------------
# 전략 2 & 7: 200일 SMA 필터 (버퍼 옵션, 배율 가변)
# ---------------------------------------------------------------------------

def _hysteresis_states(price: pd.Series, baseline: pd.Series,
                        buffer_enter: float, buffer_exit: float) -> pd.Series:
    """
    price/baseline 같은 인덱스. buffer_enter=buffer_exit=0이면 baseline 그 자체를 기준으로
    즉시 스위칭(히스테리시스 없음). 아니면 baseline*(1+buffer_enter) 이상일 때만 진입,
    baseline*(1-buffer_exit) 이하일 때만 청산 — 그 사이는 직전 상태 유지.
    `_ma_filter_signal`에서 분리한 순수함수(테스트에서 임의 baseline으로 직접 검증 가능).
    """
    if buffer_enter == 0 and buffer_exit == 0:
        state = (price > baseline).astype(int)
        state.name = "signal"
        return state

    upper = baseline * (1 + buffer_enter)
    lower = baseline * (1 - buffer_exit)
    states = np.empty(len(price), dtype=int)
    cur = 0
    for i in range(len(price)):
        p, u, l = price.iloc[i], upper.iloc[i], lower.iloc[i]
        if cur == 0 and p >= u:
            cur = 1
        elif cur == 1 and p <= l:
            cur = 0
        states[i] = cur
    return pd.Series(states, index=price.index, name="signal")


def _ma_filter_signal(qqq_close: pd.Series, sma_window: int = 200,
                       buffer_enter: float = 0.0, buffer_exit: float = 0.0) -> pd.Series:
    """
    0/1 상태 시계열(그 날 '종가 확정' 기준 신호). 호출자가 다음날 체결용으로 shift(1)한다.
    """
    sma = qqq_close.rolling(sma_window).mean()
    valid_idx = sma.dropna().index
    px = qqq_close.loc[valid_idx]
    m = sma.loc[valid_idx]
    return _hysteresis_states(px, m, buffer_enter, buffer_exit)


def _rotation_and_whipsaw_stats(signal: pd.Series, leveraged_returns: pd.Series) -> dict:
    """
    signal: 0/1 (shift 전, '그날 확정' 기준). leveraged_returns: 레버리지 자산의 일별
    단순수익률(같은 인덱스). 로테이션 = 상태 전환 총 횟수. 휘소 = risk-on 구간(진입~청산)
    동안 레버리지 자산이 손실을 낸 왕복 횟수("가짜 신호로 들어갔다 손실 보고 나온" 경우).
    """
    transitions = signal.diff().fillna(0)
    n_rotations = int(transitions.abs().sum())

    entries = signal.index[transitions == 1]
    exits = signal.index[transitions == -1]
    # 각 진입에 대응하는 다음 청산을 짝지어 그 구간 레버리지 자산 수익률로 승/패 판정
    whipsaws = 0
    n_roundtrips = 0
    exit_list = list(exits)
    ei = 0
    for entry in entries:
        while ei < len(exit_list) and exit_list[ei] <= entry:
            ei += 1
        if ei >= len(exit_list):
            break  # 아직 청산 안 된 마지막 포지션(진행중)
        exit_date = exit_list[ei]
        seg = leveraged_returns.loc[entry:exit_date]
        seg_ret = (1 + seg).prod() - 1
        n_roundtrips += 1
        if seg_ret < 0:
            whipsaws += 1
        ei += 1

    return dict(n_rotations=n_rotations, n_roundtrips=n_roundtrips, n_whipsaws=whipsaws)


def strategy2_ma_filter(panel: pd.DataFrame, leveraged_symbol: str, cash_symbol: str = "SHY",
                         qqq_symbol: str = "QQQ", sma_window: int = 200,
                         buffer_enter: float = 0.0, buffer_exit: float = 0.0,
                         cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    QQQ 200SMA 기준 레버리지ETF <-> 현금(SGOV) 로테이션.
    신호는 t일 종가로 확정, 체결은 t+1일부터 반영(다음날 종가~종가 수익률로 근사,
    letf_engine.py 헤더의 "다음날 시가 근사" 설명 참고).
    """
    sub = panel[[qqq_symbol, leveraged_symbol, cash_symbol]].dropna(how="any")
    qqq_close = sub[qqq_symbol]
    signal = _ma_filter_signal(qqq_close, sma_window=sma_window,
                                buffer_enter=buffer_enter, buffer_exit=buffer_exit)

    idx = signal.index
    rets = eng.returns_from_prices(sub.loc[idx])
    lev_ret = rets[leveraged_symbol].fillna(0.0)

    w_lev = signal.shift(1).fillna(0.0)
    w_cash = 1.0 - w_lev
    weights = pd.DataFrame({leveraged_symbol: w_lev, cash_symbol: w_cash}, index=idx)

    nav, turnover = eng.simulate_nav(rets, weights, cost_pct_roundtrip=cost_pct_roundtrip)
    stats = _rotation_and_whipsaw_stats(signal, lev_ret)
    stats.update(dict(leveraged_symbol=leveraged_symbol, buffer_enter=buffer_enter,
                       buffer_exit=buffer_exit, sma_window=sma_window))
    return nav, stats


# ---------------------------------------------------------------------------
# 전략 4: HFEA (UPRO 55% / TMF 45%, 분기 리밸런싱)
# ---------------------------------------------------------------------------

def strategy4_hfea(panel: pd.DataFrame, upro_col: str = "UPRO", tmf_col: str = "TMF",
                    w_upro: float = 0.55, w_tmf: float = 0.45,
                    cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    sub = panel[[upro_col, tmf_col]].dropna(how="any")
    rets = eng.returns_from_prices(sub)
    nav, turnover = eng.periodic_rebalance_nav(
        rets, {upro_col: w_upro, tmf_col: w_tmf}, rebalance_freq="QS",
        cost_pct_roundtrip=cost_pct_roundtrip,
    )
    corr_60d = rets[upro_col].rolling(60).corr(rets[tmf_col])
    nav_2022 = nav.loc["2022-01-01":"2022-12-31"]
    return nav, dict(
        w_upro=w_upro, w_tmf=w_tmf,
        rolling_corr_60d=corr_60d,
        nav_2022=nav_2022,
    )


# ---------------------------------------------------------------------------
# 전략 5: 9Sig (Jason Kelly 9% 시그널)
# ---------------------------------------------------------------------------

def strategy5_nine_sig(panel: pd.DataFrame, stock_col: str = "TQQQ", bond_col: str = "AGG",
                        w_stock: float = 0.6, w_bond: float = 0.4, growth_target: float = 0.09,
                        rebalance_freq: str = "QS",
                        cost_pct_roundtrip: float = DEFAULT_COST,
                        initial_nav: float = 1.0) -> tuple[pd.Series, dict]:
    """
    rebalance_freq: 리밸런싱 주기(pandas freq alias) — 기본 "QS"(분기, Kelly 원 정의).
    growth_target은 그 주기 기준 목표성장률이다(월간으로 바꾸면 growth_target도 같이
    낮춰야 함 — 예: 분기 9% ≈ 월간 (1.09)**(1/3)-1 ≈ 2.93%).
    """
    sub = panel[[stock_col, bond_col]].dropna(how="any")
    rets = eng.returns_from_prices(sub)
    idx = sub.index
    half_cost = cost_pct_roundtrip / 2

    period_starts = pd.date_range(idx[0], idx[-1], freq=rebalance_freq)
    rebal_dates = set()
    for ps in period_starts:
        after = idx[idx >= ps]
        if len(after):
            rebal_dates.add(after[0])

    stock_val = w_stock * initial_nav
    bond_val = w_bond * initial_nav
    signal_target = stock_val
    nav = pd.Series(index=idx, dtype=float)
    log_rows = []

    for i, date in enumerate(idx):
        if i > 0:
            stock_val *= (1 + rets[stock_col].loc[date])
            bond_val *= (1 + rets[bond_col].loc[date])

        if date in rebal_dates and i > 0:
            # 시그널 라인은 매 분기 첫 거래일마다 먼저 9% 성장한 뒤 비교한다(Jason Kelly
            # 원 정의 — "이번 분기 목표"가 이번 체크포인트에 이미 반영돼 있어야 함).
            # 초기값은 grow 전 원금이므로 1분기차 비교부터 이미 +9%가 적용된다.
            signal_target *= (1 + growth_target)
            diff = signal_target - stock_val  # >0: TQQQ 부족분 매수 필요, <0: 초과분 이전
            if diff > 0:
                buy = min(diff, bond_val)
                stock_val += buy * (1 - half_cost)
                bond_val -= buy
                action, amount = "buy_stock_from_bond", buy
            elif diff < 0:
                sell = min(-diff, stock_val)
                stock_val -= sell
                bond_val += sell * (1 - half_cost)
                action, amount = "sell_stock_to_bond", sell
            else:
                action, amount = "none", 0.0
            log_rows.append(dict(date=date, action=action, amount=amount,
                                  signal_target=signal_target, stock_val=stock_val,
                                  bond_val=bond_val, total=stock_val + bond_val))

        nav.loc[date] = stock_val + bond_val

    return nav, dict(rebalance_log=pd.DataFrame(log_rows), w_stock=w_stock, w_bond=w_bond,
                      growth_target=growth_target)


# ---------------------------------------------------------------------------
# 전략 6: 듀얼 모멘텀 (GEM, Gary Antonacci)
# ---------------------------------------------------------------------------

def _dual_momentum_choice(sub: pd.DataFrame, stock_col: str, intl_col: str, bond_col: str,
                           cash_col: str, lookback_months: int) -> pd.Series:
    """월간 GEM 선택(카테고리, 그 달 확정 기준 — 호출자가 필요하면 shift). strategy6/
    영구적립 바이너리 버전(strategy_recurring_binary_regime용) 공용."""
    monthly_last = sub.resample("ME").last()
    mom = monthly_last.pct_change(lookback_months).dropna()

    choices = []
    for date, row in mom.iterrows():
        if row[stock_col] < row[cash_col]:
            choices.append(bond_col)
        elif row[stock_col] >= row[intl_col]:
            choices.append(stock_col)
        else:
            choices.append(intl_col)
    return pd.Series(choices, index=mom.index, name="choice")


def strategy6_dual_momentum(panel: pd.DataFrame, stock_col: str = "QQQ", intl_col: str = "VEU",
                             bond_col: str = "AGG", cash_col: str = "BIL",
                             lookback_months: int = 12,
                             cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    sub = panel[[stock_col, intl_col, bond_col, cash_col]].dropna(how="any")
    choice = _dual_momentum_choice(sub, stock_col, intl_col, bond_col, cash_col, lookback_months)

    daily_idx = sub.index
    choice_daily = choice.reindex(daily_idx, method="ffill").shift(1)

    assets = [stock_col, intl_col, bond_col]
    weights = pd.DataFrame(0.0, index=daily_idx, columns=assets)
    for a in assets:
        weights[a] = (choice_daily == a).astype(float)

    rets = eng.returns_from_prices(sub[assets])
    nav, turnover = eng.simulate_nav(rets, weights, cost_pct_roundtrip=cost_pct_roundtrip)

    transitions = choice[choice != choice.shift(1)]
    return nav, dict(asset_switch_log=transitions, n_switches=int((choice != choice.shift(1)).sum()) - 1)


# ---------------------------------------------------------------------------
# 전략 8: 무한매수법 (한국식 분할매수, 단순화 버전)
# ---------------------------------------------------------------------------

def strategy8_infinite_buying(prices: pd.Series, n_units: int = 40, target_pct: float = 0.10,
                               cost_pct_roundtrip: float = DEFAULT_COST, initial_capital: float = 1.0,
                               partial_buy_on_up: bool = False) -> tuple[pd.Series, dict]:
    """
    총 자본을 n_units로 등분(고정 달러 단위 unit_size). 종가 < 평단가면 1구좌 매수,
    종가 >= 평단가*(1+target_pct)면 전량 매도 후 다음날 새 사이클. 구좌(=현금) 소진 시
    보유량 25% 매도로 현금 확보 후 계속. 결정과 체결 모두 그날 종가 기준(동일봉 체결 —
    다음날까지 미룰 근거 정보가 없는 규칙이라 룩어헤드는 아니다).
    """
    prices = prices.dropna()
    idx = prices.index
    unit_size = initial_capital / n_units
    half_cost = cost_pct_roundtrip / 2

    cash = initial_capital
    shares = 0.0
    avg_cost = None
    units_used = 0
    cycle_start = idx[0]
    exhausted_this_cycle = False
    cycle_log = []
    n_exhaustion_events = 0

    nav = pd.Series(index=idx, dtype=float)

    for i, date in enumerate(idx):
        price = prices.loc[date]

        if shares > 0 and avg_cost is not None and price >= avg_cost * (1 + target_pct):
            proceeds = shares * price * (1 - half_cost)
            cash += proceeds
            cycle_log.append(dict(cycle_start=cycle_start, cycle_end=date,
                                   days=(date - cycle_start).days, result="target_hit",
                                   avg_cost=avg_cost, exit_price=price, units_used=units_used,
                                   capital_exhausted=exhausted_this_cycle))
            shares, avg_cost, units_used, exhausted_this_cycle = 0.0, None, 0, False
            cycle_start = idx[i + 1] if i + 1 < len(idx) else date

        else:
            want_full_buy = (shares == 0) or (price < avg_cost)
            buy_value = unit_size if want_full_buy else (unit_size * 0.5 if partial_buy_on_up else 0.0)

            if buy_value > 0:
                if cash < buy_value:
                    n_exhaustion_events += 1
                    exhausted_this_cycle = True
                    sell_shares = shares * 0.25
                    if sell_shares > 0:
                        cash += sell_shares * price * (1 - half_cost)
                        shares -= sell_shares
                    buy_value = min(buy_value, cash)

                if buy_value > 0:
                    shares_bought = buy_value * (1 - half_cost) / price
                    cost_basis_before = (avg_cost or 0.0) * shares
                    shares += shares_bought
                    cash -= buy_value
                    avg_cost = (cost_basis_before + buy_value) / shares
                    units_used += 1

        nav.loc[date] = cash + shares * price

    cycle_df = pd.DataFrame(cycle_log)
    n_completed = len(cycle_df)
    n_exhausted_cycles = int(cycle_df["capital_exhausted"].sum()) if n_completed else 0
    clean_success_rate = ((n_completed - n_exhausted_cycles) / n_completed) if n_completed else float("nan")

    stats = dict(
        n_units=n_units, target_pct=target_pct,
        n_cycles_completed=n_completed,
        n_cycles_needed_exhaustion_rescue=n_exhausted_cycles,
        n_exhaustion_events_total=n_exhaustion_events,
        avg_cycle_days=float(cycle_df["days"].mean()) if n_completed else float("nan"),
        cycle_clean_success_rate=clean_success_rate,
        cycle_log=cycle_df,
    )
    return nav, stats


# ---------------------------------------------------------------------------
# 전략 9: 밸류에이션(CAPE) + 낙폭 + VIX 3-신호 프레임워크
# ---------------------------------------------------------------------------

def _cape_percentile(cape_series: pd.Series | None, fixed_cape_percentile: float | None,
                      date: pd.Timestamp) -> float:
    """
    cape_series가 있으면 date까지의 과거 전체 분포 대비 백분위(point-in-time, 룩어헤드 방지).
    없으면 fixed_cape_percentile을 그대로 쓴다(CLAUDE.md §9 대체 규칙).
    """
    if cape_series is not None:
        hist = cape_series.loc[:date].dropna()
        if len(hist) >= 20:
            return float((hist <= hist.iloc[-1]).mean())
    return fixed_cape_percentile if fixed_cape_percentile is not None else 0.75


def strategy9_valuation_drawdown_vix(
    panel: pd.DataFrame, vix: pd.Series, qqq_col: str = "QQQ", tqqq_col: str = "TQQQ",
    cape_series: pd.Series | None = None, fixed_cape_percentile: float = 0.75,
    cost_pct_roundtrip: float = DEFAULT_COST,
) -> tuple[pd.Series, dict]:
    """
    매월 첫 거래일에 3신호(CAPE 백분위/25일 낙폭/VIX) 집계 -> 포지션 배율 결정.
    CAPE는 온라인 소스 없이 fixed_cape_percentile 고정값으로 대체(QUESTIONS.md 기록,
    CLAUDE.md §9가 이런 경우 파라미터 고정값 대체를 명시적으로 허용).
    포지션 배율: 2~3=TQQQ 3x비중, 1=QQQ 2x비중, 0+낙폭경고=TQQQ절반매도후현금,
    0+CAPE高=보류(현금), 0+정상=QQQ 1x비중. "배율"은 그 자산에 대한 명목 익스포저이며
    실제 보유 비중은 [0,1] 캡을 씌워 레버리지 차입은 하지 않는다(CLAUDE.md §3-7 레버리지
    sweep 금지 규칙 준수 — 3배 ETF 자체의 내재 레버리지는 상품 구조이지 우리가 차입을
    일으키는 게 아니므로 별개).
    """
    sub = panel[[qqq_col, tqqq_col]].dropna(how="any")
    vix = vix.reindex(sub.index).ffill()
    drawdown_25d = sub[qqq_col] / sub[qqq_col].rolling(25).max() - 1

    monthly_starts = []
    for ps in pd.date_range(sub.index[0], sub.index[-1], freq="MS"):
        after = sub.index[sub.index >= ps]
        if len(after):
            monthly_starts.append(after[0])
    monthly_starts = sorted(set(monthly_starts))

    weights = pd.DataFrame(0.0, index=sub.index, columns=[qqq_col, tqqq_col])
    signal_log = []
    cur_w = {qqq_col: 0.0, tqqq_col: 0.0}

    for date in sub.index:
        if date in monthly_starts:
            cape_pctile = _cape_percentile(cape_series, fixed_cape_percentile, date)
            dd = drawdown_25d.loc[date]
            v = vix.loc[date]

            cape_bull = cape_pctile < 0.20
            cape_caution = cape_pctile >= 0.70
            cape_warning = cape_pctile >= 0.85
            dd_warning = dd <= -0.12
            dd_bull = dd <= -0.20
            vix_bull = v >= 40
            vix_caution = v < 12

            # "켜짐" 신호 개수 = 세 신호 중 강세로 판정된 신호 수
            signals_on = sum([cape_bull, dd_bull, vix_bull])

            if signals_on >= 1:
                if signals_on >= 2:
                    cur_w = {qqq_col: 0.0, tqqq_col: 1.0}
                    action = "TQQQ_3x_full"
                else:
                    cur_w = {qqq_col: 1.0, tqqq_col: 0.0}
                    action = "QQQ_2x_equiv"
            else:
                if dd_warning:
                    cur_w = {qqq_col: 0.0, tqqq_col: 0.5}
                    action = "TQQQ_half_sell_to_cash"
                elif cape_warning or cape_caution:
                    cur_w = {qqq_col: 0.0, tqqq_col: 0.0}
                    action = "hold_cash_cape_high"
                else:
                    cur_w = {qqq_col: 1.0, tqqq_col: 0.0}
                    action = "QQQ_1x_normal"

            signal_log.append(dict(date=date, cape_pctile=cape_pctile, drawdown_25d=dd, vix=v,
                                    vix_overheat_caution=vix_caution, signals_on=signals_on,
                                    action=action))

        weights.loc[date] = cur_w

    weights_exec = weights.shift(1).fillna(0.0)
    rets = eng.returns_from_prices(sub)
    nav, turnover = eng.simulate_nav(rets, weights_exec, cost_pct_roundtrip=cost_pct_roundtrip)

    return nav, dict(signal_log=pd.DataFrame(signal_log),
                      fixed_cape_percentile_used=(cape_series is None))


# ---------------------------------------------------------------------------
# 전략 10: Faber 10개월 SMA (월간 신호 주기 추세추종) — 자율 추가
# (2026-07-26, 사용자가 "몇 개 더 지원해줘"라고 요청 -> 승인 후 자율 선정.
#  원 대화에서 언급된 "전략3"·"76/78/79번" 등 번호는 이 세션엔 없는 이전 대화의
#  후보 목록을 가리키는 것으로 보여 그 내용을 알 수 없음 — 대신 CLAUDE.md §2
#  자율실행 규정에 따라 이 배치와 같은 계열(추세추종/로테이션)의 잘 알려진 전략을
#  직접 선정. 근거는 QUESTIONS.md에 기록.)
# ---------------------------------------------------------------------------

def strategy10_faber_monthly_sma(panel: pd.DataFrame, leveraged_symbol: str,
                                  cash_symbol: str = "SHY", qqq_symbol: str = "QQQ",
                                  sma_months: int = 10,
                                  cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    Meb Faber(A Quantitative Approach to Tactical Asset Allocation)식 월간 신호 추세추종
    — QQQ 월말 종가가 10개월 SMA 위/아래인지를 매월 말 1회만 확인해 레버리지 ETF<->현금을
    전환한다. 전략2(일간 200일선)와 정확히 같은 아이디어를 월간 저빈도로 돌려 신호 빈도가
    결과에 미치는 영향을 대조할 수 있다. 신호는 월말 종가 확정 기준, 체결은 다음 거래일부터.
    """
    sub = panel[[qqq_symbol, leveraged_symbol, cash_symbol]].dropna(how="any")
    monthly = sub[qqq_symbol].resample("ME").last()
    sma = monthly.rolling(sma_months).mean()
    valid = sma.dropna().index
    signal_monthly = (monthly.loc[valid] > sma.loc[valid]).astype(int)
    signal_monthly.name = "signal"

    daily_idx = sub.index
    signal_daily = signal_monthly.reindex(daily_idx, method="ffill").shift(1).fillna(0.0)

    w_lev = signal_daily
    w_cash = 1.0 - w_lev
    weights = pd.DataFrame({leveraged_symbol: w_lev, cash_symbol: w_cash}, index=daily_idx)

    rets = eng.returns_from_prices(sub)
    nav, turnover = eng.simulate_nav(rets, weights, cost_pct_roundtrip=cost_pct_roundtrip)

    n_rotations = int(signal_monthly.diff().abs().fillna(0).sum())
    return nav, dict(leveraged_symbol=leveraged_symbol, sma_months=sma_months,
                      n_rotations=n_rotations)


# ---------------------------------------------------------------------------
# 전략 11: 변동성 타겟팅 레버리지 익스포저 — 자율 추가
# ---------------------------------------------------------------------------

def strategy11_vol_targeted(panel: pd.DataFrame, symbol: str, cash_symbol: str = "SHY",
                             target_vol: float = 0.30, lookback: int = 20,
                             rebalance_freq: str = "W-MON",
                             cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    실현변동성 역비례 익스포저 조절 — symbol의 trailing `lookback`일 일별수익률 표준편차를
    연환산해 target_vol/realized_vol 비율로 비중을 매주 재조정한다. 비중은 [0,1]로 캡핑
    (담보 매수·차입 확대 없음 — CLAUDE.md §3-7의 레버리지 sweep 금지 규정과는 무관하다:
    이미 상품에 내장된 배율에 대한 노출 "비중"만 [0,1]에서 줄이는 것이지 우리가 추가
    차입을 일으키는 게 아니다). 신호는 재조정일 종가까지의 정보만 쓰고 체결은 다음
    거래일부터 반영(룩어헤드 없음). 변동성이 낮을 때는 레버리지 상품을 100%까지도 들고
    가고, 변동성이 튀면 비중을 낮춰 변동성 드래그(decay)를 줄이는 게 목적.
    """
    sub = panel[[symbol, cash_symbol]].dropna(how="any")
    rets = eng.returns_from_prices(sub)
    realized_vol = rets[symbol].rolling(lookback).std() * np.sqrt(252)

    idx = sub.index
    rebal_dates = set()
    for ps in pd.date_range(idx[0], idx[-1], freq=rebalance_freq):
        after = idx[idx >= ps]
        if len(after):
            rebal_dates.add(after[0])
    rebal_dates.add(idx[0])

    target_w = pd.Series(index=idx, dtype=float)
    cur_w = 0.0
    for date in idx:
        if date in rebal_dates:
            rv = realized_vol.loc[date]
            cur_w = 0.0 if (pd.isna(rv) or rv <= 0) else min(1.0, target_vol / rv)
        target_w.loc[date] = cur_w

    w_symbol = target_w.shift(1).fillna(0.0)
    w_cash = 1.0 - w_symbol
    weights = pd.DataFrame({symbol: w_symbol, cash_symbol: w_cash}, index=idx)

    nav, turnover = eng.simulate_nav(rets, weights, cost_pct_roundtrip=cost_pct_roundtrip)
    return nav, dict(symbol=symbol, target_vol=target_vol, lookback=lookback,
                      avg_exposure=float(w_symbol.mean()), target_weight_series=target_w)


# ---------------------------------------------------------------------------
# 전략 12: DCA(분할매수) vs 일시불 매수 — 자율 추가
# ---------------------------------------------------------------------------

def _period_start_dates(idx: pd.DatetimeIndex, freq: str) -> set:
    """idx 안에서 freq(예: 'MS','QS') 주기 경계마다 그 이후 첫 거래일 집합. 전략5/14/5c 공용."""
    dates = set()
    for ps in pd.date_range(idx[0], idx[-1], freq=freq):
        after = idx[idx >= ps]
        if len(after):
            dates.add(after[0])
    return dates


def strategy12_dca(symbol_prices: pd.Series, cash_prices: pd.Series, months: int = 12,
                    cost_pct_roundtrip: float = DEFAULT_COST,
                    initial_capital: float = 1.0) -> tuple[pd.Series, dict]:
    """
    총 자본을 `months`개월에 걸쳐 매월 첫 거래일마다 균등 분할매수(DCA). 대기현금은
    cash_prices(예: SHY) 수익률로 굴린다. 매입 후엔 추가 리밸런싱 없이 계속 보유
    (전략1의 일시불 매수와 같은 시작일로 나란히 비교하면 타이밍 리스크 완화 효과를
    직접 볼 수 있다 — `letf_run.py`에서 같은 시작일의 strategy1과 짝지어 비교).
    """
    idx = symbol_prices.dropna().index.intersection(cash_prices.dropna().index)
    idx = idx.sort_values()
    px = symbol_prices.loc[idx]
    cash_ret = cash_prices.loc[idx].pct_change().fillna(0.0)
    half_cost = cost_pct_roundtrip / 2
    tranche = initial_capital / months

    month_starts = pd.date_range(idx[0], periods=months, freq="MS")
    buy_dates = set()
    for ms in month_starts:
        after = idx[idx >= ms]
        if len(after):
            buy_dates.add(after[0])

    cash = initial_capital
    shares = 0.0
    nav = pd.Series(index=idx, dtype=float)
    purchase_log = []

    for i, date in enumerate(idx):
        if i > 0:
            cash *= (1 + cash_ret.loc[date])
        if date in buy_dates:
            spend = min(tranche, cash)
            price = px.loc[date]
            shares_bought = spend * (1 - half_cost) / price
            shares += shares_bought
            cash -= spend
            purchase_log.append(dict(date=date, spend=spend, price=price,
                                      shares_bought=shares_bought, cum_shares=shares))
        nav.loc[date] = cash + shares * px.loc[date]

    return nav, dict(months=months, purchase_log=pd.DataFrame(purchase_log))


# ---------------------------------------------------------------------------
# 전략 13: 일목균형표(Ichimoku Kinko Hyo) 로테이션 — 자율 추가
# (2026-07-26, 사용자가 "일목균형표 기반 전략도 있니?" 질문 -> 없음을 확인시켜준 뒤
#  자율 추가. 전략2/전략10과 같은 계열 — QQQ 추세 필터로 레버리지ETF<->현금 로테이션.)
# ---------------------------------------------------------------------------

def _ichimoku_lines(high: pd.Series, low: pd.Series, close: pd.Series,
                     tenkan_period: int = 9, kijun_period: int = 26,
                     senkou_b_period: int = 52) -> dict:
    """
    표준 일목균형표 5선. 선행스팬(구름)은 정의상 kijun_period만큼 "미래"로 밀어 그리므로
    — 오늘 차트에 보이는 구름 경계값은 실제로는 kijun_period일 전 데이터로 계산된
    값이다. 이는 구조적으로 룩어헤드가 전혀 없다(오히려 최신 정보보다 더 보수적).
    """
    tenkan = (high.rolling(tenkan_period).max() + low.rolling(tenkan_period).min()) / 2
    kijun = (high.rolling(kijun_period).max() + low.rolling(kijun_period).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(kijun_period)
    senkou_b = ((high.rolling(senkou_b_period).max() + low.rolling(senkou_b_period).min()) / 2
                ).shift(kijun_period)
    return dict(tenkan=tenkan, kijun=kijun, senkou_a=senkou_a, senkou_b=senkou_b)


def _ichimoku_bullish_signal(qqq_ohlc: pd.DataFrame, tenkan_period: int = 9,
                              kijun_period: int = 26, senkou_b_period: int = 52) -> pd.Series:
    """구름 위 + 전환선>기준선(그날 확정 기준, 미shift) — strategy13/영구적립 바이너리 공용."""
    lines = _ichimoku_lines(qqq_ohlc["high"], qqq_ohlc["low"], qqq_ohlc["close"],
                             tenkan_period, kijun_period, senkou_b_period)
    cloud_top = pd.concat([lines["senkou_a"], lines["senkou_b"]], axis=1).max(axis=1)
    valid = cloud_top.dropna().index

    bullish = (qqq_ohlc["close"].loc[valid] > cloud_top.loc[valid]) & \
              (lines["tenkan"].loc[valid] > lines["kijun"].loc[valid])
    signal = bullish.astype(int)
    signal.name = "signal"
    return signal


def strategy13_ichimoku(panel: pd.DataFrame, leveraged_symbol: str, cash_symbol: str = "SHY",
                         qqq_ohlc: pd.DataFrame | None = None,
                         tenkan_period: int = 9, kijun_period: int = 26,
                         senkou_b_period: int = 52,
                         cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    QQQ 일목균형표 기준 레버리지ETF<->현금 로테이션. 진입 조건: 종가가 구름(Senkou A/B
    상단) 위 **그리고** 전환선(Tenkan) > 기준선(Kijun)(추세+모멘텀 동시 확인, 흔한
    시스템매매 규칙). 그 외엔 현금. 신호는 그날 종가 확정 기준, 체결은 다음 거래일부터
    (letf_engine.py 헤더의 근사와 동일 컨벤션).

    qqq_ohlc가 없으면 letf_data.fetch_adjusted_ohlc("QQQ")를 새로 받아온다 —
    호출자가 이미 갖고 있으면 넘겨서 중복 다운로드를 피할 수 있다.
    """
    import letf_data as ld  # 지연 임포트 — letf_strategies는 letf_data에 의존하지 않던 기존
                             # 구조를 유지하되 이 전략만 필요시 자체 조달

    if qqq_ohlc is None:
        qqq_ohlc = ld.fetch_adjusted_ohlc("QQQ")

    signal = _ichimoku_bullish_signal(qqq_ohlc, tenkan_period, kijun_period, senkou_b_period)

    sub = panel[[leveraged_symbol, cash_symbol]].reindex(signal.index).dropna(how="any")
    signal = signal.loc[sub.index]
    rets = eng.returns_from_prices(sub)
    lev_ret = rets[leveraged_symbol].fillna(0.0)

    w_lev = signal.shift(1).fillna(0.0)
    w_cash = 1.0 - w_lev
    weights = pd.DataFrame({leveraged_symbol: w_lev, cash_symbol: w_cash}, index=sub.index)

    nav, turnover = eng.simulate_nav(rets, weights, cost_pct_roundtrip=cost_pct_roundtrip)
    stats = _rotation_and_whipsaw_stats(signal, lev_ret)
    stats.update(dict(leveraged_symbol=leveraged_symbol, tenkan_period=tenkan_period,
                       kijun_period=kijun_period, senkou_b_period=senkou_b_period))
    return nav, stats


# ---------------------------------------------------------------------------
# 전략 14: 영구 적립식(매달 신규 자금 유입) 매수 — 사용자 요청, 2026-07-27
# (전략12 DCA와 다른 점: 전략12는 "총자본을 N개월에 나눠 한 번만 분할매수"하는
#  일시불 대안 실험이었고, 이 전략은 "매달 새 돈이 계속 들어와서 시계열 끝까지 영구
#  반복 매수"하는 실제 적립식 투자를 모델링한다 — 대기현금 없이 그 달 들어온 돈은
#  바로 그날 전액 매수한다.)
# ---------------------------------------------------------------------------

def strategy14_recurring_dca(prices: pd.Series, contribution: float = 1.0,
                              contribution_freq: str = "MS",
                              cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    매 contribution_freq 주기 경계 이후 첫 거래일마다 `contribution`만큼 신규 자금이
    유입되어 그날 종가로 즉시 전액 매수(적립식, 대기현금 없음). 첫 매수일이 곧 시계열
    시작일이며 그 전에는 보유자산이 0이다. 반환하는 nav는 시장가치(원금 재투자 제외한
    순수 평가액)이고, extra["cashflows"]는 (날짜, -contribution) 유출 목록으로
    letf_metrics.xirr()/moic() 입력에 바로 쓴다(마지막 시점의 평가액을 양(+)의
    현금흐름으로 덧붙이는 건 호출자 책임 — 롤링 윈도우마다 종료 시점이 다르므로 이
    함수 안에서 고정할 수 없음).
    """
    px = prices.dropna()
    idx = px.index
    half_cost = cost_pct_roundtrip / 2
    contrib_dates = _period_start_dates(idx, contribution_freq)

    shares = 0.0
    nav = pd.Series(index=idx, dtype=float)
    cashflows = []
    purchase_log = []

    for date in idx:
        price = px.loc[date]
        if date in contrib_dates:
            shares_bought = contribution * (1 - half_cost) / price
            shares += shares_bought
            cashflows.append((date, -contribution))
            purchase_log.append(dict(date=date, spend=contribution, price=price,
                                      shares_bought=shares_bought, cum_shares=shares))
        nav.loc[date] = shares * price

    return nav, dict(contribution=contribution, contribution_freq=contribution_freq,
                      n_contributions=len(cashflows),
                      total_contributed=len(cashflows) * contribution,
                      cashflows=cashflows, purchase_log=pd.DataFrame(purchase_log))


# ---------------------------------------------------------------------------
# 전략 5c: 9Sig + 매달 신규 자금 유입(영구 적립) — 사용자 요청, 2026-07-27
# ---------------------------------------------------------------------------

def strategy5c_nine_sig_recurring(panel: pd.DataFrame, stock_col: str = "TQQQ",
                                   bond_col: str = "AGG", w_stock: float = 0.6,
                                   w_bond: float = 0.4, growth_target: float = 0.09,
                                   rebalance_freq: str = "QS", contribution: float = 1.0,
                                   contribution_freq: str = "MS",
                                   cost_pct_roundtrip: float = DEFAULT_COST,
                                   scale_signal_with_contributions: bool = False) -> tuple[pd.Series, dict]:
    """
    strategy5_nine_sig를 "일시불 초기자본"에서 "매달 신규 자금이 계속 들어오는" 버전으로
    확장. Jason Kelly 원 저서의 실제 운용 방식(분기 사이 매달 들어오는 신규 자금은 채권
    쪽에 대기시켰다가 다음 분기 체크포인트에서 시그널 매매에 같이 반영)을 그대로
    구현한다:
      - 첫 유입일에 도착한 자금으로 최초 w_stock/w_bond 비율을 세팅하고, 그 시점의
        주식평가액을 시그널 라인(signal_target) 최초값으로 삼는다(전략5와 동일 관례).
      - 그 이후의 매달 유입 자금은 전액 채권 슬리브(bond_val)에 현금으로 얹힌다(대기
        자금, 다음 리밸런싱까지 채권 수익률로 굴러감).
      - 분기 리밸런싱일(최초 유입일 제외)마다: signal_target *= (1+growth_target) 먼저
        적용 후 주식평가액과 비교 -> 부족분은 채권에서 매수, 초과분은 채권으로 매도
        (전략5와 동일 로직, 다만 이때 쓰이는 bond_val엔 그동안 쌓인 월 적립금이 이미
        포함돼 있다).

    scale_signal_with_contributions=False(기본값, 책 원문 그대로)일 때 시그널 라인은
    **최초 유입액에서 정한 base 하나만 분기마다 9% 복리**로 자란다 — 그 뒤로 아무리
    많은 신규 자금을 넣어도 목표선 자체는 커지지 않는다. 실전 데이터로 돌려보면(사용자
    2026-07-27 질문, ALPHA_LOG.md §7-4) 레버리지 자산이 대개 분기 9%(연 ~41%) 목표를
    금방 앞지르므로 "매수" 신호가 드물게만 뜨고, 매달 들어오는 새 돈은 채권에 영구히
    쌓여만 가는 구조적 함정이 있다(계좌가 커질수록 채권 비중이 발산). 이걸 고치려면
    목표선 자체가 "그동안 넣은 자금의 목표배분 몫"만큼 같이 커져야 한다 — 그래서
    scale_signal_with_contributions=True를 켜면 매달 신규 유입 시 signal_target에도
    `w_stock * contribution`을 즉시 더해준다(그 유입분의 "목표 주식 몫"을 시그널 라인에
    반영). 두 모드 모두 growth_target은 rebalance_freq 기준(전략5와 동일 컨벤션).
    """
    sub = panel[[stock_col, bond_col]].dropna(how="any")
    rets = eng.returns_from_prices(sub)
    idx = sub.index
    half_cost = cost_pct_roundtrip / 2

    contrib_dates = _period_start_dates(idx, contribution_freq)
    rebal_dates = _period_start_dates(idx, rebalance_freq)

    stock_val = 0.0
    bond_val = 0.0
    signal_target = None
    init_date = None
    nav = pd.Series(index=idx, dtype=float)
    cashflows = []
    log_rows = []

    for i, date in enumerate(idx):
        if signal_target is not None:
            stock_val *= (1 + rets[stock_col].loc[date])
            bond_val *= (1 + rets[bond_col].loc[date])

        if date in contrib_dates:
            if signal_target is None:
                stock_val = contribution * w_stock * (1 - half_cost)
                bond_val = contribution * w_bond
                signal_target = stock_val
                init_date = date
            else:
                bond_val += contribution
                if scale_signal_with_contributions:
                    signal_target += contribution * w_stock
            cashflows.append((date, -contribution))

        if date in rebal_dates and signal_target is not None and date != init_date:
            signal_target *= (1 + growth_target)
            diff = signal_target - stock_val
            if diff > 0:
                buy = min(diff, bond_val)
                stock_val += buy * (1 - half_cost)
                bond_val -= buy
                action, amount = "buy_stock_from_bond", buy
            elif diff < 0:
                sell = min(-diff, stock_val)
                stock_val -= sell
                bond_val += sell * (1 - half_cost)
                action, amount = "sell_stock_to_bond", sell
            else:
                action, amount = "none", 0.0
            log_rows.append(dict(date=date, action=action, amount=amount,
                                  signal_target=signal_target, stock_val=stock_val,
                                  bond_val=bond_val, total=stock_val + bond_val))

        nav.loc[date] = stock_val + bond_val if signal_target is not None else 0.0

    return nav, dict(w_stock=w_stock, w_bond=w_bond, growth_target=growth_target,
                      contribution=contribution, contribution_freq=contribution_freq,
                      scale_signal_with_contributions=scale_signal_with_contributions,
                      n_contributions=len(cashflows),
                      total_contributed=len(cashflows) * contribution,
                      cashflows=cashflows, rebalance_log=pd.DataFrame(log_rows))


# ---------------------------------------------------------------------------
# 전략 15: 이격도 기반 밴드매수 — 사용자 요청, 2026-07-27 (신규)
# ---------------------------------------------------------------------------

def _disparity_band_signal(price: pd.Series, ma_window: int = 60, lower_band: float = 92.0,
                            upper_band: float = 105.0) -> pd.Series:
    """
    이격도 = 종가/이동평균*100. `_hysteresis_states`와 반대 방향 로직(그쪽은 강세
    돌파에 진입하는 추세추종용, 이건 약세 과매도에도 진입하는 역추세/평균회귀용) —
    그래서 별도 함수로 분리한다. 이격도가 lower_band 이하로 떨어지면(과매도, 이평선
    대비 많이 빠짐) 진입, upper_band 이상으로 회복하면(과매수/평균회귀 완료) 청산.
    그 사이는 직전 상태 유지(히스테리시스). 신호는 그날 종가 확정 기준(미shift) —
    호출자(전략 함수)가 실행용으로 shift(1)한다.
    """
    ma = price.rolling(ma_window).mean()
    disparity = price / ma * 100
    valid = disparity.dropna().index
    d = disparity.loc[valid]

    state = np.empty(len(d), dtype=int)
    cur = 0
    for i in range(len(d)):
        v = d.iloc[i]
        if cur == 0 and v <= lower_band:
            cur = 1
        elif cur == 1 and v >= upper_band:
            cur = 0
        state[i] = cur
    return pd.Series(state, index=d.index, name="signal")


def strategy15_disparity_band(panel: pd.DataFrame, leveraged_symbol: str, cash_symbol: str = "SHY",
                               qqq_symbol: str = "QQQ", ma_window: int = 60,
                               lower_band: float = 92.0, upper_band: float = 105.0,
                               cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    QQQ `ma_window`일 이격도가 `lower_band`% 이하로 빠지면(과매도) 레버리지ETF 진입,
    `upper_band`%까지 회복하면(평균회귀 완료) 청산 — 전략2/10/13류(추세추종)와 정반대로
    "약세에 사서 반등에 판다"는 역추세 규칙. 신호는 그날 종가 확정 기준, 체결은 다음
    거래일부터(전략2/13와 동일 컨벤션).
    """
    sub = panel[[qqq_symbol, leveraged_symbol, cash_symbol]].dropna(how="any")
    qqq_close = sub[qqq_symbol]
    signal = _disparity_band_signal(qqq_close, ma_window=ma_window,
                                     lower_band=lower_band, upper_band=upper_band)

    idx = signal.index
    rets = eng.returns_from_prices(sub.loc[idx])
    lev_ret = rets[leveraged_symbol].fillna(0.0)

    w_lev = signal.shift(1).fillna(0.0)
    w_cash = 1.0 - w_lev
    weights = pd.DataFrame({leveraged_symbol: w_lev, cash_symbol: w_cash}, index=idx)

    nav, turnover = eng.simulate_nav(rets, weights, cost_pct_roundtrip=cost_pct_roundtrip)
    stats = _rotation_and_whipsaw_stats(signal, lev_ret)
    stats.update(dict(leveraged_symbol=leveraged_symbol, ma_window=ma_window,
                       lower_band=lower_band, upper_band=upper_band))
    return nav, stats


# ---------------------------------------------------------------------------
# 전략 16: 영구 적립 + on/off 레짐 신호 공용 엔진 — 사용자 요청, 2026-07-27
# (200일선/이격도밴드/일목균형표/듀얼모멘텀을 "매달 10만원 유입" 전제로 재실행하기 위한
#  공용 엔진. 신호가 켜져 있을 때 들어온 신규자금은 그날 바로 매수, 꺼져 있으면 대기
#  현금으로 쌓인다. 신호가 꺼짐->켜짐으로 바뀌는 날엔 그동안 쌓인 대기현금을 한번에
#  매수(레짐매수), 켜짐->꺼짐으로 바뀌는 날엔 보유 물량을 전량 매도해 현금화(레짐매도).
#  "매수/매도 횟수"는 이 두 종류의 매수(월 적립분 매수 + 레짐매수)와 레짐매도를 각각
#  센 것 — 실제 이 규칙을 손으로 따르는 사람이 낼 주문 횟수와 같다.)
# ---------------------------------------------------------------------------

def strategy_recurring_binary_regime(risk_prices: pd.Series, cash_prices: pd.Series,
                                      signal: pd.Series, contribution: float = 1.0,
                                      contribution_freq: str = "MS",
                                      cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    signal: 0/1, 그날 종가 확정 기준(미shift) — 이 함수가 내부에서 shift(1)해 다음
    거래일부터 실행한다(다른 전략들과 동일 컨벤션). risk_prices/cash_prices/signal의
    교집합 날짜에서만 동작.

    반환 nav = 보유주식 평가액 + 대기현금(둘 다 이미 합산됨 — "주식 평가금액 + 대기현금"
    을 그대로 원금 대비 배수로 보려면 letf_metrics.summarize_contribution_strategy를
    그대로 쓰면 된다, nav 자체가 이미 그 합이므로 별도 계산 불필요). extra에 stock_series/
    cash_series를 따로 담아 "지금 몇 %가 실제로 투자돼 있는지" 같은 분해도 가능하게 한다.
    """
    risk_prices = risk_prices.dropna()
    cash_prices = cash_prices.dropna()
    idx = risk_prices.index.intersection(cash_prices.index).intersection(signal.index)
    idx = idx.sort_values()
    risk_px = risk_prices.loc[idx]
    cash_px = cash_prices.loc[idx]
    exec_signal = signal.reindex(idx).shift(1).fillna(0.0).astype(int)
    cash_ret = cash_px.pct_change().fillna(0.0)
    half_cost = cost_pct_roundtrip / 2

    contrib_dates = _period_start_dates(idx, contribution_freq)

    shares = 0.0
    cash = 0.0
    prev_state = 0
    n_contribution_buys = 0
    n_regime_buys = 0
    n_regime_sells = 0
    cashflows = []

    nav = pd.Series(index=idx, dtype=float)
    stock_series = pd.Series(index=idx, dtype=float)
    cash_series = pd.Series(index=idx, dtype=float)

    for i, date in enumerate(idx):
        state = int(exec_signal.loc[date])
        price = risk_px.loc[date]

        if i > 0:
            cash *= (1 + cash_ret.loc[date])

            if state == 1 and prev_state == 0 and cash > 1e-12:
                shares += cash * (1 - half_cost) / price
                cash = 0.0
                n_regime_buys += 1
            elif state == 0 and prev_state == 1 and shares > 1e-12:
                cash += shares * price * (1 - half_cost)
                shares = 0.0
                n_regime_sells += 1

        if date in contrib_dates:
            if state == 1:
                shares += contribution * (1 - half_cost) / price
                n_contribution_buys += 1
            else:
                cash += contribution
            cashflows.append((date, -contribution))

        stock_val = shares * price
        stock_series.loc[date] = stock_val
        cash_series.loc[date] = cash
        nav.loc[date] = stock_val + cash
        prev_state = state

    return nav, dict(
        contribution=contribution, contribution_freq=contribution_freq,
        n_contributions=len(cashflows), total_contributed=len(cashflows) * contribution,
        cashflows=cashflows, stock_series=stock_series, cash_series=cash_series,
        n_contribution_buys=n_contribution_buys, n_regime_buys=n_regime_buys,
        n_regime_sells=n_regime_sells,
        n_buys=n_contribution_buys + n_regime_buys, n_sells=n_regime_sells,
        final_stock_value=float(stock_series.iloc[-1]), final_cash_value=float(cash_series.iloc[-1]),
    )


# ---------------------------------------------------------------------------
# 전략 17: 무한매수법(라오어) + 영구 적립(매달 신규 자금 유입) — 사용자 요청, 2026-07-27
# (전략8과 다른 점: 전략8은 "총자본을 n_units로 미리 등분"한 고정 풀 전제라 풀이
#  마르면 보유량 25% 매도로 구제하는 임시방편이 있었다. 이 버전은 자본이 매달 계속
#  들어오므로 그 구제 로직이 필요 없다 — 살 돈이 없으면 그냥 다음 달 적립까지 기다린다.
#  1"구좌"의 크기를 고정 달러액이 아니라 "그 달 적립금 1회분"으로 재정의한 것이 핵심
#  변경점, 나머지(평단가 대비 매수/목표가 매도) 규칙은 전략8과 동일.)
# ---------------------------------------------------------------------------

def strategy17_recurring_infinite_buying(prices: pd.Series, contribution: float = 1.0,
                                          contribution_freq: str = "MS", target_pct: float = 0.10,
                                          cost_pct_roundtrip: float = DEFAULT_COST) -> tuple[pd.Series, dict]:
    """
    매달 들어오는 적립금이 대기현금(cash)에 쌓인다. 그날 종가 기준(동일봉 체결, 전략8과
    동일 근거): 보유량이 없거나 종가<평단가면 대기현금에서 "1구좌"(=적립금 1회분)만큼
    매수(현금이 모자라면 그날은 건너뛰고 다음 달 적립까지 대기 — 전략8의 구좌소진 25%
    매도 구제책은 자본이 유한하지 않으므로 불필요). 종가>=평단가*(1+target_pct)면 전량
    매도해 현금화하고 새 사이클 시작. 매수/매도 모두 그날 종가로 결정·체결(룩어헤드
    아님 — 그날 이미 확정된 종가 기준 규칙).
    """
    px = prices.dropna()
    idx = px.index
    half_cost = cost_pct_roundtrip / 2
    contrib_dates = _period_start_dates(idx, contribution_freq)

    cash = 0.0
    shares = 0.0
    avg_cost = None
    cycle_start = None
    units_this_cycle = 0
    n_buys = 0
    n_sells = 0
    cashflows = []
    cycle_log = []

    nav = pd.Series(index=idx, dtype=float)
    stock_series = pd.Series(index=idx, dtype=float)
    cash_series = pd.Series(index=idx, dtype=float)

    for date in idx:
        price = px.loc[date]

        if date in contrib_dates:
            cash += contribution
            cashflows.append((date, -contribution))

        if shares > 0 and avg_cost is not None and price >= avg_cost * (1 + target_pct):
            proceeds = shares * price * (1 - half_cost)
            cash += proceeds
            cycle_log.append(dict(cycle_start=cycle_start, cycle_end=date, avg_cost=avg_cost,
                                   exit_price=price, units_used=units_this_cycle))
            shares, avg_cost, units_this_cycle, cycle_start = 0.0, None, 0, None
            n_sells += 1
        else:
            want_buy = (shares == 0) or (price < avg_cost)
            if want_buy and cash >= contribution - 1e-9:
                if cycle_start is None:
                    cycle_start = date
                shares_bought = contribution * (1 - half_cost) / price
                cost_basis_before = (avg_cost or 0.0) * shares
                shares += shares_bought
                cash -= contribution
                avg_cost = (cost_basis_before + contribution) / shares
                units_this_cycle += 1
                n_buys += 1

        stock_val = shares * price
        stock_series.loc[date] = stock_val
        cash_series.loc[date] = cash
        nav.loc[date] = stock_val + cash

    cycle_df = pd.DataFrame(cycle_log)
    return nav, dict(
        contribution=contribution, contribution_freq=contribution_freq, target_pct=target_pct,
        n_contributions=len(cashflows), total_contributed=len(cashflows) * contribution,
        cashflows=cashflows, stock_series=stock_series, cash_series=cash_series,
        n_buys=n_buys, n_sells=n_sells, n_cycles_completed=len(cycle_df), cycle_log=cycle_df,
        final_stock_value=float(stock_series.iloc[-1]), final_cash_value=float(cash_series.iloc[-1]),
    )


# ---------------------------------------------------------------------------
# 전략 18: 매수전용(never-sell) 신호타이밍 — 사용자 요청, 2026-07-27
# (전략16 strategy_recurring_binary_regime과의 차이: 전략16은 신호가 꺼지면 "매도"까지
#  하는 로테이션 전략이었다. 이 전략은 한번 산 물량은 절대 팔지 않는다 — 신호가 "사라"고
#  할 때만 그동안 쌓인 대기현금(이번 달 적립분 + 이전에 못 산 몫 전부)을 한번에 매수하고,
#  신호가 "사지마라"면 그냥 계속 현금을 쌓아둔다. "매수 진입 타이밍"만 조절하는 순수
#  적립식의 변형 — 청산/로테이션 개념 자체가 없다.)
# ---------------------------------------------------------------------------

def strategy_recurring_buy_on_signal(risk_prices: pd.Series, cash_prices: pd.Series,
                                      signal: pd.Series, contribution: float = 1.0,
                                      contribution_freq: str = "MS",
                                      cost_pct_roundtrip: float = DEFAULT_COST,
                                      invert: bool = False) -> tuple[pd.Series, dict]:
    """
    signal: 0/1, 그날 종가 확정 기준(미shift, 전략16과 동일 컨벤션 — 이 함수가 내부에서
    shift(1)한다). invert=False면 signal==1인 날 매수("위에 있으면 매수" 같은 원래 방향),
    invert=True면 signal==0인 날 매수(반대 방향 — "아래에 있으면 매수"). 매수 안 하는
    날엔 그 달 적립금이 대기현금에 그대로 쌓이고(현금은 cash_prices 수익률로 굴러감),
    매수 조건이 오면 그때까지 쌓인 대기현금 전액을 한번에 매수한다. **한번 산 물량은
    이후 신호가 반대로 바뀌어도 절대 팔지 않는다**(전략16과의 핵심 차이).
    """
    risk_prices = risk_prices.dropna()
    cash_prices = cash_prices.dropna()
    idx = risk_prices.index.intersection(cash_prices.index).intersection(signal.index)
    idx = idx.sort_values()
    risk_px = risk_prices.loc[idx]
    cash_px = cash_prices.loc[idx]
    exec_signal = signal.reindex(idx).shift(1).fillna(0.0).astype(int)
    if invert:
        exec_signal = 1 - exec_signal
    cash_ret = cash_px.pct_change().fillna(0.0)
    half_cost = cost_pct_roundtrip / 2

    contrib_dates = _period_start_dates(idx, contribution_freq)

    shares = 0.0
    cash = 0.0
    n_buys = 0
    cashflows = []

    nav = pd.Series(index=idx, dtype=float)
    stock_series = pd.Series(index=idx, dtype=float)
    cash_series = pd.Series(index=idx, dtype=float)

    for i, date in enumerate(idx):
        state = int(exec_signal.loc[date])
        price = risk_px.loc[date]

        if i > 0:
            cash *= (1 + cash_ret.loc[date])

        if date in contrib_dates:
            cash += contribution
            cashflows.append((date, -contribution))

        if state == 1 and cash > 1e-12:
            shares += cash * (1 - half_cost) / price
            cash = 0.0
            n_buys += 1

        stock_val = shares * price
        stock_series.loc[date] = stock_val
        cash_series.loc[date] = cash
        nav.loc[date] = stock_val + cash

    return nav, dict(
        contribution=contribution, contribution_freq=contribution_freq, invert=invert,
        n_contributions=len(cashflows), total_contributed=len(cashflows) * contribution,
        cashflows=cashflows, stock_series=stock_series, cash_series=cash_series,
        n_buys=n_buys, n_sells=0,
        final_stock_value=float(stock_series.iloc[-1]), final_cash_value=float(cash_series.iloc[-1]),
    )
