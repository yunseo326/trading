"""
letf_engine.py — 일별 목표비중(weights) -> NAV 시뮬레이터.

체결 컨벤션(룩어헤드 방지): 각 전략 함수는 "그 날 종가로 확정한 목표비중"을 만들고,
`simulate_nav`에 넘기기 전에 이미 **하루 shift**해서 넘긴다(즉 t일 종가 기준으로 정한
비중이 t+1일 수익률부터 적용됨). 데이터가 종가(Adj Close) 단일가라 문자 그대로 "다음날
시가 체결"은 재현할 수 없어 다음날 종가~종가 수익률로 근사한다 — 시가/종가 갭이 크지
않은 이상 결과에 미치는 영향은 미미하다고 보고 진행하되, QUESTIONS.md에 근사임을 기록.

거래비용: 왕복(round-trip) cost_pct를 파라미터로 받아 회전율(turnover)에 곱해 그날 수익률에서
차감한다. turnover = 0.5 * sum(|Δweight|) (포트폴리오 전체가 한 번 갈아탈 때 turnover=1.0).
"""

from __future__ import annotations

import pandas as pd

DEFAULT_ROUNDTRIP_COST = 0.0005  # 왕복 0.05%


def returns_from_prices(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.pct_change()


def open_aware_returns(close: pd.DataFrame, open_: pd.DataFrame,
                        weights: pd.DataFrame) -> pd.DataFrame:
    """
    "다음날 시가 체결" 정밀화(TASKS.md P5-5) — 자산별로 그 날 비중이 전날과 달라진
    (진입/청산) 날은 시가 기준 부분수익률을, 비중이 그대로 유지된 날은 통상적인
    종가~종가 수익률을 적용한다. `weights`는 이미 실행용으로 shift(1)까지 끝낸 상태
    (weights.loc[t] = t일에 실제로 들고 있는 비중)라고 가정 — 그래서 weights 자체의
    전일 대비 변화가 곧 "그 날 거래가 실제로 일어났는가"를 말해준다.

    - 진입일(비중이 늘어난 날): entry_ret = close[t]/open[t] - 1 (그 날 시가에 사서
      그 날 종가까지 보유한 몫만 수익)
    - 청산일(비중이 줄어든 날): exit_ret = open[t]/close[t-1] - 1 (전날 종가부터 그 날
      시가까지만 보유 — 그 이후엔 이미 팔려서 없음)
    - 비중 불변일: 통상적인 close_ret = close[t]/close[t-1] - 1

    close, open_, weights는 모두 같은 컬럼(자산)이어야 한다.

    **주의**: 이 함수는 비중이 0<->1 사이를 오가는 "완전 로테이션"(전략2/7/10/13류)
    전제로 만들어졌다. 변동성타겟팅(S11)처럼 비중이 연속적으로(예: 0.6->0.7) 조금씩
    바뀌는 전략에 그대로 쓰면 "이미 보유 중이던 몫"까지 그 날 새로 산 것처럼 취급해
    틀린다 — 그런 전략엔 적용하지 말 것.
    """
    cols = weights.columns
    c = close.reindex(columns=cols)
    o = open_.reindex(columns=cols)

    close_ret = c.pct_change()
    entry_ret = c / o - 1
    exit_ret = o / c.shift(1) - 1

    prev_w = weights.shift(1).fillna(0.0)
    entering = weights > prev_w
    exiting = weights < prev_w

    ret = close_ret.where(~entering, entry_ret)
    ret = ret.where(~exiting, exit_ret)
    return ret


def simulate_nav(returns: pd.DataFrame, weights: pd.DataFrame,
                  cost_pct_roundtrip: float = DEFAULT_ROUNDTRIP_COST,
                  initial_nav: float = 1.0) -> tuple[pd.Series, pd.Series]:
    """
    returns, weights: 같은 컬럼(자산), 같은 날짜 인덱스로 정렬돼 있어야 한다(reindex 필수 —
    누락 자산수익률은 0으로 채움, 어차피 그 자산 비중이 0이면 곱해서 0).
    weights는 호출자가 이미 원하는 만큼 shift 완료한 상태로 넘긴다(이 함수는 shift 안 함).

    반환: (nav, turnover) — turnover는 날짜별 회전율(로그/분석용).
    """
    cols = weights.columns
    r = returns.reindex(index=weights.index, columns=cols).fillna(0.0)
    w = weights.fillna(0.0)

    gross_ret = (w * r).sum(axis=1)
    turnover = 0.5 * w.diff().abs().sum(axis=1)
    turnover.iloc[0] = 0.5 * w.iloc[0].abs().sum()  # 최초 진입도 회전율로 계산(초기 비용 반영)
    cost_drag = turnover * cost_pct_roundtrip

    net_ret = gross_ret - cost_drag
    nav = initial_nav * (1 + net_ret).cumprod()
    nav.iloc[0] = initial_nav * (1 + net_ret.iloc[0])
    return nav, turnover


def count_rotations(weights: pd.DataFrame, asset_col: str) -> int:
    """asset_col 비중이 0<->0아님으로 전환된(진입/청산) 횟수."""
    is_in = (weights[asset_col].fillna(0) > 1e-9).astype(int)
    return int(is_in.diff().abs().fillna(0).sum())


def periodic_rebalance_nav(returns: pd.DataFrame, target_weights: dict,
                            rebalance_freq: str = "QS",
                            cost_pct_roundtrip: float = DEFAULT_ROUNDTRIP_COST,
                            initial_nav: float = 1.0) -> tuple[pd.Series, pd.Series]:
    """
    고정 목표비중으로 주기적(분기/월 등) 리밸런싱. 리밸런싱 사이에는 비중이 자연스럽게
    표류(drift)하다가 리밸런싱일에 target_weights로 복귀 — HFEA/9Sig류 고정비중 전략용.
    returns 컬럼 = target_weights의 키와 동일해야 한다.
    """
    assets = list(target_weights.keys())
    idx = returns.index
    r = returns[assets].fillna(0.0)

    period_starts = pd.date_range(idx[0], idx[-1], freq=rebalance_freq)
    rebal_dates = set()
    for ps in period_starts:
        after = idx[idx >= ps]
        if len(after):
            rebal_dates.add(after[0])
    rebal_dates.add(idx[0])

    sleeve = {a: target_weights[a] * initial_nav for a in assets}
    nav = pd.Series(index=idx, dtype=float)
    turnover = pd.Series(0.0, index=idx)

    for i, date in enumerate(idx):
        if i > 0:
            for a in assets:
                sleeve[a] *= (1 + r.loc[date, a])
        total = sum(sleeve.values())

        if date in rebal_dates and i > 0:
            cur_w = {a: sleeve[a] / total for a in assets} if total > 0 else target_weights
            to = 0.5 * sum(abs(cur_w[a] - target_weights[a]) for a in assets)
            turnover.loc[date] = to
            total *= (1 - to * cost_pct_roundtrip)
            sleeve = {a: target_weights[a] * total for a in assets}

        nav.loc[date] = total

    return nav, turnover
