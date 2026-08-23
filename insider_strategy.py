"""
insider_strategy.py — 2026-08-06. `insider_data.py`가 만든 클러스터 이벤트(티커,
트리거일)를 SINGLE_NAME 신호 스키마(entry/stop_price)로 변환. 순수 가격데이터만
쓰는 strategies.py 함수들과 달리 종목별 외생 이벤트 목록이 필요해 별도 모듈로
분리(ARCHITECTURE.md §5/§6과 같은 원칙).

체결 관례: 트리거일(FILING_DATE, 이미 공개된 정보)을 신호일로 삼아 그 날의
`entry=1`을 세팅 — engine.py 관례대로 신호가 세팅된 바의 "다음 거래일 시가"에
체결되므로 공시일 당일 시가/종가를 앞서 아는 룩어헤드는 없다. 청산 규칙은 이
전략 고유의 것이 없어(원 브리프가 청산 방식을 지정하지 않음) 다른 전략과 동일한
stop_pct/rr sweep에 전적으로 맡긴다(exit_signal 없음).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def insider_cluster_signal(df: pd.DataFrame, trigger_dates: list, stop_pct: float = 0.075) -> pd.DataFrame:
    sig = pd.DataFrame({"entry": 0, "stop_price": np.nan}, index=df.index)
    if not trigger_dates:
        return sig
    idx = df.index
    entry_dates = set()
    for td in trigger_dates:
        pos = idx.searchsorted(pd.Timestamp(td))
        if pos < len(idx):
            entry_dates.add(idx[pos])
    entry_dates = sorted(entry_dates)
    sig.loc[entry_dates, "entry"] = 1
    sig.loc[entry_dates, "stop_price"] = df.loc[entry_dates, "close"] * (1 - stop_pct)
    return sig
