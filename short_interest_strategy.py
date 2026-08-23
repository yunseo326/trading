"""
short_interest_strategy.py — 2026-08-07. `short_interest_data.py`가 만든 격주
FINRA 공매도잔고 데이터를 SINGLE_NAME 신호 스키마(entry/stop_price)로 변환.
`insider_strategy.py`와 같은 이유로 별도 모듈(종목별 외생 이벤트 목록 필요).

가설(TASKS.md 2026-08-06 후속항목의 "공매도잔고 급증" 방향 채택): **공매도가
이미 크게 쌓인 상태(days-to-cover 높음)에서 추가로 더 크게 쌓이면(전기 대비
%증가 큼) 숏스퀴즈 리스크가 누적된다** — 진입은 롱(스퀴즈 발생 시 급등 포착),
반대편(공매도 급감=이미 스퀴즈 발생/커버링 완료 후) 가설은 이번 라운드 미시도
(QUESTIONS.md 기록). 격주 공시라 일단위 신호보다 훨씬 저빈도 — 신호일은 공개일
(`short_interest_data.build_publication_dates`, 정산일+영업일7일)로 룩어헤드 방지.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def squeeze_trigger_dates(si_df: pd.DataFrame, days_to_cover_min: float = 4.0,
                          change_pct_min: float = 20.0) -> list:
    """si_df: symbolCode/settlementDate/publicationDate/daysToCoverQuantity/
    changePercent 컬럼을 가진, 이미 한 종목으로 필터된 시계열(정산일 오름차순).
    반환: 조건을 만족한 공개일(publicationDate) 리스트."""
    cond = (si_df["daysToCoverQuantity"] >= days_to_cover_min) & (si_df["changePercent"] >= change_pct_min)
    return si_df.loc[cond, "publicationDate"].tolist()


def short_squeeze_signal(df: pd.DataFrame, trigger_dates: list, stop_pct: float = 0.075) -> pd.DataFrame:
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
