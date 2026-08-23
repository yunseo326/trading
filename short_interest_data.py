"""
short_interest_data.py — 2026-08-07, 사용자 지시("계속 진행해줄래?" — 2026-08-06
스코프아웃 항목 재개, QUESTIONS.md §30/TASKS.md 참고).

데이터 소스: FINRA 격주 공매도잔고(consolidatedShortInterest), 무료·키불필요.
- 대량 다운로드: `https://cdn.finra.org/equity/otcmarket/biweekly/shrt{YYYYMMDD}.csv`
  (settlementDate 기준 파일명, 유효한 정산일이 아니면 403).
- 정확한 정산일 목록은 쿼리 API(`api.finra.org`)로 먼저 확보(한 종목 쿼리 시
  파티션 필터 없이도 해당 종목의 모든 정산일이 함께 반환됨 — 그 날짜 집합을
  전체 정산일 캘린더로 재사용, 종목마다 다시 조회할 필요 없음).

**중요한 데이터 한계(사전 확인, QUESTIONS.md 기록 예정)**: 이 프로젝트의 표준
US 기간(2006-09~2024-12)과 달리, FINRA 공매도잔고는 **2017-12-29부터만 조회
가능**(그 이전은 404/403 — API가 실제로 그렇게 응답, 페이지네이션 버그가
아니라 진짜 데이터 보존기간 한계). 따라서 이 전략만 예외적으로 짧은
기간(~7년, 2018~2024)으로 walk-forward를 진행한다 — CLAUDE.md §9의
"이전 구간이 불안정하면 현재 범위를 유지하고 이유를 기록" 원칙과 동일하게 처리.

**룩어헤드 방지**: FINRA는 정산일(settlementDate) 기준 익영업일 2일 내 접수
마감, **접수 후 영업일 5일 뒤(=정산일+영업일 7일)에 일반 공개**(FINRA 공식
공시 스케줄 확인, 2025년 스케줄 예시: 11/14(금) 정산 → 11/25(화) 공개 = 영업일
7일). 신호일은 정산일이 아니라 **공개일**(settlement_date + 7 영업일)로 잡아
룩어헤드를 막는다.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

HEADERS = {"User-Agent": "Mozilla/5.0"}
CACHE_DIR = Path("./data_cache/short_interest")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CDN_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
QUERY_URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
PUBLICATION_LAG_BDAYS = 7


def fetch_settlement_dates(anchor_symbol: str = "AAPL") -> list[str]:
    """전체 정산일 캘린더 확보 — 유동성 큰 종목 하나를 필터 없이 조회하면
    그 종목이 존재했던 전체 정산일이 다 딸려온다(대형주라 결측 없음이 확인됨)."""
    cache_path = CACHE_DIR / "settlement_dates.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    body = json.dumps({
        "limit": 5000,
        "compareFilters": [{"fieldName": "symbolCode", "fieldValue": anchor_symbol, "compareType": "EQUAL"}],
    }).encode()
    req = urllib.request.Request(QUERY_URL, data=body,
                                 headers={**HEADERS, "Content-Type": "application/json", "Accept": "application/json"},
                                 method="POST")
    data = json.loads(urllib.request.urlopen(req, timeout=30).read())
    dates = sorted(set(row["settlementDate"] for row in data))
    cache_path.write_text(json.dumps(dates))
    return dates


def fetch_one_date(settlement_date: str, use_cache: bool = True) -> pd.DataFrame:
    d = settlement_date.replace("-", "")
    cache_path = CACHE_DIR / f"shrt{d}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)
    url = CDN_URL.format(d=d)
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        raw = urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:
        print(f"{settlement_date}: download failed ({e}), skipped")
        return pd.DataFrame(columns=["symbolCode", "settlementDate", "currentShortPositionQuantity",
                                     "previousShortPositionQuantity", "averageDailyVolumeQuantity",
                                     "daysToCoverQuantity", "changePercent"])
    df = pd.read_csv(pd.io.common.BytesIO(raw), sep="|", quoting=3, engine="python", on_bad_lines="skip")
    keep = ["symbolCode", "settlementDate", "currentShortPositionQuantity",
           "previousShortPositionQuantity", "averageDailyVolumeQuantity",
           "daysToCoverQuantity", "changePercent"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df.to_parquet(cache_path)
    return df


def fetch_all(end_date: str = "2024-12-31", use_cache: bool = True) -> pd.DataFrame:
    """모든 정산일 데이터를 병합, `end_date` 이후는 잘라낸다(이 프로젝트의 표준
    US 종료일 2024-12-31과 맞춤 — data.fetch_ohlcv 캐시가 그 이후는 없음)."""
    dates = fetch_settlement_dates()
    dates = [d for d in dates if d <= end_date]
    frames = []
    for i, d in enumerate(dates):
        t0 = time.time()
        df = fetch_one_date(d, use_cache=use_cache)
        frames.append(df)
        if not use_cache or not (CACHE_DIR / f"shrt{d.replace('-','')}.parquet").exists():
            time.sleep(0.3)
        if (i + 1) % 20 == 0 or i == len(dates) - 1:
            print(f"{i+1}/{len(dates)} dates fetched ({d}, {time.time()-t0:.1f}s last)", flush=True)
    return pd.concat(frames, ignore_index=True)


def build_publication_dates(settlement_dates: pd.Series) -> pd.Series:
    """정산일 -> 공개일(영업일 +7) — 룩어헤드 방지용 신호일."""
    return settlement_dates + pd.tseries.offsets.BDay(PUBLICATION_LAG_BDAYS)


if __name__ == "__main__":
    df = fetch_all()
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    df["publicationDate"] = build_publication_dates(df["settlementDate"])
    df.to_parquet("short_interest_all.parquet")
    print(f"총 {len(df)}행, {df['symbolCode'].nunique()}종목, "
         f"{df['settlementDate'].min().date()}~{df['settlementDate'].max().date()}")
