"""
letf_data.py — 레버리지 ETF 자산배분/로테이션 전략(ALPHA_LOG.md §5) 전용 데이터 계층.

기존 data.py는 stop-loss 체결 시뮬레이션용으로 배당 미반영 Close를 표준 스키마로 쓴다
(ARCHITECTURE.md §2). 이 서브프로젝트는 반대로 **배당 재투자 반영 total return(Adj Close)**
이 필요하므로 별도 캐시/함수로 분리한다 — data.py의 표준 스키마는 건드리지 않는다.

Requires: FinanceDataReader (이미 requirements.txt에 있음)
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd
import FinanceDataReader as fdr

CACHE_DIR = Path("./letf_cache")
CACHE_DIR.mkdir(exist_ok=True)

# 참고용 상장일(공식 상장일과 FDR이 실제로 데이터를 주는 첫 날짜는 며칠 차이날 수 있음 —
# fetch_total_return이 반환하는 실제 첫 인덱스를 신뢰의 기준으로 삼는다).
LISTING_DATES = {
    "TQQQ": "2010-02-11",
    "QLD": "2006-06-21",
    "QQQ": "1999-03-10",
    "SGOV": "2020-05-26",
    "SHY": "2002-07-22",
    "UPRO": "2009-06-25",
    "TMF": "2009-04-16",
    "AGG": "2003-09-29",
    "VEU": "2007-03-08",
    "EFA": "2001-08-14",
    "BND": "2007-04-10",
    "BIL": "2007-05-30",
    "SPY": "2000-01-01",  # 훨씬 이전(1993)이지만 이 프로젝트 비교군에선 QQQ 대체용
}


def fetch_total_return(symbol: str, start: str = "1990-01-01", end: str | None = None,
                        use_cache: bool = True) -> pd.Series:
    """
    배당 재투자 반영 total-return 종가(Adj Close) 시계열을 반환한다.

    FDR의 US Adj Close는 배당+분할 조정가다(주1). 상장 전 구간은 FDR이 아예 행을 주지
    않으므로 별도 결측 처리가 필요 없다 — 반환된 인덱스가 곧 유효 거래일이다.
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    cache_path = CACHE_DIR / f"{symbol}_{start}_{end}.parquet"
    if use_cache and cache_path.exists():
        s = pd.read_parquet(cache_path)[symbol]
        return s

    raw = fdr.DataReader(symbol, start, end)
    if raw is None or raw.empty:
        raise ValueError(f"{symbol}: FDR returned no data for {start}..{end}")
    col = "Adj Close" if "Adj Close" in raw.columns else "Close"
    s = raw[col].copy()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s > 0]
    s.name = symbol
    s.to_frame().to_parquet(cache_path)
    return s


def build_panel(symbols: list[str], start: str = "1990-01-01", end: str | None = None,
                 use_cache: bool = True) -> pd.DataFrame:
    """
    여러 종목의 total-return 종가를 날짜 기준 outer-join한 패널.
    상장 전 구간은 NaN으로 남겨둔다(각 전략에서 자기 필요 구간만 dropna해서 씀) —
    여기서 미리 inner-join하면 가장 늦게 상장한 종목(TQQQ)이 전체를 잘라먹는다.
    """
    cols = {}
    for sym in symbols:
        cols[sym] = fetch_total_return(sym, start=start, end=end, use_cache=use_cache)
    panel = pd.DataFrame(cols).sort_index()
    return panel


def trading_days_index(panel: pd.DataFrame, symbols: list[str]) -> pd.DatetimeIndex:
    """symbols가 모두 거래 가능한(NaN 없는) 날짜만 남긴 인덱스."""
    sub = panel[symbols].dropna(how="any")
    return sub.index


def fetch_adjusted_ohlc(symbol: str, start: str = "1990-01-01", end: str | None = None,
                         use_cache: bool = True) -> pd.DataFrame:
    """
    배당 재투자 반영 조정 OHLC(일목균형표처럼 고가/저가 채널이 필요한 지표용).
    FDR이 같은 프레임에 비조정 Close와 Adj Close를 함께 주므로, 그 비율
    (Adj Close / Close — 배당락일마다만 계단식으로 바뀌고 그 사이는 일정한 승수)을
    비조정 Open/High/Low에 그대로 곱해 조정 채널을 만든다(표준 back-adjustment 방식,
    근사가 아니라 FDR/Yahoo가 종가에 적용하는 것과 같은 승수를 High/Low에도 적용한 것).
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    cache_path = CACHE_DIR / f"{symbol}_ohlc_{start}_{end}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    raw = fdr.DataReader(symbol, start, end)
    if raw is None or raw.empty:
        raise ValueError(f"{symbol}: FDR returned no data for {start}..{end}")
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    raw = raw[(raw[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]

    ratio = raw["Adj Close"] / raw["Close"]
    df = pd.DataFrame({
        "open": raw["Open"] * ratio,
        "high": raw["High"] * ratio,
        "low": raw["Low"] * ratio,
        "close": raw["Adj Close"],
    })
    df.to_parquet(cache_path)
    return df


SHILLER_CAPE_URL = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"


def fetch_shiller_cape(use_cache: bool = True) -> pd.Series | None:
    """
    Robert Shiller 홈페이지의 공식 CAPE(경기조정 P/E) 월별 시계열(SOURCES.md 기록,
    CLAUDE.md §4 신뢰 소스 — 논문/학계 공식 데이터). 실패하면 None을 반환하고 호출자가
    CLAUDE.md §9 대체 규칙(고정값 파라미터)으로 폴백해야 한다 — 이 함수 자체는 예외를
    삼키고 조용히 None만 돌려준다(네트워크가 막힌 환경에서도 나머지 파이프라인이 죽지
    않도록).

    반환: 월별 CAPE, 인덱스는 각 달 1일(Timestamp) — Shiller 원자료가 "YYYY.MM" 소수
    표기라 정밀도 문제(1871.1 vs 1871.10)를 피하려 반올림해서 파싱한다. 데이터는 특정
    시점(파싱 시점) 이후로는 갱신이 끊길 수 있음 — 최신 구간은 호출자가 ffill 등으로
    보완하되 그 사실을 결과에 명시해야 한다.
    """
    cache_path = CACHE_DIR / "shiller_cape.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)["cape"]

    try:
        req = urllib.request.Request(SHILLER_CAPE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_bytes = resp.read()
        raw = pd.read_excel(io.BytesIO(raw_bytes), sheet_name="Data", header=7)
        raw = raw.dropna(subset=["Date"])
        year = (raw["Date"] // 1).astype(int)
        month = ((raw["Date"] - year).round(2) * 100).round().astype(int).clip(1, 12)
        dates = pd.to_datetime({"year": year, "month": month, "day": 1})
        cape = pd.Series(raw["CAPE"].values, index=dates, name="cape").sort_index()
        cape = cape.dropna()
        cape.to_frame().to_parquet(cache_path)
        return cape
    except Exception:
        return None
