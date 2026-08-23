"""
insider_data.py — 2026-08-06, 사용자 지시("내부자 클러스터 매수" 실험).

데이터 소스: SEC EDGAR 구조화 Form 3/4/5 데이터셋(분기별 zip, 2003년~, API키 불필요,
https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/)
— CLAUDE.md §4 "신뢰 소스"(정부 1차 공시데이터) 조건 충족. 개인정보/포트폴리오 데이터가
아닌 SEC 공개 공시라 검색 쿼리 제한 규칙과 무관. KR은 스코프 아웃(DART API는 무료지만
API 키 발급이 필요해 이 환경에서 즉시 불가 — QUESTIONS.md 기록).

방법론(룩어헤드 없음):
- SUBMISSION.tsv의 FILING_DATE(공시 접수일, 실제 거래일 TRANS_DATE가 아님)를 신호일로
  쓴다 — 거래일 기준으로 신호를 만들면 공시 지연(최대 2영업일, 이전에는 더 길었음)만큼
  룩어헤드가 생긴다. FILING_DATE 자체도 이미 알려진 정보이므로, 체결은 기존 프로젝트
  관례대로 신호일 종가 기준 다음 거래일 시가(t+1 open)로 처리(engine.py가 그대로 적용).
- "클러스터": 한 종목에 대해 서로 다른 내부자(RPTOWNERCIK) `window_days`일 이내에
  공개시장매수(TRANS_CODE='P', TRANS_ACQUIRED_DISP_CD='A')를 `min_insiders`명 이상 접수.
  트리거일 = 그 조건을 처음 만족시킨 시점의 FILING_DATE(사후적으로 고르는 게 아니라
  그 시점까지의 누적 정보로만 판단 — 매 분기 파일을 시간순으로 처리하며 룩어헤드 없이
  롤링 카운트).
"""
from __future__ import annotations

import time
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd

HEADERS = {"User-Agent": "quant-research contact@example.com"}
CACHE_DIR = Path("./data_cache/insider")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip"


def _quarters(start_year: int = 2006, start_q: int = 3, end_year: int = 2024, end_q: int = 4) -> list[str]:
    out = []
    y, q = start_year, start_q
    while (y, q) <= (end_year, end_q):
        out.append(f"{y}q{q}")
        q += 1
        if q > 4:
            q = 1
            y += 1
    return out


def fetch_quarter_buys(q: str, use_cache: bool = True) -> pd.DataFrame:
    """One quarter's open-market insider PURCHASES, minimal columns:
    ticker, filing_date, owner_cik, trans_shares, trans_price. Cached as
    parquet so re-runs don't re-download/re-parse ~14MB zips."""
    cache_path = CACHE_DIR / f"buys_{q}.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    req = urllib.request.Request(BASE_URL.format(q=q), headers=HEADERS)
    try:
        raw = urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:
        print(f"{q}: download failed ({e}), skipped")
        return pd.DataFrame(columns=["ticker", "filing_date", "owner_cik", "trans_shares", "trans_price"])

    z = zipfile.ZipFile(BytesIO(raw))
    with z.open("SUBMISSION.tsv") as f:
        sub = pd.read_csv(f, sep="\t", usecols=["ACCESSION_NUMBER", "FILING_DATE", "ISSUERTRADINGSYMBOL"],
                          dtype=str, on_bad_lines="skip")
    with z.open("NONDERIV_TRANS.tsv") as f:
        trans = pd.read_csv(f, sep="\t",
                            usecols=["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_ACQUIRED_DISP_CD",
                                    "TRANS_SHARES", "TRANS_PRICEPERSHARE"],
                            dtype=str, on_bad_lines="skip")
    with z.open("REPORTINGOWNER.tsv") as f:
        owner = pd.read_csv(f, sep="\t", usecols=["ACCESSION_NUMBER", "RPTOWNERCIK"],
                            dtype=str, on_bad_lines="skip")

    buys = trans[(trans["TRANS_CODE"] == "P") & (trans["TRANS_ACQUIRED_DISP_CD"] == "A")]
    merged = buys.merge(sub, on="ACCESSION_NUMBER", how="inner").merge(
        owner.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER", how="left")
    merged = merged.dropna(subset=["ISSUERTRADINGSYMBOL", "FILING_DATE", "RPTOWNERCIK"])
    merged = merged[merged["ISSUERTRADINGSYMBOL"].str.strip() != ""]

    out = pd.DataFrame({
        "ticker": merged["ISSUERTRADINGSYMBOL"].str.strip().str.upper(),
        "filing_date": pd.to_datetime(merged["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
        "owner_cik": merged["RPTOWNERCIK"],
        "trans_shares": pd.to_numeric(merged["TRANS_SHARES"], errors="coerce"),
        "trans_price": pd.to_numeric(merged["TRANS_PRICEPERSHARE"], errors="coerce"),
    }).dropna(subset=["filing_date"])
    out.to_parquet(cache_path)
    return out


def fetch_all_buys(start_year: int = 2006, end_year: int = 2024, use_cache: bool = True) -> pd.DataFrame:
    frames = []
    for q in _quarters(start_year, 3, end_year, 4):
        t0 = time.time()
        df = fetch_quarter_buys(q, use_cache=use_cache)
        frames.append(df)
        print(f"{q}: {len(df)} open-market buy rows ({time.time()-t0:.1f}s)", flush=True)
        if not use_cache or not (CACHE_DIR / f"buys_{q}.parquet").exists():
            time.sleep(0.2)  # SEC fair-access courtesy delay on real downloads only
    return pd.concat(frames, ignore_index=True)


def build_cluster_events(buys: pd.DataFrame, window_days: int = 30, min_insiders: int = 2) -> pd.DataFrame:
    """Rolling, causal (no lookahead) cluster detection per ticker: at each
    distinct filing_date for a ticker, count DISTINCT owner_cik with a buy
    filed in [date - window_days, date] (inclusive, trailing only). Flags a
    trigger the first date the count reaches `min_insiders` (rising edge —
    consecutive dates that still satisfy the condition don't re-trigger).
    Two-pointer sliding window per ticker (O(n) in that ticker's row count,
    not O(n^2)) since rows are already sorted by filing_date within a group."""
    from collections import Counter

    events = []
    window = pd.Timedelta(days=window_days)
    for ticker, g in buys.sort_values("filing_date").groupby("ticker", sort=False):
        # Pre-aggregate to one entry per unique date -> list of owner_ciks
        # that filed that day, so a multi-owner day is fully counted before
        # the trigger check (rather than mid-day, which would undercount).
        by_date = g.groupby("filing_date")["owner_cik"].apply(list)
        uniq_dates = by_date.index.to_numpy()
        owner_lists = by_date.tolist()
        n = len(uniq_dates)
        counts: Counter = Counter()
        lo = 0
        was_triggered = False
        for hi in range(n):
            d = uniq_dates[hi]
            for o in owner_lists[hi]:
                counts[o] += 1
            window_start = d - window.to_numpy()
            while uniq_dates[lo] < window_start:
                for o in owner_lists[lo]:
                    counts[o] -= 1
                    if counts[o] == 0:
                        del counts[o]
                lo += 1
            n_distinct = len(counts)
            if n_distinct >= min_insiders:
                if not was_triggered:
                    events.append({"ticker": ticker, "trigger_date": pd.Timestamp(d),
                                   "n_distinct_insiders": n_distinct})
                was_triggered = True
            else:
                was_triggered = False
    return pd.DataFrame(events).sort_values(["ticker", "trigger_date"]).reset_index(drop=True)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    buys = fetch_all_buys()
    buys.to_parquet("insider_buys_all.parquet")
    print(f"총 {len(buys)}건 공개시장매수 로우, {buys['ticker'].nunique()}개 티커")
    events = build_cluster_events(buys, window_days=30, min_insiders=2)
    events.to_csv("insider_cluster_events.csv", index=False)
    print(f"클러스터 이벤트(2명+/30일): {len(events)}건, {events['ticker'].nunique()}개 티커")
