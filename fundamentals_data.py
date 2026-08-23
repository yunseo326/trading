"""
fundamentals_data.py — 2026-08-07. SEC XBRL `companyfacts` API로 S&P500 종목의
point-in-time 펀더멘털(장부가치/이익/현금흐름/유동성/매출 등)을 재구성한다.
PBR+F스코어/가치+모멘텀/퀄리티팩터 3전략(QUESTIONS.md §30, TASKS.md 2026-08-06)의
데이터 기반.

**핵심 원칙 — 룩어헤드 금지(CLAUDE.md 고정 규칙 #6)**: 모든 값은 "PERIOD_OF_REPORT"
(회계기간 종료일)가 아니라 **FILED 날짜**(그 값이 실제로 공개된 날짜) 기준으로
point-in-time에 배치한다. 10-K는 회계연도 종료 후 통상 60~90일 뒤에 제출되므로,
회계연도 종료일을 신호일로 쓰면 수개월치 룩어헤드가 생긴다.

**연간(10-K, fp=FY) 데이터만 사용** — Piotroski 원 논문과 동일한 연간 갱신
주기. PBR의 분자(시가총액)만 매일 갱신되는 가격(`data.py` 기존 OHLCV)과 결합해
일별로 움직이고, 분모(장부가치/발행주식수)는 최근 10-K 시점에 고정 — Fama-French
스타일 팩터 구성과 동일한 관행(장부가치는 연 1회, 가격은 매일).

**태그 비일관성에 대한 폴백 체인**: 회사마다 같은 개념에 다른 XBRL 태그를 쓴다
(예: 은행은 AssetsCurrent/LiabilitiesCurrent 자체가 없음 — 대차대조표가
유동/비유동 구분을 안 함, 소매/에너지 기업은 GrossProfit 태그가 아예 없는 경우
많음, 매출 태그는 ASC606 도입(~2018) 전후로 바뀜). 아래 `_first_available`이
태그 우선순위 리스트를 순서대로 시도한다 — 전부 없으면 그 항목은 NaN(해당
연도의 그 F스코어 서브지표는 판정 보류, 전체 기업 제외가 아니라 그 항목만
결측 처리).

**금융/리츠 섹터 제외**: 은행·보험·리츠는 대차대조표 구조 자체가 일반 기업과
달라(유동/비유동 구분 없음, 레버리지가 사업모델의 정상적 일부) F스코어의
레버리지·유동비율 서브지표가 의미를 갖지 못한다 — 가치평가 실무에서도 표준적으로
제외하는 관행(QUESTIONS.md에 확인요망으로 기록).
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HEADERS = {"User-Agent": "quant-research contact@example.com"}
CACHE_DIR = Path("./data_cache/fundamentals")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CIK_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

EXCLUDED_SECTORS = {"Financials", "Real Estate"}

# tag priority: first tag found in a company's us-gaap facts wins
TAG_CHAINS = {
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],  # fallback to assets-equity computed later if absent
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
           "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "assets_current": ["AssetsCurrent"],
    "liabilities_current": ["LiabilitiesCurrent"],
    "revenues": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"],
    "gross_profit": ["GrossProfit"],
    "cogs": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfServices"],
    "shares": ["CommonStockSharesOutstanding"],
}


def fetch_cik_map(use_cache: bool = True) -> dict[str, int]:
    cache_path = CACHE_DIR / "cik_map.json"
    if use_cache and cache_path.exists():
        return json.loads(cache_path.read_text())
    req = urllib.request.Request(CIK_MAP_URL, headers=HEADERS)
    data = json.loads(urllib.request.urlopen(req, timeout=30).read())
    m = {row["ticker"]: row["cik_str"] for row in data.values()}
    cache_path.write_text(json.dumps(m))
    return m


def fetch_company_facts(cik: int, use_cache: bool = True) -> dict | None:
    cache_path = CACHE_DIR / f"facts_{cik}.json"
    if use_cache and cache_path.exists():
        return json.loads(cache_path.read_text())
    url = FACTS_URL.format(cik=cik)
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        data = json.loads(urllib.request.urlopen(req, timeout=30).read())
    except Exception as e:
        print(f"CIK {cik}: fetch failed ({e})")
        return None
    cache_path.write_text(json.dumps(data))
    return data


def _tag_series(gaap: dict, tag: str) -> pd.DataFrame:
    """One us-gaap tag -> DataFrame of annual (10-K, fp=FY, form=10-K) datapoints:
    fy_end (period end), filed, val. Duration tags (income/CFO) use the 'end'
    of the annual duration; instant tags (assets/equity) use their own 'end'.

    Two SEC-XBRL-specific correctness fixes:
    1. **fp=='FY' does not guarantee an annual duration** — many 10-Ks also embed
       an unaudited "selected quarterly financial data" footnote table whose
       facts get tagged form='10-K', fp='FY' even though they cover one quarter.
       For duration facts (those with a 'start'), require the span to be
       ~330-400 days so quarterly-footnote contamination is excluded; instant
       facts (assets/equity/shares, no 'start') have no such check.
    2. **Point-in-time = FIRST disclosure, not latest** — companyfacts returns
       every historical datapoint ever filed, including a given fiscal year's
       figures re-shown as prior-year comparatives in LATER 10-Ks. Keeping the
       latest 'filed' per fy_end would silently look ahead (e.g. FY2024's
       number effectively backdated to a FY2025 10-K's filed date). Keep the
       EARLIEST filed date per fy_end instead — the first time the market
       actually saw that year's number (10-K/A restatements a company files
       for accounting errors are a known, accepted exception where the
       restated value legitimately supersedes at ITS OWN later filed date, but
       that is rare enough for S&P500 constituents that this project follows
       the same "don't special-case rare restatements" choice already made for
       insider-trade dedup elsewhere — QUESTIONS.md).
    """
    if tag not in gaap:
        return pd.DataFrame(columns=["fy_end", "filed", "val"])
    rows = []
    for unit, points in gaap[tag].get("units", {}).items():
        if unit not in ("USD", "shares"):
            continue
        for p in points:
            if p.get("form") not in ("10-K", "10-K/A"):
                continue
            if p.get("fp") != "FY":
                continue
            start = p.get("start")
            if start is not None:
                span_days = (pd.Timestamp(p["end"]) - pd.Timestamp(start)).days
                if not (330 <= span_days <= 400):
                    continue
            rows.append({"fy_end": p["end"], "filed": p["filed"], "val": p["val"]})
    if not rows:
        return pd.DataFrame(columns=["fy_end", "filed", "val"])
    df = pd.DataFrame(rows).sort_values(["fy_end", "filed"])
    return df.groupby("fy_end", as_index=False).first()


def _first_available(gaap: dict, chain: list[str]) -> pd.DataFrame:
    for tag in chain:
        df = _tag_series(gaap, tag)
        if not df.empty:
            return df
    return pd.DataFrame(columns=["fy_end", "filed", "val"])


_CLEAN_SPLIT_RATIOS = [2, 3, 4, 5, 6, 7, 8, 10, 1 / 2, 1 / 3, 1 / 4, 1 / 5]


def _adjust_shares_for_splits(shares: pd.Series) -> pd.Series:
    """`data.fetch_ohlcv` returns split-adjusted prices (FDR convention, e.g.
    the 2024-02-26 WMT 3:1 split leaves NO jump in the price series — verified
    directly against FDR output). Point-in-time share counts from XBRL are raw
    (jump discretely at the real split date), so `market_cap = adj_price x
    raw_shares` would be wrong by the split factor on either side of a split
    date. Fix: detect year-over-year share-count ratios close to a clean split
    factor and rescale every EARLIER value by that factor, putting the whole
    series on the SAME "as if the split always existed" basis the price series
    already uses. Ordinary buybacks/issuance (the vast majority of yearly
    moves) never land within 3% of an integer ratio, so this only fires on
    real splits — verified against WMT's real 2024 3:1 split as a test case."""
    s = shares.copy().astype(float)
    n = len(s)
    for i in range(1, n):
        prev, cur = s.iloc[i - 1], s.iloc[i]
        if pd.isna(prev) or pd.isna(cur) or prev <= 0:
            continue
        ratio = cur / prev
        for clean in _CLEAN_SPLIT_RATIOS:
            if abs(ratio - clean) / clean < 0.03:
                s.iloc[:i] = s.iloc[:i] * clean
                break
    return s


def extract_annual_snapshots(facts: dict) -> pd.DataFrame:
    """CIK companyfacts JSON -> one row per fiscal year (10-K), point-in-time
    fields: fy_end, filed (신호 가능일), assets/liabilities/equity/net_income/
    cfo/assets_current/liabilities_current/revenues/gross_profit/cogs/shares."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    dei = facts.get("facts", {}).get("dei", {})
    series = {k: _first_available(gaap, chain) for k, chain in TAG_CHAINS.items()}
    # dei EntityCommonStockSharesOutstanding as a shares fallback (cover page, very reliable)
    dei_shares = _tag_series(dei, "EntityCommonStockSharesOutstanding") if "EntityCommonStockSharesOutstanding" in dei else pd.DataFrame()

    base = series["assets"][["fy_end", "filed"]].drop_duplicates()
    if base.empty:
        return pd.DataFrame()
    out = base.copy()
    for k, df in series.items():
        if df.empty:
            out[k] = np.nan
            continue
        merged = out[["fy_end"]].merge(df[["fy_end", "val"]], on="fy_end", how="left")
        out[k] = merged["val"].values
    if out["shares"].isna().any() and not dei_shares.empty:
        # dei's own 'fy_end' is the cover-page "as of" date (near the FILING date,
        # not the fiscal year end) -> align by 'filed' (same 10-K submission),
        # not by 'fy_end', or every dei-only company would merge to all-NaN.
        dei_by_filed = dei_shares.rename(columns={"val": "dei_val"})[["filed", "dei_val"]]
        dei_by_filed["filed"] = pd.to_datetime(dei_by_filed["filed"])
        merged = out[["filed"]].copy()
        merged["filed"] = pd.to_datetime(merged["filed"])
        merged = merged.merge(dei_by_filed, on="filed", how="left")
        out["shares"] = out["shares"].where(out["shares"].notna(), merged["dei_val"].values)

    # fallback: liabilities = assets - equity when the direct tag is missing
    missing_liab = out["liabilities"].isna() & out["assets"].notna() & out["equity"].notna()
    out.loc[missing_liab, "liabilities"] = out.loc[missing_liab, "assets"] - out.loc[missing_liab, "equity"]
    # fallback: gross_profit = revenues - cogs when the direct tag is missing
    missing_gp = out["gross_profit"].isna() & out["revenues"].notna() & out["cogs"].notna()
    out.loc[missing_gp, "gross_profit"] = out.loc[missing_gp, "revenues"] - out.loc[missing_gp, "cogs"]

    out["fy_end"] = pd.to_datetime(out["fy_end"])
    out["filed"] = pd.to_datetime(out["filed"])
    out = out.sort_values("fy_end").reset_index(drop=True).drop(columns=["cogs"])
    out["shares"] = _adjust_shares_for_splits(out["shares"])
    return out


def fetch_all_snapshots(tickers: list[str], use_cache: bool = True) -> dict[str, pd.DataFrame]:
    cik_map = fetch_cik_map(use_cache=use_cache)
    out = {}
    for i, t in enumerate(tickers):
        cik = cik_map.get(t)
        if cik is None:
            print(f"{t}: no CIK found, skipped")
            continue
        facts = fetch_company_facts(cik, use_cache=use_cache)
        if facts is None:
            continue
        snap = extract_annual_snapshots(facts)
        if snap.empty:
            print(f"{t}: no usable annual snapshots, skipped")
            continue
        out[t] = snap
        if not use_cache or not (CACHE_DIR / f"facts_{cik}.json").exists():
            time.sleep(0.15)
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(tickers)} tickers processed", flush=True)
    return out


if __name__ == "__main__":
    import data as dt
    listing_syms = dt.get_index_constituents("S&P500")
    import FinanceDataReader as fdr
    listing = fdr.StockListing("S&P500")
    sector_map = dict(zip(listing["Symbol"].astype(str), listing["Sector"].astype(str)))
    tickers = [s.replace(".", "-") for s in listing_syms
              if sector_map.get(s, "") not in EXCLUDED_SECTORS]
    print(f"펀더멘털 대상 종목(금융/리츠 제외): {len(tickers)}/{len(listing_syms)}")
    snapshots = fetch_all_snapshots(tickers)
    import pickle
    with open("fundamentals_snapshots.pkl", "wb") as f:
        pickle.dump(snapshots, f)
    print(f"완료: {len(snapshots)}종목 스냅샷 저장")
