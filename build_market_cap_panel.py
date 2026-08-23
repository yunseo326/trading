"""
build_market_cap_panel.py — 2026-08-08, 사용자 지시("진짜 시가총액 순으로 할 방법은
없어?"): S21-S24 거래대금(달러볼륨) 3분위 근사를 실제 시가총액 3분위로 교체하기 위한
포인트인타임 시가총액 패널 구축.

market_cap(t, symbol) = shares_outstanding(as-of t, 가장 최근 10-K FILED<=t 기준,
fundamentals_data.py가 만든 point-in-time 분기별X연간 스냅샷) x close(t)
(data.py 캐시 OHLCV, 이미 스플릿조정됨 — fundamentals_data._adjust_shares_for_splits가
동일 기준으로 shares도 스플릿조정해뒀음).

**룩어헤드 없음**: 각 날짜 t에서 그 시점까지 실제로 공시된(filed<=t) 가장 최근 주식수만
사용(forward-fill). filed 이전 날짜는 NaN으로 남김(과거로 backward-fill 안 함 — 미래
정보를 과거에 쓰는 것을 피함).

**한계(문서화, ALPHA_LOG 기록)**: XBRL 구조화 데이터 의무화가 대형가속납부자 기준
2009회계연도부터라 2006~2009년 구간은 대부분 종목이 NaN — 이 기간은 3분위 평균
계산에서 자연히 제외되고 2009~2024년 데이터로 평균이 계산됨(거래대금 패널은 전체
기간 커버하는 것과 다른 점, 문서화 필요).
"""
import pickle

import numpy as np
import pandas as pd

import data as dt

dv_panel = pd.read_pickle("new_strategies_dollar_vol_panel.pkl")
symbols = list(dv_panel.columns)
date_index = dv_panel.index

with open("fundamentals_snapshots_full.pkl", "rb") as f:
    snaps = pickle.load(f)

# --------------------------------------------------------------------------- #
# local shares-only fallback for tickers where fundamentals_data.py's
# TAG_CHAINS["shares"] (CommonStockSharesOutstanding + dei EntityCommonStock-
# SharesOutstanding-on-10-K-only) came back all-NaN. Some companies (AOS, ACN,
# META, TSN, ...) never tag the exact "outstanding" concept on their 10-K at
# all -- only "issued" or the duration-fact weighted-average share count.
# Implemented HERE (not by editing fundamentals_data.py's shared TAG_CHAINS)
# to avoid touching a file another concurrent session may be iterating on for
# its own F-score/PBR work -- this is purely additive, market-cap-panel-local.
# --------------------------------------------------------------------------- #
import fundamentals_data as fd

FALLBACK_SHARE_TAGS = ["CommonStockSharesIssued", "WeightedAverageNumberOfSharesOutstandingBasic",
                       "WeightedAverageNumberOfDilutedSharesOutstanding"]


def _local_shares_fallback(cik: int) -> pd.DataFrame:
    facts = fd.fetch_company_facts(cik, use_cache=True)
    if facts is None:
        return pd.DataFrame(columns=["fy_end", "filed", "val"])
    gaap = facts.get("facts", {}).get("us-gaap", {})
    return fd._first_available(gaap, FALLBACK_SHARE_TAGS)


cik_map = fd.fetch_cik_map()
n_patched = 0
for sym in symbols:
    snap = snaps.get(sym)
    if snap is not None and not snap.empty and snap["shares"].notna().any():
        continue
    cik = cik_map.get(sym)
    if cik is None:
        continue
    fallback = _local_shares_fallback(cik)
    if fallback.empty:
        continue
    fallback = fallback.rename(columns={"val": "shares_fb"})
    fallback["fy_end"] = pd.to_datetime(fallback["fy_end"])
    fallback["filed"] = pd.to_datetime(fallback["filed"])
    fallback["shares_fb"] = fd._adjust_shares_for_splits(fallback["shares_fb"])
    if snap is None or snap.empty:
        snaps[sym] = fallback.rename(columns={"shares_fb": "shares"})
    else:
        snap = snap.copy()
        snap["fy_end"] = pd.to_datetime(snap["fy_end"])
        merged = snap.merge(fallback[["fy_end", "shares_fb"]], on="fy_end", how="left")
        snap["shares"] = snap["shares"].where(snap["shares"].notna(), merged["shares_fb"].values)
        snaps[sym] = snap
    n_patched += 1
print(f"local shares fallback patched {n_patched} tickers")

sp500 = dt.get_index_constituents("S&P500")
syms_for_fetch = [s.replace(".", "-") for s in sp500]
uni = dt.fetch_universe(syms_for_fetch, start="2006-09-01", end="2024-12-31", use_cache=True)
close_panel = dt.close_panel(uni)
close_panel = close_panel.reindex(index=date_index, columns=symbols)

mc_cols = {}
coverage_start = {}
for sym in symbols:
    snap = snaps.get(sym)
    if snap is None or snap.empty or snap["shares"].isna().all():
        mc_cols[sym] = pd.Series(np.nan, index=date_index)
        continue
    s = snap.dropna(subset=["shares"]).sort_values("filed")
    shares_series = pd.Series(s["shares"].values, index=pd.DatetimeIndex(s["filed"]))
    shares_series = shares_series[~shares_series.index.duplicated(keep="last")]
    shares_on_dates = shares_series.reindex(date_index.union(shares_series.index)).sort_index()
    shares_on_dates = shares_on_dates.ffill()
    shares_on_dates = shares_on_dates.reindex(date_index)
    # before first filing: NaN (no lookahead backward-fill)
    first_filed = shares_series.index.min()
    shares_on_dates.loc[date_index < first_filed] = np.nan
    mc_cols[sym] = shares_on_dates * close_panel[sym]
    coverage_start[sym] = first_filed

mc_panel = pd.DataFrame(mc_cols, index=date_index)
mc_panel.to_pickle("new_strategies_market_cap_panel.pkl")

n_valid_per_sym = mc_panel.notna().sum()
print("symbols with 0 valid market-cap days:", (n_valid_per_sym == 0).sum())
print("median coverage days per symbol:", n_valid_per_sym.median(), "/ total days:", len(date_index))
print("median first-filed date:", pd.Series(list(coverage_start.values())).median())
print("panel shape:", mc_panel.shape)
print(mc_panel.tail(2).iloc[:, :5])
