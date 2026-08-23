"""
build_kr_market_cap_panel.py — 2026-08-09, "전체 전략 확장" Phase B.

`build_market_cap_panel.py`(SEC XBRL 기반, 미국 전용)는 KR 종목을 커버 못 한다 —
SEC EDGAR는 미국 상장사만 공시한다. FDR에도 KR 발행주식수의 진짜 포인트인타임
과거 이력은 제공되지 않는다(`fdr.StockListing('KRX')`는 오늘자 스냅샷만 줌,
CLAUDE.md §9 "FDR에서 그 이전 구간이 안정적으로 받아지는지 먼저 확인" 기준으로
확인한 결과 — 과거 시점별 발행주식수 이력 API 자체가 없음).

**채택한 근사(한계 문서화, QUESTIONS.md 기록)**: `market_cap(t,sym) = 현재
발행주식수(fdr.StockListing 'Stocks' 컬럼, 고정값) x close(t)`. 발행주식수는
분할/증자/감자가 있을 때만 바뀌고 평소엔 안정적이므로, **상대적 시가총액 순위**
(이 프로젝트에서 시가총액을 쓰는 유일한 용도 — capacity_grid_lib의 mktcap_asc/desc
교체기준, 순위 비교용이지 절대금액이 트레이드 손익 계산에 들어가지 않음)에는
합리적인 근사지만, 절대 시가총액 값 자체나 분할/증자가 있었던 종목의 과거 시점
정확도는 보장하지 않는다. S1-S20/A-C 배치의 KR 24개 스크리닝 종목에만 적용
(전체 KOSPI/KOSDAQ 재구축 아님 — 그 배치가 실제로 거래한 종목만).

산출물: s1_s20_kr_market_cap_panel.pkl (index=날짜, columns=24개 KR종목, value=근사
시가총액)
"""
from __future__ import annotations

import pickle

import FinanceDataReader as fdr
import pandas as pd

import data as dt

with open("s1_s20_batch_trades.pkl", "rb") as f:
    _batch = pickle.load(f)

kr_syms = sorted({t.symbol for (name, market), payload in _batch.items()
                  if market == "KR" for t in payload["trades"]})
print(f"KR 대상 종목: {len(kr_syms)}개")

listing = fdr.StockListing("KRX").set_index("Code")
shares = listing["Stocks"].reindex(kr_syms)
print("발행주식수 결측:", shares.isna().sum(), "/", len(kr_syms))

cfg_start = "2014-09-01"
uni = dt.fetch_universe(kr_syms, start=cfg_start, end="2024-12-31", use_cache=True)
close_panel = dt.close_panel(uni)

mc_panel = close_panel.mul(shares, axis=1)
mc_panel.to_pickle("s1_s20_kr_market_cap_panel.pkl")
print("panel shape:", mc_panel.shape)
print("결측 비율:", mc_panel.isna().mean().mean())
print(mc_panel.tail(2).iloc[:, :5])
