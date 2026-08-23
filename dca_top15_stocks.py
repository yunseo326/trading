"""
dca_top15_stocks.py — 사용자 후속 질문(2026-07-27): "지금 시가총액 15위 안에 있는 주식에
적립매수랑 9sig 매수방식을 사용했다면 나오는 수익률도 비교해줘".

**종목 선정(2026-07-27 기준, 3개 독립 소스로 교차확인 — SOURCES.md 기록)**:
NVDA/AAPL/GOOGL/MSFT/AMZN/TSM/AVGO/META/TSLA/BRK-B/LLY(순위 상위권 공통 확인) +
Samsung/SK hynix(원 랭킹엔 있으나 미국 OTC 예탁증서 대신 **원 상장 거래소(KRX) 티커
005930/000660 사용** — OTC 대체증서는 유동성이 낮아 백테스트에 부적합, KR 프로젝트가
이미 FDR로 이 티커들을 다루는 인프라가 있음) + MU + WMT(SpaceX·Saudi Aramco 제외분
대체 — 아래 참고).

**제외 2종목과 대체**: (1) SpaceX — 3개 소스 모두 top10위권으로 보고하지만 비상장
기업이라 연속 시가 데이터 자체가 없어(비정기 텐더오퍼 평가액일 뿐) FDR로 조달 불가.
(2) Saudi Aramco — 사우디 타다울(Tadawul) 거래소 상장이라 FDR(미국/한국 중심) 조달
범위 밖. 두 종목 모두 QUESTIONS.md에 기록, 다음 순위 종목(Walmart, JPMorgan 등) 중
Walmart로 1개만 대체(총 15개 유지, 나머지 1자리는 이미 확정된 13개+Micron+Walmart로 채움).

**9Sig는 "보정판"(scale_signal_with_contributions=True)만 사용** — §7-4에서 "책 원문"
방식이 구조적으로 결함 있음이 이미 확정됐으므로(ALPHA_LOG.md §7-4) 15종목에 그 결함을
반복 확인하는 대신, 실제로 쓸 만한 보정판으로만 비교한다(원문판도 원하면 손쉽게 추가
가능 — QUESTIONS.md 기록).

**통화 주의**: 005930/000660(KRW 표시가) + AGG(USD 표시 채권)를 같은 9Sig 슬리브에서
리밸런싱하는 것은 실제로는 원화-달러 환전이 필요한 다국통화 포트폴리오이지만, 이 분석은
비율 지표(XIRR/MOIC)만 계산하므로 환율 변동 자체를 반영하지 않는다(QUESTIONS.md 기록,
DCA/9Sig 배치 전체의 기존 통화 가정과 동일선상).

출력: top15_full_history.csv, top15_rolling_5y.csv
"""

from __future__ import annotations

import time

import pandas as pd

import letf_data as ld
import letf_engine as eng
import letf_metrics as met
import letf_strategies as st

COST = eng.DEFAULT_ROUNDTRIP_COST
CONTRIBUTION = 1.0
CONTRIB_FREQ = "MS"

TOP15 = {
    "NVDA": "Nvidia", "AAPL": "Apple", "GOOGL": "Alphabet", "MSFT": "Microsoft",
    "AMZN": "Amazon", "TSM": "TSMC(ADR)", "AVGO": "Broadcom", "005930": "삼성전자(KRX)",
    "TSLA": "Tesla", "META": "Meta", "000660": "SK하이닉스(KRX)", "MU": "Micron",
    "BRK-B": "Berkshire Hathaway", "LLY": "Eli Lilly", "WMT": "Walmart",
}


def full_history(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker, name in TOP15.items():
        px = panel[ticker].dropna()

        nav, extra = st.strategy14_recurring_dca(px, contribution=CONTRIBUTION,
                                                  contribution_freq=CONTRIB_FREQ,
                                                  cost_pct_roundtrip=COST)
        r = met.summarize_contribution_strategy(nav, extra["cashflows"], f"DCA_{ticker}")
        r["ticker"], r["name"], r["mode"] = ticker, name, "DCA"
        rows.append(r)

        sub = panel[[ticker, "AGG"]].dropna(how="any")
        nav9, extra9 = st.strategy5c_nine_sig_recurring(
            sub, stock_col=ticker, bond_col="AGG", contribution=CONTRIBUTION,
            contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST,
            scale_signal_with_contributions=True)
        r9 = met.summarize_contribution_strategy(nav9, extra9["cashflows"], f"9Sig_{ticker}")
        r9["ticker"], r9["name"], r9["mode"] = ticker, name, "9Sig_scaled"
        rows.append(r9)

    return pd.DataFrame(rows)


def rolling_5y(panel: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for ticker in TOP15:
        idx = panel[ticker].dropna().index
        t0 = time.time()

        def dca_fn(start, end, ticker=ticker):
            px = panel[ticker].loc[start:end]
            nav, extra = st.strategy14_recurring_dca(px, contribution=CONTRIBUTION,
                                                      contribution_freq=CONTRIB_FREQ,
                                                      cost_pct_roundtrip=COST)
            return nav, extra["cashflows"]

        df = met.rolling_window_xirr(dca_fn, idx, horizon_years=5, step_months=3)
        df["ticker"], df["mode"] = ticker, "DCA"
        frames.append(df)

        idx9 = panel[[ticker, "AGG"]].dropna(how="any").index

        def ninesig_fn(start, end, ticker=ticker):
            sub = panel[[ticker, "AGG"]].loc[start:end]
            nav, extra = st.strategy5c_nine_sig_recurring(
                sub, stock_col=ticker, bond_col="AGG", contribution=CONTRIBUTION,
                contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST,
                scale_signal_with_contributions=True)
            return nav, extra["cashflows"]

        df9 = met.rolling_window_xirr(ninesig_fn, idx9, horizon_years=5, step_months=3)
        df9["ticker"], df9["mode"] = ticker, "9Sig_scaled"
        frames.append(df9)

        print(f"  {ticker}: DCA {len(df)}윈도우 / 9Sig {len(df9)}윈도우, {time.time()-t0:.1f}초")

    return pd.concat(frames, ignore_index=True)


def main():
    print("[1/3] 데이터 다운로드...")
    panel = ld.build_panel(list(TOP15.keys()) + ["AGG"])
    for t in TOP15:
        s = panel[t].dropna()
        print(f"  {t:8s} {TOP15[t]:20s} {s.index[0].date()} ~ {s.index[-1].date()} ({len(s)}일)")

    print("[2/3] 전체기간 요약...")
    full_df = full_history(panel)
    full_df.to_csv("top15_full_history.csv", index=False)
    print(full_df[["ticker", "name", "mode", "start", "xirr", "moic", "mdd_pct"]]
          .sort_values(["mode", "xirr"], ascending=[True, False]).to_string(index=False))

    print("[3/3] 5년 롤링(경량 다중검증)...")
    roll_df = rolling_5y(panel)
    roll_df.to_csv("top15_rolling_5y.csv", index=False)

    print("완료: top15_full_history.csv / top15_rolling_5y.csv")


if __name__ == "__main__":
    main()
