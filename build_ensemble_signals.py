"""
build_ensemble_signals.py — 2026-08-09, 사용자 지시 "다중 전략 결합 백테스트"
1단계: 생존 26개 중 신호 형식이 통일된(SINGLE_NAME, 일일 entry/stop_price) 15개
(survivor 11개 + S21/S22/S25/S26)의 신호를 S&P500 497종목 전체 유니버스(사용자
지시 "시장을 sp500 us 환경으로 한정")에서 균일하게 계산해 저장한다. 이후
run_ensemble_backtest.py가 이 신호들로 3가지 결합 규칙(과반수투표/레짐전환/
상반전략 교차확인)을 백테스트한다.

모멘텀/평균회귀/계절성 분류(사용자 승인):
  모멘텀(7): A1,A2,S3,S8,S13,S14,S25 — 돌파/추세추종 로직
  평균회귀(6): S4,S10,S17,S21,S22,S26 — 과매도반등/되돌림 로직
  계절성(2): S16,S18 — 레짐과 무관한 캘린더효과, 항상 참여

산출물: ensemble_signals.pkl — {"entry": {strat: DataFrame[date x symbol] bool},
"stop_price": {strat: DataFrame[date x symbol] float}, "regime": DataFrame,
"groups": {...}}
"""
from __future__ import annotations

import pickle
import time

import pandas as pd

import data as dt
import strategies as strat

US_START = "2006-09-01"
US_END = "2026-08-07"  # 2026-08-09 사용자 지시로 확장 — 실제 데이터 가용 최신일(QUESTIONS.md #49)

MOMENTUM = ["A1_volatility_breakout", "A2_timeseries_momentum", "S3_darvas_box",
           "S8_lw_volatility_breakout", "S13_nr7_breakout", "S14_adx_trend_breakout",
           "S25_macd_rsi_sma200"]
REVERSION = ["S4_rsi2_reversion", "S10_turtle_soup_reversal", "S17_fibonacci_retracement_bounce",
            "S21_rsi2_sma200_connors_exit", "S22_rsi_adx_ibs", "S26_rsi14_sma200_dip"]
SEASONAL = ["S16_turn_of_month", "S18_pre_holiday_effect"]
ALL_15 = MOMENTUM + REVERSION + SEASONAL


def main():
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start=US_START, end=US_END, use_cache=True)
    print(f"universe: {len(uni)}/{len(syms)} symbols fetched", flush=True)

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=US_END, use_cache=True)
    regime = dt.classify_regime(us500, confirm_days=5)
    print("regime distribution:", regime["trend_label"].value_counts().to_dict(), flush=True)

    entry_by_strat = {}
    stop_by_strat = {}
    for name in ALL_15:
        t0 = time.time()
        fn = strat.SINGLE_NAME[name]
        entry_cols, stop_cols = {}, {}
        for sym, df in uni.items():
            sig = fn(df)
            entry_cols[sym] = sig["entry"].astype(bool)
            stop_cols[sym] = sig["stop_price"]
        # 종목별 상장기간이 달라 union-정렬 시 결측이 생기고, bool 컬럼이 NaN과
        # 섞이면 dtype이 object가 돼(True/False/NaN) 나중에 astype(int)가
        # "cannot convert float NaN to integer"로 죽는다 — 결측을 False로 메워
        # 진짜 bool dtype으로 고정(ensemble backtest 실행 중 실제로 겪은 버그).
        entry_by_strat[name] = pd.DataFrame(entry_cols).sort_index().fillna(False).astype(bool)
        stop_by_strat[name] = pd.DataFrame(stop_cols).sort_index()
        n_signals = int(entry_by_strat[name].sum().sum())
        print(f"{name}: {n_signals}개 신호 ({time.time()-t0:.1f}s)", flush=True)

    with open("ensemble_signals.pkl", "wb") as f:
        pickle.dump({
            "entry": entry_by_strat, "stop_price": stop_by_strat, "regime": regime,
            "groups": {"momentum": MOMENTUM, "reversion": REVERSION, "seasonal": SEASONAL},
        }, f)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
