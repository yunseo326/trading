"""
run_fundamentals_strategies.py — 2026-08-07 배치 실행: PBR+F스코어+가치+모멘텀 /
가치+모멘텀 / PBR+F스코어 / 퀄리티팩터 4개 전략을 `swing_screens.
backtest_periodic_selection`(S23/S24와 동일 프레임)으로 stop%(5/7.5/10%) x
RR(1:1~4:1) 그리드 백테스트. 금융/부동산 섹터 제외(fundamentals_data.py 사유
참고), 월간 리밸런싱.

**XBRL 데이터 가용 시점 한계**: SEC XBRL 상세 태깅 의무화는 대형 가속제출자
기준 2009년경부터라, 이 프로젝트의 표준 US 기간(2006-09~)을 그대로 써도
PBR/F스코어 패널은 실질적으로 2009~2010년 이후부터 채워진다(그 이전은
자연스럽게 NaN -> 선정 대상에서 제외, 인위적 기간 단축이 아니라 데이터 자체의
한계).
"""
from __future__ import annotations

import pickle
import time
import warnings

import pandas as pd

import data as dt
import fundamentals_strategy as fst
import swing_screens as ss

warnings.filterwarnings("ignore")

US_START = "2006-09-01"
US_END = "2024-12-31"
STOP_GRID = [0.05, 0.075, 0.10]
RR_GRID = [1.0, 2.0, 3.0, 4.0]
VALUE_BOTTOM_PCT = 0.30
QUALITY_MIN_SCORE = 7.0
MOMENTUM_TOP_PCT = 0.30


def load_universe(tickers):
    uni = dt.fetch_universe(tickers, start=US_START, end=US_END, use_cache=True)
    index_df = dt.fetch_ohlcv("US500", start=US_START, end=US_END, use_cache=True)
    print(f"universe: {len(uni)}/{len(tickers)} symbols fetched, index rows={len(index_df)}", flush=True)
    return uni, index_df


def main():
    with open("fundamentals_snapshots.pkl", "rb") as f:
        snapshots = pickle.load(f)
    print(f"펀더멘털 스냅샷 보유 종목: {len(snapshots)}", flush=True)

    uni, index_df = load_universe(list(snapshots.keys()))
    regime = dt.classify_regime(index_df, confirm_days=5)
    regime.to_csv("fundamentals_regime.csv")

    price_panel = dt.close_panel(uni)
    pbr_panel, fscore_panel = fst.build_panels(snapshots, price_panel)
    pbr_panel.to_pickle("fundamentals_pbr_panel.pkl")
    fscore_panel.to_pickle("fundamentals_fscore_panel.pkl")
    print(f"PBR 패널 결측아님 비율: {pbr_panel.notna().mean().mean():.1%}, "
         f"F스코어 패널 결측아님 비율: {fscore_panel.notna().mean().mean():.1%}", flush=True)

    value_sel = fst.pbr_value_selections(pbr_panel, bottom_pct=VALUE_BOTTOM_PCT, freq="M")
    quality_sel = fst.fscore_quality_selections(fscore_panel, min_score=QUALITY_MIN_SCORE, freq="M")
    momentum_sel = ss.momentum_12_1_selections(price_panel, top_pct=MOMENTUM_TOP_PCT, freq="M")

    strategies = {
        "QUALITY": quality_sel,
        "PBR_FSCORE": fst.intersect_selections(value_sel, quality_sel),
        "VALUE_MOMENTUM": fst.intersect_selections(value_sel, momentum_sel),
        "PBR_FSCORE_VALUE_MOMENTUM": fst.intersect_selections(value_sel, quality_sel, momentum_sel),
    }
    for name, sel in strategies.items():
        n_dates = len(sel)
        n_avg = (sum(len(v) for v in sel.values()) / n_dates) if n_dates else 0
        print(f"{name}: {n_dates}개 리밸런싱일, 평균 {n_avg:.1f}종목/회", flush=True)

    with open("fundamentals_selections.pkl", "wb") as f:
        pickle.dump(strategies, f)

    results: dict[tuple, dict] = {}
    for name, sel in strategies.items():
        if not sel:
            print(f"{name}: 선정 결과 없음, 스킵", flush=True)
            continue
        for stop_pct in STOP_GRID:
            for rr in RR_GRID:
                t0 = time.time()
                trades, eq = ss.backtest_periodic_selection(
                    uni, sel, market="US", weight_scheme="equal", stop_pct=stop_pct, rr=rr)
                results[(name, stop_pct, rr)] = {"trades": trades, "equity": eq}
                print(f"{name} stop={stop_pct} rr={rr}: n_trades={len(trades)} "
                     f"({time.time()-t0:.1f}s)", flush=True)
                with open("fundamentals_trades.pkl", "wb") as f:
                    pickle.dump(results, f)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
