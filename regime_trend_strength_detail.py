"""
regime_trend_strength_detail.py — 2026-08-06, 사용자 후속 질문 3개:
  1. classify_regime_trend_strength의 강세/약세/횡보 문턱값·휩쏘 판단 방식을
     명시적으로 재출력(코드는 §4-14/§9와 동일, 이번엔 수치를 직접 찍어서 확인).
  2. S21-S24 x 5단계 조합에서 승률/평균수익률(%)/E[R]/평균 보유기간이 레짐별로
     달라지는지 (regime_trend_strength_s21_s24.py의 E[R]-only 매트릭스를 확장).
  3. 휩쏘(confirm_days=5로 확정되기 전, 원시(c0) 판정과 확정(c5) 판정이 갈리는
     구간)에 걸린 트레이드는 실제로 진입/청산이 그냥 일어나는지(현재 구조상 이
     레짐 라벨이 S21-S24의 진입을 막지 않음 — 태깅 전용), 그리고 그런 트레이드가
     안정 구간 트레이드보다 성과가 다른지.

새 백테스트 없음 — 기존 new_strategies_trades.pkl 재사용, 레짐 재계산만.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import data as dt

pd.set_option("display.width", 160)

MIN_SAMPLE = 30
LEVELS = ["extreme_bear", "bear", "neutral", "bull", "extreme_bull"]
BEST_CONFIG = {
    "S21": (0.10, 1.0),
    "S22": (0.075, 4.0),
    "S23": (0.075, 4.0),
    "S24": (0.05, 3.0),
}


def main():
    idx = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31")
    panel = pd.read_parquet("breadth_universe_close_panel.parquet")
    universe = {sym: panel[[sym]].rename(columns={sym: "close"}).assign(
        open=panel[sym], high=panel[sym], low=panel[sym], volume=1.0).dropna()
        for sym in panel.columns}

    # ---------------------------------------------------------- Q1: thresholds + whipsaw
    ts0 = dt.classify_regime_trend_strength(idx, universe=universe, confirm_days=0)
    ts5 = dt.classify_regime_trend_strength(idx, universe=universe, confirm_days=5)

    print("=" * 70)
    print("Q1. 문턱값 (score, 0-100):")
    print("  score <  25            -> extreme_bear")
    print("  25   <= score <  45     -> bear")
    print("  45   <= score <  55     -> neutral (횡보)")
    print("  55   <= score <  75     -> bull")
    print("  score >= 75            -> extreme_bull")
    print("  (모멘텀 vs 125일선 + 변동성비율(부호반전) + 드로다운 + 시장폭, 4개")
    print("   구성요소 각각 252일 롤링 백분위 순위 0-100 -> 동일가중 평균)")
    print()
    raw_flips = (ts0["trend_label"].dropna() != ts0["trend_label"].dropna().shift()).sum()
    confirmed_flips = (ts5["trend_label"].dropna() != ts5["trend_label"].dropna().shift()).sum()
    print(f"휩쏘 판단: confirm_days=5 -- 새 판정이 5거래일 연속 유지돼야 라벨 전환.")
    print(f"  즉시반영(c0) 전환 횟수: {raw_flips}  vs  확정(c5) 전환 횟수: {confirmed_flips}")
    print(f"  (확정방지로 억제된 전환: {raw_flips - confirmed_flips}건, {100*(raw_flips-confirmed_flips)/raw_flips:.1f}%)")

    # whipsaw-affected day set: raw label disagrees with the eventually-confirmed label
    disagree = (ts0["trend_label"] != ts5["trend_label"]) & ts0["trend_label"].notna() & ts5["trend_label"].notna()
    print(f"  전체 {len(ts5)}일 중 원시/확정 라벨이 다른 날: {disagree.sum()}일 ({100*disagree.mean():.1f}%) -- 이 날짜에 진입한 트레이드가 '휩쏘 구간' 태깅 대상")

    # ---------------------------------------------------------- load trades once
    print("\nnew_strategies_trades.pkl 로딩 중 (197MB)...")
    with open("new_strategies_trades.pkl", "rb") as f:
        by_key = pickle.load(f)

    rows = []
    for strategy, (stop_pct, rr) in BEST_CONFIG.items():
        entry = by_key.get((strategy, stop_pct, rr))
        trades = entry["trades"] if isinstance(entry, dict) else entry
        for t in trades:
            entry_date = pd.Timestamp(t.entry_date)
            exit_date = pd.Timestamp(t.exit_date)
            lookup_date = entry_date if entry_date in ts5.index else (
                ts5.index[ts5.index <= entry_date][-1] if len(ts5.index[ts5.index <= entry_date]) else None)
            if lookup_date is None:
                continue
            lvl5 = ts5["trend_label"].loc[lookup_date]
            lvl0 = ts0["trend_label"].loc[lookup_date] if lookup_date in ts0.index else np.nan
            if pd.isna(lvl5):
                continue
            holding_days = np.busday_count(entry_date.date(), exit_date.date())
            pct_return = t.pnl / (t.shares * t.entry_price) if t.shares else np.nan
            rows.append({
                "strategy": strategy, "entry_date": entry_date, "exit_date": exit_date,
                "r_multiple": t.r_multiple, "pct_return": pct_return, "win": t.r_multiple > 0,
                "holding_days": holding_days, "level_c5": lvl5, "level_c0": lvl0,
                "whipsaw": (not pd.isna(lvl0)) and (lvl0 != lvl5),
            })
    tagged = pd.DataFrame(rows)
    tagged.to_csv("regime_trend_strength_detail_tagged.csv", index=False)
    print(f"태깅된 트레이드: {len(tagged)}건")

    # ---------------------------------------------------------- Q2: full metrics matrix
    print("\n" + "=" * 70)
    print("Q2. 전략 x 5단계 상세 지표 (승률 / 평균수익률% / E[R] / 평균보유일)")
    detail = tagged.groupby(["strategy", "level_c5"]).agg(
        n=("r_multiple", "count"),
        win_rate=("win", "mean"),
        avg_pct_return=("pct_return", "mean"),
        er=("r_multiple", "mean"),
        avg_holding_days=("holding_days", "mean"),
    ).reindex(pd.MultiIndex.from_product([BEST_CONFIG.keys(), LEVELS], names=["strategy", "level_c5"]))
    detail["min_sample_ok"] = detail["n"] >= MIN_SAMPLE
    print(detail.round(4))
    detail.to_csv("regime_trend_strength_detail_matrix.csv")

    # ---------------------------------------------------------- Q3: whipsaw cost
    print("\n" + "=" * 70)
    print("Q3. 휩쏘(원시/확정 라벨 불일치일) 진입 트레이드 vs 안정 구간 진입 트레이드")
    whip_summary = tagged.groupby(["strategy", "whipsaw"]).agg(
        n=("r_multiple", "count"), win_rate=("win", "mean"),
        avg_pct_return=("pct_return", "mean"), er=("r_multiple", "mean"),
        avg_holding_days=("holding_days", "mean"),
    )
    print(whip_summary.round(4))
    whip_summary.to_csv("regime_trend_strength_detail_whipsaw.csv")

    print("\n전체 풀링 (전략 무관):")
    pooled = tagged.groupby("whipsaw").agg(
        n=("r_multiple", "count"), win_rate=("win", "mean"),
        avg_pct_return=("pct_return", "mean"), er=("r_multiple", "mean"),
        avg_holding_days=("holding_days", "mean"),
    )
    print(pooled.round(4))
    pooled.to_csv("regime_trend_strength_detail_whipsaw_pooled.csv")


if __name__ == "__main__":
    main()
