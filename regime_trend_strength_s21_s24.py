"""
regime_trend_strength_s21_s24.py — 2026-08-05, 사용자 지시("내 전략들이 강세장과
약세장을 판단하는 기준을 5단계로 구별했으면... 이 4개의 전략이 어떤 시장 판단과
조합되었을 때 최고의 성과인지 알고싶어").

대상 4개 전략(ALPHA_LOG.md §8에서 이미 walk-forward 그리드 백테스트 완료,
`new_strategies_trades.pkl` 재사용 — 새 백테스트 없음): S21 RSI2+200SMA, S22
RSI+ADX+IBS, S23 12-1모멘텀, S24 52주고가근접. §8이 찾은 "최고 E[R] 그리드 설정"
1개씩만 사용(전략당 12그리드 전부가 아니라 대표 1개 — §8 표 그대로):
  S21: stop=10%, RR=1:1   S22: stop=7.5%, RR=1:4
  S23: stop=7.5%, RR=1:4  S24: stop=5%, RR=1:3

`data.classify_regime_trend_strength`(§4-14/§9 — 탐욕/공포 지수와 동일 합성점수,
extreme_bear/bear/neutral/bull/extreme_bull 라벨)로 US500 전체기간을 5단계 라벨링하고,
각 전략 트레이드를 진입일 라벨로 태깅해 4×5 E[R] 매트릭스를 만든다.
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
    ts = dt.classify_regime_trend_strength(idx, universe=universe, confirm_days=5)
    label = ts["trend_label"]
    print("-- 5단계 라벨 분포 --")
    print(label.value_counts(dropna=False))

    print("\nnew_strategies_trades.pkl 로딩 중 (197MB, 시간 걸림)...")
    with open("new_strategies_trades.pkl", "rb") as f:
        by_key = pickle.load(f)

    rows = []
    for strategy, (stop_pct, rr) in BEST_CONFIG.items():
        entry = by_key.get((strategy, stop_pct, rr))
        if entry is None:
            print(f"WARNING: {strategy} stop={stop_pct} rr={rr} 키 없음, 후보키 확인 필요")
            continue
        trades = entry["trades"] if isinstance(entry, dict) else entry
        for t in trades:
            entry_date = pd.Timestamp(t.entry_date)
            if entry_date not in label.index:
                prior = label.index[label.index <= entry_date]
                if len(prior) == 0:
                    continue
                entry_date = prior[-1]
            lvl = label.loc[entry_date]
            if pd.isna(lvl):
                continue
            rows.append({"strategy": strategy, "entry_date": entry_date,
                        "r_multiple": t.r_multiple, "level": lvl})

    tagged = pd.DataFrame(rows)
    tagged.to_csv("regime_trend_strength_s21_s24_tagged.csv", index=False)
    print(f"\n태깅된 트레이드: {len(tagged)}건")

    print("\n-- 전략 x 5단계 E[R] 매트릭스 --")
    matrix_n = tagged.pivot_table(index="strategy", columns="level", values="r_multiple",
                                  aggfunc="count").reindex(columns=LEVELS)
    matrix_er = tagged.pivot_table(index="strategy", columns="level", values="r_multiple",
                                   aggfunc="mean").reindex(columns=LEVELS)
    print("n:\n", matrix_n)
    print("\nE[R]:\n", matrix_er.round(4))
    matrix_n.to_csv("regime_trend_strength_s21_s24_matrix_n.csv")
    matrix_er.to_csv("regime_trend_strength_s21_s24_matrix_er.csv")

    # min-sample-gated best cell
    print("\n-- 최소표본(n>=30) 통과 셀 중 E[R] 상위 --")
    flat = tagged.groupby(["strategy", "level"])["r_multiple"].agg(n="count", er="mean").reset_index()
    flat_ok = flat[flat["n"] >= MIN_SAMPLE].sort_values("er", ascending=False)
    print(flat_ok.to_string(index=False))
    flat.to_csv("regime_trend_strength_s21_s24_flat.csv", index=False)

    print("\n-- 전략별 최고 레벨 (표본 통과만) --")
    for strategy, g in flat_ok.groupby("strategy"):
        best = g.iloc[0]
        print(f"{strategy}: {best['level']} (n={best['n']:.0f}, E[R]={best['er']:.4f})")


if __name__ == "__main__":
    main()
