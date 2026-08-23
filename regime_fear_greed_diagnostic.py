"""
regime_fear_greed_diagnostic.py — 2026-08-05, 사용자 지시("강세장 약세장 판단을 탐욕
공포 지수처럼 5단계로 나눠서 실험해줘").

`data.classify_regime_fear_greed`(§4-14)를 US500(2007-2024)에 대해:
  1. 안정성 진단(§4-4/§4-11과 같은 방법론) — confirm_days 0 vs 5.
  2. 알려진 위기/강세 구간에서 score·label이 말이 되는지 육안검증.
  3. survivor_trades.pkl(§4-5/§4-12와 동일 원자료)을 진입일의 5단계 라벨로 태깅해
     "공포 구간에 진입한 트레이드가 탐욕 구간보다 E[R]이 높다"는 고전적 역발상
     가설(buy the fear)을 직접 검정.

새 백테스트 없음 — 기존 캐시 데이터/pickle만 재사용.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import data as dt

pd.set_option("display.width", 160)

MIN_SAMPLE = 30
LEVELS = ["extreme_fear", "fear", "neutral", "greed", "extreme_greed"]


def segment_stats(label: pd.Series) -> dict:
    label = label.dropna()
    change = label.ne(label.shift(1))
    seg_id = change.cumsum()
    lengths = label.groupby(seg_id).size()
    short = lengths <= 7
    return {
        "n_segments": len(lengths),
        "median_days": lengths.median(),
        "pct_segments_le7d": round(100 * short.mean(), 1),
    }


def main():
    idx = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31")
    panel = pd.read_parquet("breadth_universe_close_panel.parquet")
    universe = {sym: panel[[sym]].rename(columns={sym: "close"}).assign(
        open=panel[sym], high=panel[sym], low=panel[sym], volume=1.0).dropna()
        for sym in panel.columns}

    fg0 = dt.classify_regime_fear_greed(idx, universe=universe, confirm_days=0)
    fg5 = dt.classify_regime_fear_greed(idx, universe=universe, confirm_days=5)

    print("-- 안정성 --")
    stab = pd.DataFrame({"c0(즉시반영)": segment_stats(fg0["trend_label"]),
                         "c5(확정방지)": segment_stats(fg5["trend_label"])}).T
    print(stab)
    stab.to_csv("regime_fear_greed_stability_US.csv")

    print("\n-- 라벨 분포 (c5) --")
    print(fg5["trend_label"].value_counts(dropna=False))

    # E[R] by level, using survivor_trades.pkl (§4-5/§4-12 원자료 재사용)
    with open("survivor_trades.pkl", "rb") as f:
        by_strategy = pickle.load(f)

    label = fg5["trend_label"]
    rows = []
    for strategy, trades in by_strategy.items():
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
    tagged.to_csv("regime_fear_greed_tagged_trades_US.csv", index=False)
    print(f"\n태깅된 트레이드: {len(tagged)}건, 전략 {tagged['strategy'].nunique()}개")

    print("\n-- 레벨별 E[R] (전체 전략 풀링) --")
    summary = tagged.groupby("level")["r_multiple"].agg(n="count", er="mean").reindex(LEVELS)
    summary["min_sample_ok"] = summary["n"] >= MIN_SAMPLE
    print(summary)
    summary.to_csv("regime_fear_greed_er_summary_US.csv")

    print("\n-- 극단값만: extreme_fear vs extreme_greed 진입 E[R] --")
    ef = tagged[tagged["level"] == "extreme_fear"]["r_multiple"]
    eg = tagged[tagged["level"] == "extreme_greed"]["r_multiple"]
    print(f"extreme_fear  n={len(ef):5d}  E[R]={ef.mean():.4f}")
    print(f"extreme_greed n={len(eg):5d}  E[R]={eg.mean():.4f}")

    print("\n-- 전략별 extreme_fear vs extreme_greed --")
    per_strat = []
    for strategy, g in tagged.groupby("strategy"):
        ef_g = g[g["level"] == "extreme_fear"]["r_multiple"]
        eg_g = g[g["level"] == "extreme_greed"]["r_multiple"]
        per_strat.append({
            "strategy": strategy,
            "n_extreme_fear": len(ef_g), "er_extreme_fear": round(ef_g.mean(), 4) if len(ef_g) else None,
            "n_extreme_greed": len(eg_g), "er_extreme_greed": round(eg_g.mean(), 4) if len(eg_g) else None,
        })
    per_strat_df = pd.DataFrame(per_strat)
    print(per_strat_df.to_string(index=False))
    per_strat_df.to_csv("regime_fear_greed_per_strategy_US.csv", index=False)


if __name__ == "__main__":
    main()
