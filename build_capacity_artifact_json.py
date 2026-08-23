"""
build_capacity_artifact_json.py — 2026-08-08. analyze_capacity_grid.py의 CSV
산출물(120행: 4전략x3용량x5교체기준x2사이징모드)을 아티팩트용 JSON 2종으로
내보낸다 — durable(job tmp 아님), cron_stage2_rerun_downstream.sh가 호출.

1. capacity_grid_summary.json — 120행 그리드 원자료(전략 탭 필터용).
2. capacity_journal_best.json — 전략별 "최우량 조합"(120행 전체 중 CAGR 최고,
   사이징모드 무관) 실제 매매일지.
3. sizing_mode_comparison.json — 종목가격(정수주식 vs 소수주식) 반영 여부가 결과에
   미치는 영향을 직접 비교(전략x용량, 두 사이징모드 CAGR 나란히) — 2026-08-08
   사용자 질문("종목이 많으면 수익이 느는 게 종목가격 때문일 수도")에 대한 실증답.
"""
from __future__ import annotations

import json

import pandas as pd

summary = pd.read_csv("new_strategies_capacity_grid_summary.csv")
best_idx = summary.groupby("strategy")["cagr"].idxmax()
best = summary.loc[best_idx].copy()

rot_key_map = {"시가총액(큰 종목 방출)": "mktcap", "손익비(최악 R배수 방출)": "pnl",
              "수익률(최악 %수익률 방출)": "return", "시간(최오래보유 방출)": "time",
              "변수의 극단값(진입신호 최약 방출)": "extreme"}
sizing_key_map = {"이상적 소수주식(기존)": "fractional", "실제 정수주식(종목가격 반영)": "whole_share"}
best["rot_key"] = best["rotation"].map(rot_key_map)
best["sizing_key"] = best["sizing_mode"].map(sizing_key_map)

trades = pd.read_csv("new_strategies_capacity_grid_trades.csv")
trades["entry_date"] = pd.to_datetime(trades["entry_date"])
trades["exit_date"] = pd.to_datetime(trades["exit_date"])

journal = {}
for _, row in best.iterrows():
    sub = trades[(trades["strategy"] == row["strategy"]) & (trades["capacity"] == row["capacity"]) &
                (trades["rotation"] == row["rot_key"]) & (trades["sizing_mode"] == row["sizing_key"])]
    sub = sub.sort_values("entry_date")
    recs = []
    for _, r in sub.iterrows():
        recs.append([str(r["entry_date"].date()), str(r["exit_date"].date()), r["symbol"],
                    round(float(r["pnl"]), 2), round(float(r["pnl_pct"]), 5),
                    r["exit_reason"], round(float(r["capital_after"]), 2)])
    journal[row["strategy"]] = recs

with open("artifact_build/capacity_journal_best.json", "w", encoding="utf-8") as f:
    json.dump({
        "columns": ["entry_date", "exit_date", "symbol", "pnl", "pnl_pct", "exit_reason", "capital_after"],
        "best_config": {row["strategy"]: {"capacity": int(row["capacity"]), "rotation": row["rotation"],
                                          "sizing_mode": row["sizing_mode"],
                                          "cagr": float(row["cagr"]), "mdd": float(row["mdd"])}
                        for _, row in best.iterrows()},
        "journal": journal,
    }, f, ensure_ascii=False)

summary_rows = json.loads(summary.to_json(orient="records"))
with open("artifact_build/capacity_grid_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary_rows, f, ensure_ascii=False)

sizing_cmp = (summary.groupby(["strategy", "capacity", "sizing_mode"])
             .agg(cagr=("cagr", "mean"), n_unaffordable=("n_unaffordable", "sum"))
             .reset_index())
sizing_cmp_rows = json.loads(sizing_cmp.to_json(orient="records"))
with open("artifact_build/sizing_mode_comparison.json", "w", encoding="utf-8") as f:
    json.dump(sizing_cmp_rows, f, ensure_ascii=False)

print(f"저장: capacity_journal_best.json({sum(len(v) for v in journal.values())}건), "
     f"capacity_grid_summary.json({len(summary_rows)}행), "
     f"sizing_mode_comparison.json({len(sizing_cmp_rows)}행)")
for _, row in best.iterrows():
    print(f"  {row['strategy']}: capacity={row['capacity']}, {row['rotation']}, "
         f"{row['sizing_mode']}, CAGR={row['cagr']:+.2%}")
