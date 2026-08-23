"""
build_unified_artifact_data.py — 2026-08-09, Phase D 데이터 레이어. 통합 아티팩트
(master_strategy_list를 흡수하는 새 아티팩트, QUESTIONS.md AskUserQuestion 응답
"새 아티팩트로 통합")가 소비할 JSON 3종을 만든다. HTML/JS 조립(Phase D1-D2 나머지)
전에 데이터부터 durable하게 굳혀두는 것 — S21-S24 때 확립한 패턴(build_report_data.py
등)과 동일 원칙.

산출물(artifact_build_all/):
  - unified_summary.json: all_strategies_summary.csv 그대로(랭킹 테이블 소스)
  - unified_capacity_grid.json: S21-S24 구 그리드 + 신규 배치 그리드 병합($100k 스케일)
  - unified_krw5m.json: S21-S24 구 KRW5M 그리드 + 신규 배치 KRW5M 그리드 병합
"""
from __future__ import annotations

import json

import pandas as pd

OUT_DIR = "artifact_build_all"


def df_to_json(df: pd.DataFrame) -> str:
    return df.where(pd.notna(df), None).to_json(orient="records")


# --------------------------------------------------------------------------- #
# 1) 통합 랭킹 소스
# --------------------------------------------------------------------------- #
summary = pd.read_csv("all_strategies_summary.csv")
with open(f"{OUT_DIR}/unified_summary.json", "w") as f:
    f.write(df_to_json(summary))
print(f"unified_summary.json: {len(summary)}행")

# --------------------------------------------------------------------------- #
# 2) capacity grid 병합 ($100k 스케일)
# --------------------------------------------------------------------------- #
old_cap = pd.read_csv("new_strategies_capacity_grid_summary.csv")
old_cap.insert(1, "market", "US")  # S21-S24는 전부 US
new_cap = pd.read_csv("new_batches_capacity_grid_summary.csv")
cap_all = pd.concat([old_cap, new_cap], ignore_index=True)
with open(f"{OUT_DIR}/unified_capacity_grid.json", "w") as f:
    f.write(df_to_json(cap_all))
print(f"unified_capacity_grid.json: {len(cap_all)}행 (구 {len(old_cap)} + 신규 {len(new_cap)})")

# --------------------------------------------------------------------------- #
# 3) 원금 500만원(KRW5M) 그리드 병합
# --------------------------------------------------------------------------- #
old_krw = pd.read_csv("krw5m_principal_grid.csv")
old_krw.insert(1, "market", "US")
new_krw = pd.read_csv("new_batches_krw5m_grid.csv")
fund_krw = pd.read_csv("krw5m_fundamentals_grid.csv")
krw_all = pd.concat([old_krw, new_krw, fund_krw], ignore_index=True)
with open(f"{OUT_DIR}/unified_krw5m.json", "w") as f:
    f.write(df_to_json(krw_all))
print(f"unified_krw5m.json: {len(krw_all)}행 (구 {len(old_krw)} + 신규배치 {len(new_krw)} + 펀더멘털 {len(fund_krw)})")

print("\n=== 통합 랭킹 미리보기 (CAGR 상위 15, LETF/DCA 제외) ===")
r = summary[~summary["verdict"].str.contains("해당없음", na=False)].dropna(subset=["cagr"])
r = r.sort_values("cagr", ascending=False).head(15)
pd.set_option("display.width", 160)
print(r[["strategy", "market", "verdict", "cagr", "mdd", "expected_return_R", "n_trades"]].to_string(index=False))
