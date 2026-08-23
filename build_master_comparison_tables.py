"""
build_master_comparison_tables.py — 2026-08-13, 사용자 지시 "지금까지 실험한
백테스트 전략 모든 것을 통합한 전략 비교표를 만들어달라... tqqq,qld 등 적립식
투자는 제외... 보유 종목 제한을 넣은 것과 안 넣은것을 따로... 같은 전략안에
보유 종목 개수가 다른 것들을 같은 행에".

두 개의 통합 비교표를 만든다:
  1. 보유종목 제한 없음(자연실행, engine.backtest_portfolio 그대로) —
     unified_summary.json 기준, LETF/DCA(NAV 시뮬레이션) 제외, 그리고 원래
     capacity-제한 결과인데 랭킹표 편입을 위해 summary에 끼워넣었던 §54 신규
     실험 행(스크리닝/맞춤청산 실험)도 제외(그건 2번 표에만 있어야 정확함).
  2. 보유종목 수 제한(capacity 5/10/15 강제) — unified_krw5m.json 기준, 전략당
     1행으로 합치되 capacity 5/10/15 각각의 최고점수(CAGR/|MDD|) 조합을
     cap5_cagr/cap5_mdd, cap10_cagr/cap10_mdd, cap15_cagr/cap15_mdd 컬럼으로
     나란히 배치(없는 capacity는 null).

산출물: artifact_build_all/master_unconstrained.json, artifact_build_all/master_capacity.json
"""
from __future__ import annotations

import json

import pandas as pd

EXCLUDE_VERDICTS_UNCONSTRAINED = {
    "해당없음(NAV 시뮬레이션)",
    "생존(스크리닝 실험, §53)",
    "생존(맞춤청산 실험, §53)",
    "생존(스크리닝 실험, §58)",
    "생존(스크리닝 재랭킹 실험, §64후속)",
}


def is_screened40(scope) -> bool:
    """사용자 지시 "상위 종목 40개 스크리닝을 활용한 전략을 구분할 수 있게
    해줘" — scope 문자열로 판별(surge screen top40/25, 또는 §53 신규 실험의
    "활발한 40종목..." 문구). S21/22/25/26 원본(S&P500 전체)·ENSEMBLE·펀더멘털·
    LETF/DCA는 전부 False."""
    if not scope:
        return False
    return ("surge screen" in scope) or ("40종목" in scope)


def main():
    summ = pd.DataFrame(json.load(open("artifact_build_all/unified_summary.json")))
    krw = pd.DataFrame(json.load(open("artifact_build_all/unified_krw5m.json")))

    # --- 1) 보유종목 제한 없음 ---
    # 주의: pandas/numpy NaN을 그대로 json.dump하면 파이썬은 허용하지만(비표준
    # 확장) JS의 JSON.parse는 리터럴 NaN을 거부해 파싱이 그 자리에서 죽는다 —
    # 그러면 이 파일 하나 때문에 같은 <script> 안의 그 이후 모든 초기화 함수가
    # 통째로 실행 안 돼(테이블/그래프가 전부 사라진 것처럼 보이는 버그, 사용자
    # 지적으로 발견) NaN -> None(=JSON null)으로 명시 변환 필수.
    unconstrained = summ[~summ["verdict"].isin(EXCLUDE_VERDICTS_UNCONSTRAINED)].copy()
    unconstrained = unconstrained.sort_values("cagr", ascending=False, na_position="last")
    unconstrained["screened40"] = unconstrained["scope"].apply(is_screened40)
    unconstrained = unconstrained.astype(object).where(pd.notna(unconstrained), None)
    rows1 = unconstrained[["strategy", "market", "scope", "verdict", "cagr", "mdd",
                           "expected_return_R", "n_trades", "screened40"]].to_dict("records")

    # --- 2) 보유종목 수 제한(capacity 강제), 전략당 1행으로 wide 병합 ---
    krw = krw.copy()
    krw["score"] = krw["cagr"] / krw["mdd"].abs().clip(lower=0.01)
    vmap = {(r.strategy, r.market): r.verdict for r in summ.itertuples()}
    scope_map = {(r.strategy, r.market): r.scope for r in summ.itertuples()}

    wide_rows = []
    for (strategy, market), g in krw.groupby(["strategy", "market"]):
        scope = scope_map.get((strategy, market))
        row = {"strategy": strategy, "market": market, "verdict": vmap.get((strategy, market)),
              "screened40": is_screened40(scope)}
        for cap in [5, 10, 15]:
            sub = g[g["capacity"] == cap]
            if sub.empty:
                row[f"cap{cap}_cagr"] = None
                row[f"cap{cap}_mdd"] = None
                row[f"cap{cap}_rotation"] = None
                continue
            best = sub.loc[sub["score"].idxmax()]
            row[f"cap{cap}_cagr"] = float(best["cagr"])
            row[f"cap{cap}_mdd"] = float(best["mdd"])
            row[f"cap{cap}_rotation"] = best["rotation"]
        # 정렬용: 있는 capacity 중 최고 점수
        row["best_score"] = float(g["score"].max())
        wide_rows.append(row)

    wide_rows.sort(key=lambda r: r["best_score"], reverse=True)

    # allow_nan=False: NaN/Infinity가 하나라도 남아있으면 여기서 바로 에러로
    # 잡는다 — JS의 JSON.parse는 그런 리터럴을 거부해서 그대로 내보내면 이
    # 파일 파싱이 실패하고, 같은 <script> 블록 안의 그 이후 모든 초기화가
    # 연쇄로 죽어 페이지의 다른 표/그래프까지 전부 사라져 보이는 버그가 된다.
    with open("artifact_build_all/master_unconstrained.json", "w") as f:
        json.dump(rows1, f, ensure_ascii=False, allow_nan=False)
    with open("artifact_build_all/master_capacity.json", "w") as f:
        json.dump(wide_rows, f, ensure_ascii=False, allow_nan=False)

    print(f"보유종목 제한 없음: {len(rows1)}행 -> master_unconstrained.json")
    print(f"보유종목 수 제한(전략당 1행): {len(wide_rows)}행 -> master_capacity.json")


if __name__ == "__main__":
    main()
