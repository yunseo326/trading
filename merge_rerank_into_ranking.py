"""
merge_rerank_into_ranking.py — 2026-08-14, 사용자 지시 "재랭킹 방식으로도
비교해줘"(§64 후속). merge_priority3_into_ranking.py(§64)와 동일 패턴 —
rerank_screened_cadence.csv에서 capacity(5/15)별 최고 점수 주기를 골라
"_40screen_rerank" 접미사로 unified_summary.json/unified_krw5m.json에 추가
(post-filter 버전 "_40screen"과 재랭킹 버전을 나란히 비교 가능하게 병행 저장).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROTATION_LABEL = {
    "mktcap_desc": "시가총액(큰 종목 방출)", "mktcap_asc": "시가총액(작은 종목 방출)",
    "pnl": "손익비(최악 R배수 방출)", "return": "수익률(최악 %수익률 방출)",
    "time": "시간(최오래보유 방출)", "extreme": "변수의 극단값(진입신호 최약 방출)",
}

NEW_NAMES = {
    "S23": "S23_momentum_12_1_40screen_rerank",
    "VALUE_MOMENTUM": "VALUE_MOMENTUM_40screen_rerank",
    "PBR_FSCORE": "PBR_FSCORE_40screen_rerank",
    "PBR_FSCORE_VALUE_MOMENTUM": "PBR_FSCORE_VALUE_MOMENTUM_40screen_rerank",
}


def best_per_capacity(df, strategy_col="strategy"):
    df = df.copy()
    df["score"] = df["cagr"] / df["mdd"].abs().clip(lower=0.01)
    idx = df.groupby([strategy_col, "capacity"])["score"].idxmax()
    return df.loc[idx]


def main():
    krw = json.load(open("artifact_build_all/unified_krw5m.json"))
    summ = json.load(open("artifact_build_all/unified_summary.json"))

    df = pd.read_csv("rerank_screened_cadence.csv")
    best = best_per_capacity(df)

    new_krw_rows, new_summ_rows = [], []
    for orig, new_name in NEW_NAMES.items():
        sub = best[best.strategy == orig]
        if sub.empty:
            continue
        for r in sub.itertuples():
            rot_label = ROTATION_LABEL.get(r.rotation, r.rotation)
            new_krw_rows.append({"strategy": new_name, "market": "US", "capacity": int(r.capacity),
                                "rotation": rot_label, "n_trades": int(r.n_trades),
                                "cagr": float(r.cagr), "mdd": float(r.mdd),
                                "final_capital_usd": None, "n_unaffordable": 0})
        top = sub.loc[sub["score"].idxmax()]
        new_summ_rows.append({
            "strategy": new_name, "market": "US",
            "scope": "활발한 40종목 재랭킹(스크리닝 풀 안에서 top/bottom_pct 재계산, 3주기 중 최고)",
            "bar": "일봉", "period": "2010-01-01~2026-08-10",
            "expected_return_R": None, "n_trades": int(top.n_trades),
            "verdict": "생존(스크리닝 재랭킹 실험, §64후속)", "cagr": float(top.cagr),
            "avg_return_pct": None, "mdd": float(top.mdd),
        })

    krw.extend(new_krw_rows)
    summ.extend(new_summ_rows)
    with open("artifact_build_all/unified_krw5m.json", "w") as f:
        json.dump(krw, f, ensure_ascii=False, allow_nan=False)
    with open("artifact_build_all/unified_summary.json", "w") as f:
        json.dump(summ, f, ensure_ascii=False, allow_nan=False)

    print(f"krw5m: +{len(new_krw_rows)}행 (총 {len(krw)})")
    print(f"summary: +{len(new_summ_rows)}행 (총 {len(summ)})")

    # --- post-filter(§64) vs 재랭킹 비교표 출력 ---
    postfilter_map = {"S23": "S23_momentum_12_1_40screen", "VALUE_MOMENTUM": "VALUE_MOMENTUM_40screen",
                      "PBR_FSCORE": "PBR_FSCORE_40screen",
                      "PBR_FSCORE_VALUE_MOMENTUM": "PBR_FSCORE_VALUE_MOMENTUM_40screen"}
    krw_by_key = {(r["strategy"], r["capacity"]): r for r in krw}
    print("\n=== post-filter(§64) vs 재랭킹 비교 ===")
    for orig, pf_name in postfilter_map.items():
        rerank_name = NEW_NAMES[orig]
        for cap in [5, 15]:
            pf = krw_by_key.get((pf_name, cap))
            rr = krw_by_key.get((rerank_name, cap))
            if pf and rr:
                print(f"{orig} cap{cap}: post-filter CAGR={pf['cagr']:+.2%}/MDD={pf['mdd']:.1%} | "
                     f"재랭킹 CAGR={rr['cagr']:+.2%}/MDD={rr['mdd']:.1%}")


if __name__ == "__main__":
    main()
