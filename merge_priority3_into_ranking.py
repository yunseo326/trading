"""
merge_priority3_into_ranking.py — 2026-08-13, §58 우선순위3(20:00 예약).
merge_reversion_exp_into_ranking.py(§54)와 동일 패턴 — insider_short/s2324/
momentum/fundamentals_screened_cadence.csv 각각에서 capacity(5/15)별 최고
점수(CAGR/|MDD|) 주기를 골라 원본과 구분되는 "_40screen" 접미사 전략명으로
unified_summary.json/unified_krw5m.json에 추가한다(원본 행은 그대로 유지,
대체 아님).

scope 문자열에 "40종목"을 포함시켜 build_master_comparison_tables.py의
is_screened40()이 자동으로 잡게 하고, verdict는 "생존(스크리닝 실험, §58)"로
표시해 §53(verdict "...§53")과 구분한다(EXCLUDE_VERDICTS_UNCONSTRAINED에도
이 문자열을 추가해야 함 — build_master_comparison_tables.py 갱신 필요).

이 스크립트는 지금까지 완료된 CSV만 반영하고, 아직 없는 CSV는 건너뛴다
(부분 완료 상태에서도 재실행 가능 — §58 우선순위3이 밤새 여러 배치로 나뉘어
끝날 예정이라 매번 전체를 다시 돌 필요 없이 그때까지 나온 결과만 반영).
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

# (csv파일, {원본전략명: 새전략명})
BATCHES = [
    ("insider_short_screened_cadence.csv", {
        "INSIDER_CLUSTER": "INSIDER_CLUSTER_40screen",
        "SHORT_SQUEEZE": "SHORT_SQUEEZE_40screen",
    }),
    ("s2324_screened_cadence.csv", {
        "S23": "S23_momentum_12_1_40screen",
        "S24": "S24_week52_high_40screen",
    }),
    ("momentum_screened_cadence.csv", {
        "MOMENTUM_trend_template": "MOMENTUM_trend_template_40screen",
        "MOMENTUM_cup_handle": "MOMENTUM_cup_handle_40screen",
        "MOMENTUM_vcp_surge": "MOMENTUM_vcp_surge_40screen",
        "MOMENTUM_vcp_buildup": "MOMENTUM_vcp_buildup_40screen",
    }),
    ("fundamentals_screened_cadence.csv", {
        "QUALITY": "QUALITY_40screen",
        "PBR_FSCORE": "PBR_FSCORE_40screen",
        "VALUE_MOMENTUM": "VALUE_MOMENTUM_40screen",
        "PBR_FSCORE_VALUE_MOMENTUM": "PBR_FSCORE_VALUE_MOMENTUM_40screen",
    }),
]


def best_per_capacity(df, strategy_col="strategy"):
    df = df.copy()
    df["score"] = df["cagr"] / df["mdd"].abs().clip(lower=0.01)
    idx = df.groupby([strategy_col, "capacity"])["score"].idxmax()
    return df.loc[idx]


def main():
    krw = json.load(open("artifact_build_all/unified_krw5m.json"))
    summ = json.load(open("artifact_build_all/unified_summary.json"))
    existing_krw_keys = {(r["strategy"], r["capacity"]) for r in krw}
    existing_summ_names = {r["strategy"] for r in summ}

    new_krw_rows, new_summ_rows = [], []

    for csv_file, names_map in BATCHES:
        if not Path(csv_file).exists():
            print(f"{csv_file}: 아직 없음, 스킵", flush=True)
            continue
        df = pd.read_csv(csv_file)
        best = best_per_capacity(df)
        for orig, new_name in names_map.items():
            sub = best[best.strategy == orig]
            if sub.empty:
                print(f"{orig}: {csv_file}에 결과 없음, 스킵", flush=True)
                continue
            for r in sub.itertuples():
                key = (new_name, int(r.capacity))
                if key in existing_krw_keys:
                    continue
                rot_label = ROTATION_LABEL.get(r.rotation, r.rotation)
                new_krw_rows.append({"strategy": new_name, "market": "US", "capacity": int(r.capacity),
                                    "rotation": rot_label, "n_trades": int(r.n_trades),
                                    "cagr": float(r.cagr), "mdd": float(r.mdd),
                                    "final_capital_usd": None, "n_unaffordable": 0})
                existing_krw_keys.add(key)
            if new_name in existing_summ_names:
                continue
            top = sub.loc[sub["score"].idxmax()]
            new_summ_rows.append({
                "strategy": new_name, "market": "US",
                "scope": "활발한 40종목(6개월/월간/주간 3주기 중 최고, point-in-time)",
                "bar": "일봉", "period": "2010-01-01~2026-08-10",
                "expected_return_R": None, "n_trades": int(top.n_trades),
                "verdict": "생존(스크리닝 실험, §58)", "cagr": float(top.cagr),
                "avg_return_pct": None, "mdd": float(top.mdd),
            })
            existing_summ_names.add(new_name)

    krw.extend(new_krw_rows)
    summ.extend(new_summ_rows)
    with open("artifact_build_all/unified_krw5m.json", "w") as f:
        json.dump(krw, f, ensure_ascii=False, allow_nan=False)
    with open("artifact_build_all/unified_summary.json", "w") as f:
        json.dump(summ, f, ensure_ascii=False, allow_nan=False)

    print(f"\nkrw5m: +{len(new_krw_rows)}행 (총 {len(krw)})")
    print(f"summary: +{len(new_summ_rows)}행 (총 {len(summ)})")
    for r in new_summ_rows:
        print(f"  {r['strategy']}: CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%}")


if __name__ == "__main__":
    main()
