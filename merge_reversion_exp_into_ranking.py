"""
merge_reversion_exp_into_ranking.py — 2026-08-13, 사용자 지시 "지금까지 나온것을
바탕으로 순위를 매겨주고 아티팩트 최신화해줘".

s2125_screened_cadence.csv(S21/22/25/26, 40종목 스크리닝 x 3주기)와
s10b17b_screened_cadence.csv(S10b/S17b 맞춤청산)는 지금까지 섹션4("평균회귀
전략 개선 실험")의 독립 비교표로만 존재했고, 섹션1(통합랭킹)/섹션5(원금500만원
추천)의 메인 순위·추천 파이프라인(unified_summary.json/unified_krw5m.json)에는
들어가 있지 않았다 — 즉 이 실험 결과들이 실제로 다른 전략들과 비교해 몇 등인지
알 수 없었다. 각 신규 변형을 별도 전략명(원본과 구분되는 접미사)으로
unified_summary.json/unified_krw5m.json에 추가해 기존 순위·추천 로직에
자연스럽게 편입시킨다.

capacity별(5/15) 최고 점수(CAGR/|MDD|) 주기를 골라 krw5m 행으로 추가하고,
그 중 전체 최고 조합 하나를 summary 행(랭킹표)으로 추가한다.
"""
from __future__ import annotations

import json

import pandas as pd

NEW_NAMES = {
    "S21_rsi2_sma200_connors_exit": "S21_rsi2_sma200_connors_exit_40screen",
    "S22_rsi_adx_ibs": "S22_rsi_adx_ibs_40screen",
    "S25_macd_rsi_sma200": "S25_macd_rsi_sma200_40screen",
    "S26_rsi14_sma200_dip": "S26_rsi14_sma200_dip_40screen",
}
ROTATION_LABEL = {
    "mktcap_desc": "시가총액(큰 종목 방출)", "mktcap_asc": "시가총액(작은 종목 방출)",
    "pnl": "손익비(최악 R배수 방출)", "return": "수익률(최악 %수익률 방출)",
    "time": "시간(최오래보유 방출)", "extreme": "변수의 극단값(진입신호 최약 방출)",
}


def best_per_capacity(df, strategy_col="strategy"):
    """(strategy, capacity)별 최고 점수(cagr/|mdd|) 행 하나씩."""
    df = df.copy()
    df["score"] = df["cagr"] / df["mdd"].abs().clip(lower=0.01)
    idx = df.groupby([strategy_col, "capacity"])["score"].idxmax()
    return df.loc[idx]


def main():
    krw = json.load(open("artifact_build_all/unified_krw5m.json"))
    summ = json.load(open("artifact_build_all/unified_summary.json"))

    new_krw_rows = []
    new_summ_rows = []

    # --- S21/22/25/26, 40종목 스크리닝 ---
    s2125 = pd.read_csv("s2125_screened_cadence.csv")
    best = best_per_capacity(s2125)
    for r in best.itertuples():
        new_name = NEW_NAMES[r.strategy]
        rot_label = ROTATION_LABEL[r.rotation]
        new_krw_rows.append({"strategy": new_name, "market": "US", "capacity": int(r.capacity),
                            "rotation": rot_label, "n_trades": int(r.n_trades),
                            "cagr": float(r.cagr), "mdd": float(r.mdd),
                            "final_capital_usd": None, "n_unaffordable": 0})
    # summary엔 전체 최고 점수 1행만(랭킹표에는 전략당 1행이 자연스러움)
    for orig, new_name in NEW_NAMES.items():
        sub = best[best.strategy == orig]
        top = sub.loc[sub["score"].idxmax()]
        new_summ_rows.append({
            "strategy": new_name, "market": "US", "scope": "활발한 40종목(6개월/월간/주간 3주기 중 최고, point-in-time)",
            "bar": "일봉", "period": "2010-01-01~2026-08-10",
            "expected_return_R": None, "n_trades": int(top.n_trades),
            "verdict": "생존(스크리닝 실험, §53)", "cagr": float(top.cagr),
            "avg_return_pct": None, "mdd": float(top.mdd),
        })

    # --- S10b/S17b, 맞춤청산 ---
    s10b17b = pd.read_csv("s10b17b_screened_cadence.csv")
    best2 = best_per_capacity(s10b17b)
    for r in best2.itertuples():
        rot_label = ROTATION_LABEL[r.rotation]
        new_krw_rows.append({"strategy": r.strategy, "market": "US", "capacity": int(r.capacity),
                            "rotation": rot_label, "n_trades": int(r.n_trades),
                            "cagr": float(r.cagr), "mdd": float(r.mdd),
                            "final_capital_usd": None, "n_unaffordable": 0})
    for name in ["S10b_turtle_soup_custom_exit", "S17b_fibonacci_bounce_custom_exit"]:
        sub = best2[best2.strategy == name]
        top = sub.loc[sub["score"].idxmax()]
        new_summ_rows.append({
            "strategy": name, "market": "US", "scope": "활발한 40종목, 맞춤청산(3주기 중 최고, point-in-time)",
            "bar": "일봉", "period": "2010-01-01~2026-08-10",
            "expected_return_R": None, "n_trades": int(top.n_trades),
            "verdict": "생존(맞춤청산 실험, §53)", "cagr": float(top.cagr),
            "avg_return_pct": None, "mdd": float(top.mdd),
        })

    krw.extend(new_krw_rows)
    summ.extend(new_summ_rows)
    with open("artifact_build_all/unified_krw5m.json", "w") as f:
        json.dump(krw, f)
    with open("artifact_build_all/unified_summary.json", "w") as f:
        json.dump(summ, f)

    print(f"krw5m: +{len(new_krw_rows)}행 (총 {len(krw)})")
    print(f"summary: +{len(new_summ_rows)}행 (총 {len(summ)})")
    for r in new_summ_rows:
        print(f"  {r['strategy']}: CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%}")


if __name__ == "__main__":
    main()
