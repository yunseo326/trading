"""
run_priority1_walkforward.py — 2026-08-13, §58 갭 해소 계획 우선순위1(17:00
예약 실행). verdict="생존"(수식어 없음, 정식 walk-forward 미실시)인 전략들을
walkforward.py와 동일한 기준(build_folds, MIN_TRADES_FOR_TEST=30,
MIN_FOLDS_FOR_VERDICT=5, SURVIVAL_FOLD_FRACTION=0.70)으로 재검증한다.

이미 계산된 trade-level pkl에서 CANONICAL(0.075, 2.0) config 트레이드를
읽어 폴드별로 슬라이스만 한다 — 재백테스트 없음(폴드마다 재스크리닝하는
원본 walkforward.run_rolling_walkforward()와 다르게, 이미 고정된 전체기간
유니버스로 계산된 트레이드를 그대로 씀 — 사용자 지시 "새로 백테스트할 필요
없음"에 따른 단순화, 이 사실을 QUESTIONS.md에 기록).

MOMENTUM_* 4개는 momentum_breakout_results.pkl에 이미 wf_summary(정식
walk-forward, 원본 run_rolling_walkforward류 방식으로 폴드별 재스크리닝까지
포함해 과거에 계산됨)가 있어 재계산 없이 그대로 동기화한다.

산출물: priority1_walkforward_summary.csv, unified_summary.json의 verdict
필드 갱신(원본 값은 별도 백업 없이 덮어씀 — verdict만 갱신, cagr/mdd/n_trades
등 다른 필드는 그대로 유지).
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import walkforward as wf

MIN_TRADES_FOR_TEST = wf.MIN_TRADES_FOR_TEST
MIN_FOLDS_FOR_VERDICT = wf.MIN_FOLDS_FOR_VERDICT
SURVIVAL_FOLD_FRACTION = wf.SURVIVAL_FOLD_FRACTION

TARGETS = {
    "QUALITY": ("fundamentals_trades.pkl", ("QUALITY", 0.075, 2.0)),
    "VALUE_MOMENTUM": ("fundamentals_trades.pkl", ("VALUE_MOMENTUM", 0.075, 2.0)),
    "PBR_FSCORE": ("fundamentals_trades.pkl", ("PBR_FSCORE", 0.075, 2.0)),
    "PBR_FSCORE_VALUE_MOMENTUM": ("fundamentals_trades.pkl", ("PBR_FSCORE_VALUE_MOMENTUM", 0.075, 2.0)),
    "INSIDER_CLUSTER": ("insider_cluster_trades.pkl", ("INSIDER_CLUSTER", 0.075, 2.0)),
    "SHORT_SQUEEZE": ("short_interest_trades.pkl", ("SHORT_SQUEEZE", 0.075, 2.0)),
    "S21": ("new_strategies_trades.pkl", ("S21", 0.075, 2.0)),
    "S22": ("new_strategies_trades.pkl", ("S22", 0.075, 2.0)),
    "S23": ("new_strategies_trades.pkl", ("S23", 0.075, 2.0)),
    "S24": ("new_strategies_trades.pkl", ("S24", 0.075, 2.0)),
    "S25": ("s25_s26_trades.pkl", ("S25", 0.075, 2.0)),
    "S26": ("s25_s26_trades.pkl", ("S26", 0.075, 2.0)),
}

MOMENTUM_KEYS = {
    "MOMENTUM_trend_template": ("stage1", "trend_template"),
    "MOMENTUM_cup_handle": ("stage1", "cup_handle"),
    "MOMENTUM_vcp_surge": ("stage1", "vcp_surge"),
    "MOMENTUM_vcp_buildup": ("stage1", "vcp_buildup"),
}

FOLD_CFG = wf.FOLD_CONFIG["US"]


def verdict_for_strategy(trades: list) -> dict:
    folds = wf.build_folds(FOLD_CFG["data_start"], FOLD_CFG["first_oos_start"])
    fold_rows = []
    for fi, fold in enumerate(folds):
        is_trades = [t for t in trades if fold["is_start"] <= t.entry_date <= fold["is_end"]]
        oos_trades = [t for t in trades if fold["oos_start"] <= t.entry_date <= fold["oos_end"]]
        is_n, is_er = len(is_trades), (np.mean([t.r_multiple for t in is_trades]) if is_trades else np.nan)
        oos_n, oos_er = len(oos_trades), (np.mean([t.r_multiple for t in oos_trades]) if oos_trades else np.nan)
        is_passed = is_n >= MIN_TRADES_FOR_TEST and is_er > 0
        oos_survived = oos_n >= MIN_TRADES_FOR_TEST and oos_er > 0
        fold_rows.append({"fold": fi, "IS_n": is_n, "IS_er": is_er, "IS_passed": is_passed,
                          "OOS_n": oos_n, "OOS_er": oos_er, "OOS_survived": oos_survived})

    detail = pd.DataFrame(fold_rows)
    is_pass = detail[detail["IS_passed"]]
    n_is_pass = len(is_pass)
    n_survive = int(is_pass["OOS_survived"].sum())
    frac = n_survive / n_is_pass if n_is_pass else np.nan
    fold_bar_met = (n_is_pass >= MIN_FOLDS_FOR_VERDICT and not np.isnan(frac) and frac >= SURVIVAL_FOLD_FRACTION)

    oos_survived_rows = is_pass[is_pass["OOS_survived"]]
    n_oos_trades = int(oos_survived_rows["OOS_n"].sum()) if len(oos_survived_rows) else 0
    expected_return_R = (float(np.average(oos_survived_rows["OOS_er"], weights=oos_survived_rows["OOS_n"]))
                         if len(oos_survived_rows) and n_oos_trades > 0 else np.nan)
    min_sample_ok = n_oos_trades >= MIN_TRADES_FOR_TEST

    if not fold_bar_met:
        verdict = "실패(walk-forward 재검증됨)"
    elif min_sample_ok:
        verdict = "생존(walk-forward 재검증됨)"
    else:
        verdict = "참고용(표본부족, walk-forward)"

    return {
        "n_folds_total": len(detail), "n_folds_is_passed": n_is_pass,
        "n_folds_oos_survived": n_survive, "survival_fraction": frac,
        "n_oos_trades_pooled": n_oos_trades, "expected_return_R": expected_return_R,
        "min_sample_ok": min_sample_ok, "verdict": verdict,
    }


def main():
    rows = []

    for name, (pkl_file, key) in TARGETS.items():
        with open(pkl_file, "rb") as f:
            d = pickle.load(f)
        trades = d[key]["trades"]
        r = verdict_for_strategy(trades)
        r["strategy"] = name
        rows.append(r)
        frac_str = f"{r['survival_fraction']:.1%}" if not np.isnan(r['survival_fraction']) else "n/a"
        print(f"{name}: {r['verdict']} (IS통과폴드={r['n_folds_is_passed']}, "
             f"OOS생존={r['n_folds_oos_survived']}, 생존율={frac_str}, "
             f"pooled_oos={r['n_oos_trades_pooled']})", flush=True)

    with open("momentum_breakout_results.pkl", "rb") as f:
        mom = pickle.load(f)
    for name, key in MOMENTUM_KEYS.items():
        wfs = mom[key]["wf_summary"]
        verdict_map = {"생존": "생존(walk-forward 기검증)", "참고용(표본부족)": "참고용(표본부족, walk-forward)",
                      "실패": "실패(walk-forward 재검증됨)"}
        rows.append({
            "strategy": name, "n_folds_total": wfs["n_folds"], "n_folds_is_passed": wfs["n_eligible_folds"],
            "n_folds_oos_survived": wfs["n_survived_folds"], "survival_fraction": wfs["survival_fraction"],
            "n_oos_trades_pooled": wfs["pooled_oos_trades"], "expected_return_R": wfs["oos_expectancy_R"],
            "min_sample_ok": wfs["pooled_oos_trades"] >= MIN_TRADES_FOR_TEST,
            "verdict": verdict_map.get(wfs["verdict"], wfs["verdict"]),
        })
        print(f"{name}: {verdict_map.get(wfs['verdict'], wfs['verdict'])} (기존 계산된 wf_summary 동기화, "
             f"생존율 {wfs['survival_fraction']:.1%}, pooled_oos={wfs['pooled_oos_trades']})", flush=True)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv("priority1_walkforward_summary.csv", index=False)

    summ = json.load(open("artifact_build_all/unified_summary.json"))
    vmap = {r["strategy"]: r["verdict"] for r in rows}
    n_updated = 0
    for row in summ:
        if row["strategy"] in vmap:
            row["verdict"] = vmap[row["strategy"]]
            n_updated += 1
    with open("artifact_build_all/unified_summary.json", "w") as f:
        json.dump(summ, f, ensure_ascii=False, allow_nan=False)
    print(f"\nunified_summary.json verdict {n_updated}행 갱신", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
