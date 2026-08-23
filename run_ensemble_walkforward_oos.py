"""
run_ensemble_walkforward_oos.py — 2026-08-09, 사용자 지시 "1. walk_forward
검증해줘 2. 2025,2026을 새로운 시장이라고 생각하고 추가 walk_forward 검증해줘".

`ensemble_backtest_results.pkl`(2026-08-07까지 확장된 canonical 전체기간 백테스트,
build_ensemble_signals.py/run_ensemble_backtest.py 재실행분)의 트레이드를
`walkforward.py`의 폴드 경계(`build_folds`, US 데이터 2007-01~, 첫 OOS 2010-01,
6개월 롤링)로 사후 슬라이스해 IS/OOS 폴드별 생존을 판정한다. 앙상블 신호 자체는
전략별 fitted 파라미터가 없는 규칙 결합(과반수투표/레짐전환 등)이라 폴드마다
재계산할 이유가 없다 — `analyze_new_strategies.py`의 `walkforward_grid_summary`와
동일한 "한 번 계산, 사후 폴드 슬라이스" 패턴(이 프로젝트에 이미 확립된 방법론).

판정 기준은 walkforward.py와 완전히 동일(`_verdict`류: n_trades>=30 & E[R]>0,
MIN_FOLDS_FOR_VERDICT=5, SURVIVAL_FOLD_FRACTION=0.70).

**"2025-2026 새로운 시장" 체크**: 2024-12-31 이후 폴드(2025-2026)는 이 프로젝트의
어떤 튜닝에도 전혀 쓰인 적 없는 완전히 새로운 기간이다 — 그 폴드들만 따로
떼어 개별 생존 여부를 보여준다(전체 폴드 집계와는 별도 체크).

산출물: ensemble_walkforward_oos_detail.csv / _summary.csv / _new_market_2025_2026.csv
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import engine as eng
import walkforward as wf

MIN_TRADES = wf.MIN_TRADES_FOR_TEST  # 30
MIN_FOLDS_FOR_VERDICT = wf.MIN_FOLDS_FOR_VERDICT  # 5
SURVIVAL_FOLD_FRACTION = wf.SURVIVAL_FOLD_FRACTION  # 0.70
NEW_MARKET_START = pd.Timestamp("2025-01-01")


def slice_by_date(trades, start, end):
    return [t for t in trades if start <= t.entry_date <= end]


def summarize(trades):
    n = len(trades)
    if n == 0:
        return {"n_trades": 0, "expectancy_R": np.nan, "win_rate": np.nan}
    r = np.array([t.r_multiple for t in trades if not np.isnan(t.r_multiple)])
    return {"n_trades": n, "expectancy_R": float(r.mean()) if len(r) else np.nan,
            "win_rate": float((r > 0).mean()) if len(r) else np.nan}


def verdict_ok(m):
    return m["n_trades"] >= MIN_TRADES and not np.isnan(m["expectancy_R"]) and m["expectancy_R"] > 0


def main():
    with open("ensemble_backtest_results.pkl", "rb") as f:
        results = pickle.load(f)

    folds = wf.build_folds("2007-01-01", "2010-01-01", end="2026-08-07")
    print(f"{len(folds)}개 롤링폴드: {folds[0]['oos_start'].date()}..{folds[-1]['oos_end'].date()}", flush=True)

    detail_rows = []
    for name, payload in results.items():
        trades = payload["trades"]
        for fi, fold in enumerate(folds):
            is_trades = slice_by_date(trades, fold["is_start"], fold["is_end"])
            oos_trades = slice_by_date(trades, fold["oos_start"], fold["oos_end"])
            m_is, m_oos = summarize(is_trades), summarize(oos_trades)
            detail_rows.append({
                "strategy": name, "fold": fi, "oos_start": fold["oos_start"], "oos_end": fold["oos_end"],
                "IS_n_trades": m_is["n_trades"], "IS_expectancy_R": m_is["expectancy_R"],
                "OOS_n_trades": m_oos["n_trades"], "OOS_expectancy_R": m_oos["expectancy_R"],
                "OOS_win_rate": m_oos["win_rate"],
                "IS_passed": verdict_ok(m_is), "OOS_survived": verdict_ok(m_oos),
                "is_new_market_2025_2026": fold["oos_start"] >= NEW_MARKET_START,
            })

    detail = pd.DataFrame(detail_rows)
    detail.to_csv("ensemble_walkforward_oos_detail.csv", index=False)

    summary_rows = []
    for name, grp in detail.groupby("strategy"):
        is_pass = grp[grp["IS_passed"]]
        n_is_pass = len(is_pass)
        n_survive = int(is_pass["OOS_survived"].sum())
        frac = n_survive / n_is_pass if n_is_pass else np.nan
        fold_bar_met = (n_is_pass >= MIN_FOLDS_FOR_VERDICT and not np.isnan(frac) and frac >= SURVIVAL_FOLD_FRACTION)
        oos_survived = is_pass[is_pass["OOS_survived"]]
        n_oos_trades = int(oos_survived["OOS_n_trades"].sum()) if len(oos_survived) else 0
        if len(oos_survived) and n_oos_trades > 0:
            er = float(np.average(oos_survived["OOS_expectancy_R"], weights=oos_survived["OOS_n_trades"]))
        else:
            er = np.nan
        min_sample_ok = n_oos_trades >= MIN_TRADES
        if not fold_bar_met:
            verdict = "실패"
        elif min_sample_ok:
            verdict = "생존"
        else:
            verdict = "참고용(표본부족)"

        # 2025-2026 새로운 시장 폴드만 별도 체크
        nm = grp[grp["is_new_market_2025_2026"]]
        nm_is_pass = nm[nm["IS_passed"]]
        nm_survived = int(nm_is_pass["OOS_survived"].sum()) if len(nm_is_pass) else 0
        nm_n_folds = len(nm)

        summary_rows.append({
            "strategy": name, "n_folds_total": len(grp), "n_folds_is_passed": n_is_pass,
            "n_folds_oos_survived": n_survive, "survival_fraction": frac,
            "n_oos_trades_pooled": n_oos_trades, "expected_return_R": er,
            "min_sample_ok": min_sample_ok, "final_verdict": verdict,
            "new_market_2025_2026_n_folds": nm_n_folds,
            "new_market_2025_2026_n_is_passed": len(nm_is_pass),
            "new_market_2025_2026_n_survived": nm_survived,
        })

    summary = pd.DataFrame(summary_rows).sort_values("expected_return_R", ascending=False)
    summary.to_csv("ensemble_walkforward_oos_summary.csv", index=False)

    new_market = detail[detail["is_new_market_2025_2026"]]
    new_market.to_csv("ensemble_new_market_2025_2026.csv", index=False)

    print("\n=== 전체 폴드 요약 ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("\n=== 2025-2026 새로운 시장 폴드만 ===", flush=True)
    print(new_market[["strategy", "fold", "oos_start", "oos_end", "OOS_n_trades", "OOS_expectancy_R", "OOS_survived"]].to_string(index=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
