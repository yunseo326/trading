"""
build_report_data.py — 2026-08-08. S21-S24 아티팩트(bb89832a)가 쓰는
`report_data.json`(grid/yearly/extra/regime_agg/tercile/day_selection)을 저장소의
CSV 산출물만으로 처음부터 재구성한다 — 세션별 job 임시디렉터리에 의존하지 않는
내구성 있는 빌더(engine.py 수정 후 예약된 전량 재실행 파이프라인이 이 스크립트를
호출한다, cron_stage2_rerun_downstream.sh 참고).

구조 검증: regime_agg(strategy x regime in {all,bull,sideways})의 재구성치가
기존 아티팩트 JSON과 부동소수점까지 완전히 일치함을 2026-08-08에 직접 대조 확인.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd


def build_regime_agg(yearly: pd.DataFrame) -> list[dict]:
    rows = []
    for strat in sorted(yearly["strategy"].unique()):
        all_sub = yearly[(yearly.strategy == strat) & (yearly.regime == "all")]
        n = int(all_sub.n_trades.sum())
        rows.append({
            "strategy": strat, "regime": "all", "n_trades": n,
            "win_rate": float(np.average(all_sub.win_rate, weights=all_sub.n_trades)),
            "avg_return_pct": float(np.average(all_sub.avg_return_pct, weights=all_sub.n_trades)),
            "expectancy_R": float(np.average(all_sub.expectancy_R, weights=all_sub.n_trades)),
        })
        for regime in ["bull", "sideways"]:
            sub = yearly[(yearly.strategy == strat) & (yearly.regime == regime) & (yearly.n_trades > 0)]
            if sub.empty:
                continue
            rows.append({
                "strategy": strat, "regime": regime, "n_trades": int(sub.n_trades.sum()),
                "win_rate": float(np.average(sub.win_rate, weights=sub.n_trades)),
                "avg_return_pct": float(np.average(sub.avg_return_pct, weights=sub.n_trades)),
                "expectancy_R": float(np.average(sub.expectancy_R, weights=sub.n_trades)),
            })
    return rows


def main():
    grid = pd.read_csv("new_strategies_walkforward_grid.csv")
    yearly = pd.read_csv("new_strategies_yearly_regime.csv")
    extra = pd.read_csv("new_strategies_extra_comparison.csv")
    # 2026-08-08 확인: report_template.html의 buildYearlyChart()는
    # `DATA.yearly.filter(r=>r.strategy===code)`만 하고 regime으로 거르지 않는다
    # (year당 막대 1개를 기대) — 그래서 내보내는 "yearly"는 반드시 regime='all'
    # 행만이어야 한다(연도x레짐 전체 조합을 다 넣으면 차트가 깨짐, 라이브 아티팩트도
    # 원래 이렇게 되어 있었음을 직접 대조 확인). 연도x레짐 세부는 regime_agg가
    # 별도로(전체기간 풀링) 담당.
    yearly_all_only = yearly[yearly["regime"] == "all"].copy()
    tercile = pd.read_csv("new_strategies_market_cap_tercile.csv").drop(columns=["n_symbols_in_bucket"])
    tercile_dv = pd.read_csv("new_strategies_dollar_vol_tercile.csv")
    day_selection = pd.read_csv("new_strategies_day_selection_market_cap.csv")
    regime_agg = build_regime_agg(yearly)

    data = {
        "grid": json.loads(grid.to_json(orient="records")),
        "yearly": json.loads(yearly_all_only.to_json(orient="records")),
        "extra": json.loads(extra.to_json(orient="records")),
        "regime_agg": regime_agg,
        "tercile": json.loads(tercile.to_json(orient="records")),
        "tercile_dollar_vol_superseded": json.loads(tercile_dv.to_json(orient="records")),
        "day_selection": json.loads(day_selection.to_json(orient="records")),
    }
    with open("artifact_build/report_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print("저장: artifact_build/report_data.json, keys:", list(data.keys()))
    for k, v in data.items():
        print(f"  {k}: {len(v)}행")


if __name__ == "__main__":
    main()
