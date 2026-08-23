"""
run_momentum_breakout_stage3b.py — 2026-08-05 후속 실행: Stage 3(사이징 스윕)를
"진짜 walk-forward 생존자"인 trend_template + 고정 -8% 손절 위에서 다시 돌린다.

원래 run_momentum_breakout.py의 Stage 3 선택 로직은 "전체표본 E[R] 최고"를 기준으로
승자를 골랐는데(vcp_surge, 고정 -7%), 결과를 보니 44개 설정 중 walk-forward 엄격
생존(폴드 70% 이상)을 통과한 건 trend_template+고정8% 단 하나뿐이었다 — E[R] 점추정치가
높다고 폴드 전반에서 안정적인 것은 아니라는, 그 자체로 의미있는 발견(ALPHA_LOG.md 기록
예정). 그 "진짜 생존자" 위에는 사이징 스윕이 한 번도 안 돌아갔으므로 이 스크립트로
보충한다. momentum_breakout_results.pkl에 append(기존 44개 결과는 그대로 유지).
"""

from __future__ import annotations

import pickle
import time
import warnings

import numpy as np

import engine as eng
import run_momentum_breakout as rmb

warnings.filterwarnings("ignore")

CHECKPOINT_PATH = rmb.CHECKPOINT_PATH


def main():
    t_start = time.time()
    uni, index_df = rmb.load_universe()
    import momentum_screens as ms
    regime_mask = ms.regime_index_above_sma200(index_df)

    with open(CHECKPOINT_PATH, "rb") as f:
        results = pickle.load(f)

    screen = "trend_template"
    stop_rule = ("fixed", {"stop_pct": 0.08})

    def _run_and_record(key, sizing):
        t0 = time.time()
        trades, eq = rmb.run_one(uni, regime_mask, screen, stop_rule, sizing)
        detail, summ = rmb.walkforward_slice(trades, eq)
        full_metrics = eng.compute_metrics(
            trades, eq, rr=sizing.get("rr", eng.RR), risk_pct=sizing.get("risk_pct", eng.DEFAULT_RISK_PCT),
            include_ruin_bootstrap=False,
        )
        results[key] = {
            "screen": screen, "stop_rule": stop_rule, "sizing": sizing,
            "n_trades_full": len(trades), "full_metrics": full_metrics,
            "fold_detail": detail, "wf_summary": summ,
        }
        with open(CHECKPOINT_PATH, "wb") as f:
            pickle.dump(results, f)
        print(f"{key}: n_trades={len(trades)} full_E[R]={full_metrics.get('expectancy_R', float('nan')):.4f} "
              f"OOS_verdict={summ['verdict']} OOS_E[R]={summ['oos_expectancy_R']} "
              f"survival={summ['n_survived_folds']}/{summ['n_eligible_folds']} "
              f"({time.time()-t0:.0f}s)", flush=True)

    for risk_pct in (0.01, 0.02):
        for cap in (0.20, 0.30):
            for heat in (0.06, 0.10):
                for tranches in (1, 3):
                    sizing = dict(risk_pct=risk_pct, single_name_cap_pct=cap,
                                 portfolio_heat_cap_pct=heat, entry_tranches=tranches, rr=eng.RR)
                    key = ("stage3b_trend_template", risk_pct, cap, heat, tranches)
                    _run_and_record(key, sizing)

    print(f"\nDONE stage3b in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
