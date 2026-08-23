"""
run_s1_s20_walkforward_oos.py — 2026-08-09, 사용자 지시 "S1-S20 나머지 13개
walk-forward OOS 재검증 진행해줘"(로드맵 §5 우선순위 높음 항목). ALPHA_LOG.md §18/
QUESTIONS.md #42에서 스코프아웃했던 후속 작업 — Phase A3 canonical 단일config
결과(US 11/13 양의 E[R], 하지만 OOS 미검증)를 `walkforward.py`의 기존 롤링폴드
검증 로직(11개 survivor의 SURVIVOR_PARAMS를 확정할 때 쓴 것과 동일한 방법론,
engine.py 사이징버그 수정 이후 첫 재실행)으로 진짜 검증한다.

`walkforward.py`를 수정하지 않고 그대로 import해서 재사용한다(공유 파일이라
건드리지 않음 — 다른 세션이 동시에 손대고 있을 수 있음, 이 세션의 확립된 관례).
`strat.SINGLE_NAME`/`strat.CROSS_SECTIONAL`을 이 프로세스 안에서만 13개로
일시적으로 좁혀서 `run_rolling_walkforward()`를 그대로 호출 — 원본 21+2전략
전체를 다시 돌리는 대신(그러면 이미 검증된 survivor 11개까지 중복 실행) 목표
13개만 스코프. `checkpoint_path`를 새 파일로 지정해 기존
walkforward_rolling_*.csv(원본 21전략 결과)는 건드리지 않는다.

산출물: s1_s20_walkforward_oos_detail.csv / s1_s20_walkforward_oos_summary.csv
(walkforward.py와 동일 스키마 — final_verdict: 생존/실패/참고용(표본부족))
"""
from __future__ import annotations

import data as dt
import strategies as strat
import tournament as tour
import walkforward as wf

TARGET_13 = [
    "S1_gap_and_go", "S2_vcp_breakout", "S5_high_tight_flag", "S6_new_high_momentum",
    "S7_ttm_squeeze", "S9_ema_pullback_continuation", "S11_golden_cross", "S12_episodic_pivot",
    "C1_mean_reversion", "C2_support_resistance", "S15_week52_low_reversal",
    "S19_double_bottom_breakout", "S20_inverse_head_and_shoulders",
]


def main():
    # 이 프로세스 안에서만 SINGLE_NAME/CROSS_SECTIONAL을 13개로 좁힘(파일 수정 없음,
    # 프로세스 종료 시 원상복구 불필요 — 어차피 재시작마다 새로 import됨)
    strat.SINGLE_NAME = {k: v for k, v in strat.SINGLE_NAME.items() if k in TARGET_13}
    strat.CROSS_SECTIONAL = {}
    assert len(strat.SINGLE_NAME) == 13, f"expected 13, got {len(strat.SINGLE_NAME)}: {list(strat.SINGLE_NAME)}"

    print("Building candidate pools (S&P500 for US, KOSPI+KOSDAQ for KR)...", flush=True)
    pools = tour.build_candidate_pool()
    for mkt, syms in pools.items():
        print(f"  {mkt}: {len(syms)} candidates", flush=True)

    print("Fetching full candidate history per-market (cached after first run)...", flush=True)
    candidate_data = {}
    for mkt, syms in pools.items():
        cand_start = wf.FOLD_CONFIG[mkt]["candidate_start"]
        print(f"  {mkt}: {cand_start}..{wf.END}", flush=True)
        candidate_data[mkt] = dt.fetch_universe(syms, cand_start, wf.END, use_cache=True)
    for mkt, u in candidate_data.items():
        print(f"  {mkt}: {len(u)}/{len(pools[mkt])} candidates fetched", flush=True)

    detail, summary = wf.run_rolling_walkforward(candidate_data, checkpoint_path="s1_s20_walkforward_oos_detail.csv")
    detail.to_csv("s1_s20_walkforward_oos_detail.csv", index=False)
    summary.to_csv("s1_s20_walkforward_oos_summary.csv", index=False)

    print("\n=== Summary (survival across rolling folds) ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
