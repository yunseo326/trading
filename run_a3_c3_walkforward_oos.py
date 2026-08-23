"""
run_a3_c3_walkforward_oos.py — 2026-08-09, 사용자 지시 "A3/C3 재검증도 지금
병행 시작해줘". `run_s1_s20_walkforward_oos.py`와 동일 패턴(walkforward.py 수정
없이 재사용, 프로세스 내에서만 대상을 좁힘) — 이번엔 SINGLE_NAME을 비우고
CROSS_SECTIONAL 2개(A3_cross_sectional_momentum, C3_low_volatility)만 남긴다.
이 둘은 랭킹 최상위(+27.5%/+16.0%, all_strategies_summary.csv)인데 아직
OOS 미검증이라 로드맵 최우선 후보였음(ALPHA_LOG.md §25/§28).

산출물: a3_c3_walkforward_oos_detail.csv / a3_c3_walkforward_oos_summary.csv
"""
from __future__ import annotations

import data as dt
import strategies as strat
import tournament as tour
import walkforward as wf


def main():
    strat.SINGLE_NAME = {}
    strat.CROSS_SECTIONAL = {k: v for k, v in strat.CROSS_SECTIONAL.items()
                             if k in ("A3_cross_sectional_momentum", "C3_low_volatility")}
    assert len(strat.CROSS_SECTIONAL) == 2, list(strat.CROSS_SECTIONAL)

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

    detail, summary = wf.run_rolling_walkforward(candidate_data, checkpoint_path="a3_c3_walkforward_oos_detail.csv")
    detail.to_csv("a3_c3_walkforward_oos_detail.csv", index=False)
    summary.to_csv("a3_c3_walkforward_oos_summary.csv", index=False)

    print("\n=== Summary (survival across rolling folds) ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
