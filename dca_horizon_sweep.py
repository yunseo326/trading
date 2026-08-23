"""
dca_horizon_sweep.py — 사용자 요청(2026-07-28 이어지는 세션): "1년부터 10년 롤링도 정리해서
추가해줄 수 있어?" (기존 TQQQ/QLD/QQQ 적립식 5년 롤링 아티팩트에 이어서).

기존 dca_ninesig_run.py가 5년/10년 두 호라이즌만 스캔했던 것을, DCA_TQQQ/QLD/QQQ 세 전략에
한해 1~10년 정수 호라이즌 전체로 확장한다(9Sig는 이번 요청 범위 밖 — 별도 아티팩트 주제).
5년/10년은 기존 CSV(dca_ninesig_rolling_5y.csv / _10y.csv, 같은 step_months 파라미터)를
그대로 재사용하고 DCA_* 행만 필터링 — 중복 계산하지 않는다.

step_months: 1~5년은 3개월 간격(기존 5년 관례와 동일), 6~10년은 6개월 간격(기존 10년 관례와
동일) — 호라이즌이 길수록 겹치는 구간이 많아지므로 촘촘한 스텝의 한계효용이 낮다.

출력: dca_horizon_sweep.csv — 호라이즌별(1~10년) DCA_TQQQ/QLD/QQQ의 윈도우 수, 평균/중앙값/
최소/최대 XIRR.
"""

from __future__ import annotations

import time

import pandas as pd

import letf_data as ld
import letf_metrics as met
import letf_strategies as st

COST = None  # set from letf_engine default below
CONTRIBUTION = 1.0
CONTRIB_FREQ = "MS"
SYMBOLS = ["TQQQ", "QLD", "QQQ"]


def dca_fn(panel, sym, cost):
    def fn(start, end):
        px = panel[sym].loc[start:end]
        nav, extra = st.strategy14_recurring_dca(px, contribution=CONTRIBUTION,
                                                  contribution_freq=CONTRIB_FREQ,
                                                  cost_pct_roundtrip=cost)
        return nav, extra["cashflows"]
    return fn


def summarize(rdf: pd.DataFrame, horizon: int) -> pd.DataFrame:
    rows = []
    for strat, g in rdf.groupby("strategy"):
        rows.append(dict(
            horizon_years=horizon, strategy=strat, n_windows=len(g),
            mean_xirr=g["xirr"].mean(), median_xirr=g["xirr"].median(),
            min_xirr=g["xirr"].min(), max_xirr=g["xirr"].max(),
            min_start=g.loc[g["xirr"].idxmin(), "start"],
            max_start=g.loc[g["xirr"].idxmax(), "start"],
        ))
    return pd.DataFrame(rows)


def main():
    import letf_engine as eng
    cost = eng.DEFAULT_ROUNDTRIP_COST

    print("[1/2] 데이터 다운로드...")
    panel = ld.build_panel(SYMBOLS)
    common_idx = panel["TQQQ"].dropna().index

    all_summaries = []
    all_raw = []

    # 기존 5년/10년 CSV 재사용 (DCA_*만 필터)
    reused = {
        5: pd.read_csv("dca_ninesig_rolling_5y.csv", parse_dates=["start", "end"]),
        10: pd.read_csv("dca_ninesig_rolling_10y.csv", parse_dates=["start", "end"]),
    }
    for h, df in reused.items():
        dca_only = df[df["strategy"].isin(["DCA_TQQQ", "DCA_QLD", "DCA_QQQ"])].copy()
        dca_only["horizon_years"] = h
        all_raw.append(dca_only)
        all_summaries.append(summarize(dca_only, h))
        print(f"  {h}년(재사용): {len(dca_only)}행")

    print("[2/2] 신규 호라이즌 스캔(1,2,3,4,6,7,8,9년)...")
    new_horizons = [(1, 3), (2, 3), (3, 3), (4, 3), (6, 6), (7, 6), (8, 6), (9, 6)]
    for years, step in new_horizons:
        t0 = time.time()
        frames = []
        for sym in SYMBOLS:
            fn = dca_fn(panel, sym, cost)
            df = met.rolling_window_xirr(fn, common_idx, horizon_years=years, step_months=step)
            df["strategy"] = f"DCA_{sym}"
            frames.append(df)
        rdf = pd.concat(frames, ignore_index=True)
        rdf["horizon_years"] = years
        all_raw.append(rdf)
        all_summaries.append(summarize(rdf, years))
        print(f"  {years}년: {len(rdf)}행, {time.time()-t0:.1f}초")

    summary = pd.concat(all_summaries, ignore_index=True).sort_values(["horizon_years", "strategy"])
    summary.to_csv("dca_horizon_sweep.csv", index=False)
    raw = pd.concat(all_raw, ignore_index=True).sort_values(["horizon_years", "strategy", "start"])
    raw.to_csv("dca_horizon_sweep_raw.csv", index=False)
    print("완료: dca_horizon_sweep.csv / dca_horizon_sweep_raw.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
