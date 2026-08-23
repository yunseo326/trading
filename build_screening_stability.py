"""
build_screening_stability.py — 2026-08-10, 사용자 지시 "6개월간의 수익을 비교하는
거라고 해도, 시작할 때 40종목과 3개월 뒤의 40종목은 다른거아냐? ... 40위 순위가
변동되는 종목들을 추적해서 관찰해야할 것 같".

두 가지를 실제로 확인한다:
  1) 6개월 폴드 초반 vs 중반(3개월 후) 명단이 얼마나 다른지(폴드 내 스크리닝
     staleness) — 폴드 시작일 명단 vs 그 폴드 중간일에 다시 스크리닝했을 때
     명단을 직접 대조.
  2) 경계 근처(순위 30~50) 종목들이 매일 스크리닝하면 얼마나 왔다갔다하는지
     (사용자가 우려한 "휘핑") — 최근 1년을 매일 단위로 재스크리닝해 각 종목의
     일별 순위를 추적, 상위40 안팎 출입 빈도를 집계.

산출물: fold_midpoint_staleness.csv, daily_rank_stability.csv
"""
from __future__ import annotations

import pandas as pd

import data as dt
import tournament as tour
import walkforward as wf

TODAY = "2026-08-10"


def main():
    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)

    # --- 1) 폴드 초반 vs 중반(3개월 후) staleness ---
    folds = wf.build_folds("2007-01-01", "2010-01-01", end=TODAY)
    recent_folds = [f for f in folds if f["oos_start"] >= pd.Timestamp("2023-01-01")]
    stale_rows = []
    for f in recent_folds:
        start_screen_end = (f["oos_start"] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        mid_date = f["oos_start"] + pd.Timedelta(days=90)
        if mid_date > f["oos_end"]:
            continue
        mid_screen_end = (mid_date - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        start_list = set(dt.screen_surge_universe(
            None, "US", start="2006-09-01", end=start_screen_end,
            lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
            min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data).index)
        mid_list = set(dt.screen_surge_universe(
            None, "US", start="2006-09-01", end=mid_screen_end,
            lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
            min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data).index)
        overlap = start_list & mid_list
        stale_rows.append({
            "fold_start": f["oos_start"].date(), "mid_date": mid_date.date(),
            "n_overlap": len(overlap), "n_total": 40,
            "overlap_pct": len(overlap) / 40,
            "dropped": ",".join(sorted(start_list - mid_list)),
            "added": ",".join(sorted(mid_list - start_list)),
        })
        print(f"폴드 {f['oos_start'].date()}: 시작일vs+90일 겹침 {len(overlap)}/40 "
             f"({len(overlap)/40:.0%})", flush=True)

    pd.DataFrame(stale_rows).to_csv("fold_midpoint_staleness.csv", index=False)

    # --- 2) 최근 1년 매일 재스크리닝, 순위 안정성 추적 ---
    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True)
    trading_days = us500.index[us500.index >= pd.Timestamp("2025-08-10")]
    # 매일은 비용이 크므로 주 1회(매주 월요일 근사: 5거래일마다)로 샘플링
    sample_days = trading_days[::5]
    print(f"\n최근 1년, {len(sample_days)}개 샘플일(약 5거래일 간격)로 재스크리닝", flush=True)

    rank_history = {}  # symbol -> {date: rank or None}
    for d in sample_days:
        screen_end = d.strftime("%Y-%m-%d")
        ranked = dt.screen_surge_universe(
            None, "US", start="2006-09-01", end=screen_end,
            lookback=tour.SCREEN_LOOKBACK, top_n=100,  # 상위 100까지 뽑아 40 경계 안팎 다 봄
            min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
        for rank, sym in enumerate(ranked.index, 1):
            rank_history.setdefault(sym, {})[screen_end] = rank

    rank_df = pd.DataFrame(rank_history).T  # index=symbol, columns=date
    rank_df.to_csv("daily_rank_stability.csv")

    # 순위<=40인 날이 1번이라도 있었던 종목들만, 40 안팎 출입 횟수 집계
    in_top40 = rank_df <= 40
    flips = (in_top40.astype(float).diff(axis=1).abs() == 1).sum(axis=1)
    ever_in = in_top40.any(axis=1)
    churn = pd.DataFrame({"n_flips_in_out": flips[ever_in], "pct_days_in_top40": in_top40.loc[ever_in].mean(axis=1)})
    churn = churn.sort_values("n_flips_in_out", ascending=False)
    churn.to_csv("rank40_churn_summary.csv")

    print("\n=== 상위40 경계 출입이 가장 잦은 종목 top15 (샘플기간 내) ===", flush=True)
    print(churn.head(15).to_string(), flush=True)
    print(f"\n40위 안에 한 번이라도 들었던 종목 수: {ever_in.sum()}, "
         f"평균 출입 횟수: {flips[ever_in].mean():.1f}회", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
