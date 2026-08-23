"""
build_top5_rr_sweep_unscreened.py — 2026-08-17, 사용자 지시 "상위전략 5개에
대해 실제로 사용하고 싶어 ... 손익비 1:1, 1:2, 1:3, 1:4의 차이가 어떻게
나오는지 알려줘" (항목1). `tournament.get_survivor_trades()`와 동일 패턴
(고정 스냅샷 스크리닝 1회 + `eng.backtest_portfolio`)이지만 canonical RR
하나가 아니라 rr∈{1,2,3,4} 전체를 스윕해서, 무스크리닝 전체유니버스 기준
RR 민감도를 낸다. 스크리닝은 RR과 무관하므로 1회만, 전략별 signals도
RR과 무관(atr_mult만 영향)이므로 RR 루프 밖에서 1회만 계산 — 계산량을
5전략×4RR=20 `backtest_portfolio` 호출로 최소화.

트레이드 단위(E[R]/win_rate — `unified_stoprr_breakdown.json`과 동일 6필드
스키마, axis="rr" 고정)와 포트폴리오 단위(`eng.compute_metrics`의
cagr/max_drawdown/sharpe/min_sample_ok/verdict) 둘 다 낸다 — 사용자가
부분 이익실현 여부를 판단하려면 트레이드 기대값뿐 아니라 실제 포트폴리오
CAGR/MDD 차이도 봐야 하기 때문.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import strategies as strat
import tournament as tour

STRATEGIES5 = [
    "A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
    "S17_fibonacci_retracement_bounce", "S3_darvas_box",
]
RR_GRID = [1.0, 2.0, 3.0, 4.0]
SCREEN_END = "2024-12-30"
CANDIDATE_START = "2006-09-01"
END = "2024-12-31"
MIN_ENTRY = pd.Timestamp("2010-01-01")
OUT_JSON = "artifact_build_top5/top5_rr_sweep_unscreened.json"


def main():
    # tour.build_candidate_pool()은 US pool만 필요해도 KOSPI/KOSDAQ까지 항상
    # 같이 가져오다가 FDR 레이트리밋(HTTP 429)에 걸린 적이 있어, US만 직접 구성.
    sp500 = dt.get_index_constituents("S&P500")
    us_pool = sorted(set(sp500))
    candidate_data = dt.fetch_universe(us_pool, CANDIDATE_START, END)
    ranked = dt.screen_surge_universe(
        None, "US", start=CANDIDATE_START, end=SCREEN_END,
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    universe = {s: candidate_data[s] for s in ranked.index}
    print(f"screened universe: {len(universe)} symbols", flush=True)

    rows = []
    for name in STRATEGIES5:
        _, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in universe.items()}

        for rr in RR_GRID:
            t0 = time.time()
            trades, equity = eng.backtest_portfolio(
                universe, signals, market="US", rr=rr, dynamic_slippage=True)
            trades = [t for t in trades if t.entry_date >= MIN_ENTRY]

            r_mults = np.array([t.r_multiple for t in trades])
            n = len(trades)
            expected_return_R = float(r_mults.mean()) if n else float("nan")
            win_rate = float((r_mults > 0).mean()) if n else float("nan")

            m = eng.compute_metrics(trades, equity, rr=rr, risk_pct=eng.DEFAULT_RISK_PCT)

            rows.append({
                "strategy": name, "market": "US", "rr": rr,
                "n_trades": n, "expected_return_R": expected_return_R, "win_rate": win_rate,
                "cagr": m.get("cagr"), "max_drawdown": m.get("max_drawdown"),
                "sharpe": m.get("sharpe"), "min_sample_ok": m.get("min_sample_ok"),
                "verdict": m.get("verdict"),
            })
            print(f"{name} rr={rr}: n={n} E[R]={expected_return_R:+.3f} "
                  f"cagr={m.get('cagr'):+.2%} mdd={m.get('max_drawdown'):.2%} "
                  f"({time.time()-t0:.1f}s)", flush=True)

            with open(OUT_JSON, "w") as f:
                clean = [{k: (None if isinstance(v, float) and (np.isnan(v) or np.isinf(v)) else v)
                         for k, v in r.items()} for r in rows]
                json.dump(clean, f, ensure_ascii=False, allow_nan=False)

    print(f"\nDONE: {len(rows)} rows -> {OUT_JSON}")


if __name__ == "__main__":
    main()
