"""
run_s1_s20_batch.py — 2026-08-09, "전체 전략 확장" Phase A3.

S1-S20/A1-C3 중 11개 survivor(SURVIVOR_PARAMS, tournament.get_survivor_trades()로
이미 재생성됨, ALPHA_LOG.md §16)를 제외한 나머지 13개 SINGLE_NAME 전략
(S1,S2,S5,S6,S7,S9,S11,S12,C1,C2,S15,S19,S20) + 2개 CROSS_SECTIONAL 전략(A3,C3)을
US/KR 양쪽에서 trade-level로 재백테스트한다. 이 13+2개는 이전에 trade 단위 결과가
저장된 적이 없다(walkforward.py는 fold 요약만 남김) — 이번이 최초의 전체기간
trade-level 영속화다.

스코프(QUESTIONS.md #41 기록): tournament.get_survivor_trades()와 동일하게 전략당
**canonical 1개 config**(전략 고유 기본 stop_price 계산식 그대로, R:R=3.0)로 1회
full-history backtest만 수행한다 — S21-S27처럼 stop%(5/7.5/10%)x RR(1~4) 12그리드를
13개 전략 x 2개 시장에 다 돌리면(추정 10시간+) 오늘 새벽 일정 안에 못 끝난다. 이
13개는 애초에 SURVIVOR_PARAMS에 못 들어간(과거 walk-forward에서 실패 판정) 전략들이라,
canonical 1개 config로 "엔진버그 수정 후에도 여전히 실패인지" 먼저 확인하는 게
비용 대비 가치가 높다. 유망한 게 나오면 Phase C2에서 그 전략만 넓은 grid로 재검증.

스탑 방식 주의: 이 13개 전략은 S21-S27처럼 stop_pct 파라미터를 받지 않는다 —
strategies.py의 `_atr_stop_long`(= close - max(ATR_MULT*ATR, STOP_FLOOR_PCT*close))를
공유하는 21개 SINGLE_NAME 계열이다. 여기서는 override 없이 모듈 기본값
(ATR_MULT=2.5, STOP_FLOOR_PCT=2.5%)을 그대로 쓴다 — walkforward.py의 매 폴드
호출과 동일한 "기본 스탑폭" 조건.

산출물: s1_s20_batch_trades.pkl — {(strategy_name, market): {"trades":[...], "equity":...}}
"""
from __future__ import annotations

import pickle
import time
import warnings

import pandas as pd

import data as dt
import engine as eng
import strategies as strat
import tournament as tour
import walkforward as wf

warnings.filterwarnings("ignore")

SINGLE_NAME_REMAINING = [
    "S1_gap_and_go", "S2_vcp_breakout", "S5_high_tight_flag", "S6_new_high_momentum",
    "S7_ttm_squeeze", "S9_ema_pullback_continuation", "S11_golden_cross", "S12_episodic_pivot",
    "C1_mean_reversion", "C2_support_resistance", "S15_week52_low_reversal",
    "S19_double_bottom_breakout", "S20_inverse_head_and_shoulders",
]
CROSS_SECTIONAL_NAMES = ["A3_cross_sectional_momentum", "C3_low_volatility"]
MARKETS = ["US", "KR"]
SCREEN_END = "2024-12-30"
RR = 3.0  # 프로젝트 원래 R:R 기본값 (SURVIVOR_PARAMS 중 최빈값과도 근접) — canonical 1개 config
MIN_ENTRY = {"US": pd.Timestamp("2010-01-01"), "KR": pd.Timestamp("2018-01-01")}
OUT_PATH = "s1_s20_batch_trades.pkl"


def get_universe(market: str) -> dict[str, pd.DataFrame]:
    pools = tour.build_candidate_pool()
    cfg = wf.FOLD_CONFIG[market]
    candidate_data = dt.fetch_universe(pools[market], cfg["candidate_start"], wf.END, use_cache=True)
    ranked = dt.screen_surge_universe(
        None, market, start=cfg["candidate_start"], end=SCREEN_END,
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N[market],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL[market], universe=candidate_data)
    return {s: candidate_data[s] for s in ranked.index}


def main():
    results: dict[tuple, dict] = {}

    for market in MARKETS:
        t0 = time.time()
        universe = get_universe(market)
        print(f"{market}: universe {len(universe)} symbols screened ({time.time()-t0:.1f}s)", flush=True)

        for name in SINGLE_NAME_REMAINING:
            fn = strat.SINGLE_NAME[name]
            t1 = time.time()
            signals = {s: fn(df) for s, df in universe.items()}
            trades, eq = eng.backtest_portfolio(universe, signals, market=market, rr=RR, dynamic_slippage=True)
            trades = [t for t in trades if t.entry_date >= MIN_ENTRY[market]]
            results[(name, market)] = {"trades": trades, "equity": eq}
            print(f"{name}/{market}: n_trades={len(trades)} ({time.time()-t1:.1f}s)", flush=True)
            with open(OUT_PATH, "wb") as f:
                pickle.dump(results, f)

        for name in CROSS_SECTIONAL_NAMES:
            fn = strat.CROSS_SECTIONAL[name]
            t1 = time.time()
            panel = dt.close_panel(universe)
            weights = fn(panel)
            equity, trades = eng.backtest_cross_sectional(universe, weights, market=market)
            trades = [t for t in trades if t.exit_date >= MIN_ENTRY[market]]
            results[(name, market)] = {"trades": trades, "equity": equity}
            print(f"{name}/{market}: n_trades={len(trades)} ({time.time()-t1:.1f}s)", flush=True)
            with open(OUT_PATH, "wb") as f:
                pickle.dump(results, f)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
