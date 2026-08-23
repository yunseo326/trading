"""
run_s1_s20_stoprr_sweep.py — 2026-08-09, Phase C2. `run_s1_s20_batch.py`가 만든
canonical(단일 config) 결과에 stop(-3/-5/-7%) x RR(1:1~1:4) 12조합 독립축 스윕을
추가한다. 이 배치(screened universe 40 US / 24 KR)는 종목 수가 적어 그리드 비용이
낮다(canonical 1개 config가 전략당 ~10~20초) — 12배로 늘어도 US 전체 약
13전략x12combo x~15s ~= 40분, KR은 더 빠름.

스탑 방식: 이 13개 전략은 stop_pct 파라미터가 없는 ATR기반 계열(`_atr_stop_long` =
close - max(ATR_MULT*ATR, STOP_FLOOR_PCT*close))이다. "-3/-5/-7%" 스윕을 이
계열에 이식하는 방법을 QUESTIONS.md #44에 기록한 대로 다음처럼 정의한다:
`strategies.stop_width_override(atr_mult=0.0, stop_floor_pct=X)`로 ATR 성분을
0으로 죽이고 STOP_FLOOR_PCT만 순수 %스탑으로 작동하게 한다 — S21-S27과 동일한
"고정 %스탑" 의미로 통일해 배치 간 비교 가능하게 하는 선택(전략 고유 ATR 설계를
보존하는 대안도 있었으나, 사용자가 명시적으로 요청한 "-3,-5,-7"이 순수 %값이므로
문자 그대로 해석).

산출물: s1_s20_stoprr_trades.pkl — {(strategy, market, stop_pct, rr): {"trades":.., "equity":..}}
CROSS_SECTIONAL(A3,C3)은 이 스윕에서 제외(가중치 리밸런싱 방식이라 stop/RR 개념 자체가 없음).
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
from run_s1_s20_batch import SINGLE_NAME_REMAINING, MIN_ENTRY, get_universe

warnings.filterwarnings("ignore")

STOP_GRID = [0.03, 0.05, 0.07]
RR_GRID = [1.0, 2.0, 3.0, 4.0]
MARKETS = ["US", "KR"]
OUT_PATH = "s1_s20_stoprr_trades.pkl"


def main():
    results: dict[tuple, dict] = {}
    universes = {}
    for market in MARKETS:
        t0 = time.time()
        universes[market] = get_universe(market)
        print(f"{market}: universe {len(universes[market])} symbols ({time.time()-t0:.1f}s)", flush=True)

    for market in MARKETS:
        universe = universes[market]
        for name in SINGLE_NAME_REMAINING:
            fn = strat.SINGLE_NAME[name]
            for stop_pct in STOP_GRID:
                t1 = time.time()
                with strat.stop_width_override(atr_mult=0.0, stop_floor_pct=stop_pct):
                    signals = {s: fn(df) for s, df in universe.items()}
                for rr in RR_GRID:
                    trades, eq = eng.backtest_portfolio(universe, signals, market=market, rr=rr, dynamic_slippage=True)
                    trades = [t for t in trades if t.entry_date >= MIN_ENTRY[market]]
                    results[(name, market, stop_pct, rr)] = {"trades": trades, "equity": eq}
                print(f"{name}/{market} stop={stop_pct}: 4xRR done ({time.time()-t1:.1f}s)", flush=True)
                with open(OUT_PATH, "wb") as f:
                    pickle.dump(results, f)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
