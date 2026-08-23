"""
run_krw5m_fundamentals.py — 2026-08-09, 원금 500만원 추천 완성도 보완. 생존 27개
중 펀더멘털 4종(QUALITY/VALUE_MOMENTUM/PBR_FSCORE/PBR_FSCORE_VALUE_MOMENTUM)만
KRW5M 그리드가 빠져있던 걸 채운다 — `fundamentals_trades.pkl`에 canonical trades가
이미 있어 `capacity_grid_lib.py`(survivor/S1-S20/S25-27/INSIDER/SHORT에 이미
적용된 검증된 라이브러리) 재사용, 새 백테스트 없음. 급등주모멘텀 4종은
raw trade 리스트가 저장돼 있지 않아(momentum_breakout_results.pkl은 fold 집계만
보관, ALPHA_LOG §16) 이번엔 제외 — QUESTIONS.md 기록.

natural_col='return_pct' 사용(펀더멘털은 swing_screens.backtest_periodic_selection
경로라 S23/S24와 동일하게 stop_level=entry_fill*(1-stop_pct) 직접계산 방식 —
r_multiple보다 return_pct가 자연스러운 실현손익 척도, 원본 analyze_new_strategies.py
S23/S24 처리와 동일 관례).

산출물: krw5m_fundamentals_grid.csv
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt

KRW_PER_USD = 1_380.0
INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
RISK_PCT = 0.01
CAPACITIES = [5, 10, 15]
MC_PANEL_US = pd.read_pickle("new_strategies_market_cap_panel.pkl")


def mc_lookup(symbol, date):
    if symbol not in MC_PANEL_US.columns:
        return np.nan
    col = MC_PANEL_US[symbol]
    if date not in col.index:
        pos = col.index.searchsorted(date)
        if pos == 0:
            return np.nan
        date = col.index[pos - 1]
    v = col.get(date, np.nan)
    return float(v) if pd.notna(v) else np.nan


def main():
    with open("fundamentals_trades.pkl", "rb") as f:
        d = pickle.load(f)
    sp500 = dt.get_index_constituents("S&P500")
    with open("fundamentals_snapshots.pkl", "rb") as f:
        snaps = pickle.load(f)
    uni = dt.fetch_universe(list(snaps.keys()), start="2006-09-01", end="2024-12-31", use_cache=True)
    close_cache = {s: df["close"] for s, df in uni.items()}

    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)

    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    rows = []
    for strat_name in ["QUALITY", "VALUE_MOMENTUM", "PBR_FSCORE", "PBR_FSCORE_VALUE_MOMENTUM"]:
        key = (strat_name, 0.075, 2.0)
        if key not in d:
            continue
        trades = d[key]["trades"]
        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="return_pct")
        if not candidates_by_day:
            continue
        for cap in CAPACITIES:
            for rot_key, rot_label in cgl.available_rotations(mc_lookup):
                r = cgl.simulate(strat_name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                                 "return_pct", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
                if r is None:
                    continue
                rows.append({"strategy": strat_name, "market": "US", "capacity": cap, "rotation": rot_label,
                            "n_trades": r["n_trades"], "cagr": r["cagr"], "mdd": r["mdd"],
                            "final_capital_usd": r["final_capital"], "n_unaffordable": r["n_unaffordable"]})
        print(f"{strat_name}: 완료", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv("krw5m_fundamentals_grid.csv", index=False)
    print(f"저장: krw5m_fundamentals_grid.csv ({len(out)}행)", flush=True)


if __name__ == "__main__":
    main()
