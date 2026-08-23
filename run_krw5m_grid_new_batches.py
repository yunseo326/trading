"""
run_krw5m_grid_new_batches.py — 2026-08-09, Phase C5(원금 500만원부). 신규 배치
(survivor 11개, S1-S20나머지13개, S25/S26/INSIDER_CLUSTER/SHORT_SQUEEZE)에
`krw5m_principal_grid.csv`(S21-S24, whole_share 사이징 전용)와 동일한 스키마로
원금 500만원(1,380원/달러 가정, QUESTIONS.md #39와 동일 환율) 그리드서치를
확장한다 — `run_capacity_grid_new_batches.py`와 동일 구조, initial_capital/
sizing_mode만 다름(whole_share 고정 — 정수 주식 매수만 실제로 가능하므로).

산출물: new_batches_krw5m_grid.csv
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import tournament as tour

KRW_PER_USD = 1_380.0
INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
RISK_PCT = 0.01
CAPACITIES = [5, 10, 15]

MC_PANEL_US = pd.read_pickle("new_strategies_market_cap_panel.pkl")
MC_PANEL_KR = pd.read_pickle("s1_s20_kr_market_cap_panel.pkl")


def make_mc_lookup(panel):
    def _lookup(symbol, date):
        if symbol not in panel.columns:
            return np.nan
        col = panel[symbol]
        if date not in col.index:
            pos = col.index.searchsorted(date)
            if pos == 0:
                return np.nan
            date = col.index[pos - 1]
        v = col.get(date, np.nan)
        return float(v) if pd.notna(v) else np.nan
    return _lookup


def make_close_lookup(close_cache):
    def _lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    return _lookup


def run_group(strategies_trades, market, universe, master_dates, mc_lookup, rows):
    close_cache = {s: df["close"] for s, df in universe.items()}
    close_lookup = make_close_lookup(close_cache)
    costs = dt.MARKET_COSTS[market]
    for strat_name, trades in strategies_trades.items():
        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        if not candidates_by_day:
            continue
        for cap in CAPACITIES:
            for rot_key, rot_label in cgl.available_rotations(mc_lookup):
                r = cgl.simulate(strat_name, candidates_by_day, close_lookup, master_dates, cap,
                                 rot_key, "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT,
                                 mc_lookup=mc_lookup)
                if r is None:
                    continue
                rows.append({"strategy": strat_name, "market": market, "capacity": cap, "rotation": rot_label,
                            "n_trades": r["n_trades"], "cagr": r["cagr"], "mdd": r["mdd"],
                            "final_capital_usd": r["final_capital"], "n_unaffordable": r["n_unaffordable"]})
        print(f"  {strat_name}/{market}: 완료", flush=True)


def main():
    rows = []
    pools = tour.build_candidate_pool()
    us_uni = dt.fetch_universe(pools["US"], "2006-09-01", "2024-12-31", use_cache=True)
    ranked = dt.screen_surge_universe(None, "US", start="2006-09-01", end="2024-12-30",
                                      lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
                                      min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=us_uni)
    screened_us = {s: us_uni[s] for s in ranked.index}
    us500_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True).index
    mc_lookup_us = make_mc_lookup(MC_PANEL_US)

    with open("survivor_trades.pkl", "rb") as f:
        survivor = pickle.load(f)
    with open("s1_s20_batch_trades.pkl", "rb") as f:
        s1_s20 = pickle.load(f)
    cross_sectional = {"A3_cross_sectional_momentum", "C3_low_volatility"}
    s1_s20_us = {name: payload["trades"] for (name, market), payload in s1_s20.items()
                if market == "US" and name not in cross_sectional}

    print("=== 그룹1: screened top-40 US ===", flush=True)
    run_group({**survivor, **s1_s20_us}, "US", screened_us, us500_dates, mc_lookup_us, rows)

    kr_uni_full = dt.fetch_universe(pools["KR"], "2014-09-01", "2024-12-31", use_cache=True)
    ranked_kr = dt.screen_surge_universe(None, "KR", start="2014-09-01", end="2024-12-30",
                                         lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["KR"],
                                         min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["KR"], universe=kr_uni_full)
    screened_kr = {s: kr_uni_full[s] for s in ranked_kr.index}
    ks11_dates = dt.fetch_ohlcv("KS11", start="2014-09-01", end="2024-12-31", use_cache=True).index
    mc_lookup_kr = make_mc_lookup(MC_PANEL_KR)
    s1_s20_kr = {name: payload["trades"] for (name, market), payload in s1_s20.items()
                if market == "KR" and name not in cross_sectional}

    print("=== 그룹2: screened top-25 KR ===", flush=True)
    run_group(s1_s20_kr, "KR", screened_kr, ks11_dates, mc_lookup_kr, rows)

    print("=== 그룹3: 전체 497 US ===", flush=True)
    with open("s25_s26_trades.pkl", "rb") as f:
        s25_s26 = pickle.load(f)
    with open("insider_cluster_trades.pkl", "rb") as f:
        insider = pickle.load(f)
    with open("short_interest_trades.pkl", "rb") as f:
        short_i = pickle.load(f)
    canon_stop, canon_rr = 0.075, 2.0
    grp3_trades = {
        "S25": s25_s26[("S25", canon_stop, canon_rr)]["trades"],
        "S26": s25_s26[("S26", canon_stop, canon_rr)]["trades"],
        "INSIDER_CLUSTER": insider[("INSIDER_CLUSTER", canon_stop, canon_rr)]["trades"],
        "SHORT_SQUEEZE": short_i[("SHORT_SQUEEZE", canon_stop, canon_rr)]["trades"],
    }
    run_group(grp3_trades, "US", us_uni, us500_dates, mc_lookup_us, rows)

    out = pd.DataFrame(rows)
    out.to_csv("new_batches_krw5m_grid.csv", index=False)
    print(f"\n저장: new_batches_krw5m_grid.csv ({len(out)}행)")


if __name__ == "__main__":
    main()
