"""
run_capacity_grid_new_batches.py — 2026-08-09, Phase C5(선행부). `capacity_grid_lib.py`
(Phase C1, S22 결과와 소수점까지 일치 검증됨)를 이번 세션에 새로 trade-level화된
배치 + 이미 canonical config가 있던 S25/S26/INSIDER_CLUSTER/SHORT_SQUEEZE에 적용해
동시보유 5/10/15 x 교체기준 x 사이징모드 그리드를 만든다. 새 백테스트가 필요 없다
(이미 계산된 canonical trades 위에서 시뮬레이션만 함) — 그래서 Phase C2(-3/-5/-7%
스윕)가 끝나길 기다리지 않고 바로 실행 가능.

3개 유니버스 그룹:
  1) screened top-40 US (survivor 11개 + S1-S20나머지13개의 US) — 동일 스크리닝
     (screen_end=2024-12-30, TOP_N=40)이라 유니버스 공유
  2) screened top-25 KR (S1-S20나머지13개의 KR, cross-sectional 2종 제외)
  3) 전체 497종목 US (S25/S26/INSIDER_CLUSTER/SHORT_SQUEEZE)

CROSS_SECTIONAL(A3/C3)은 capacity/rotation 개념이 안 맞아 제외(모듈독스트링 참고).
market cap lookup: 그룹1/3은 new_strategies_market_cap_panel.pkl(497패널, top-40은
부분집합이라 커버됨), 그룹2는 s1_s20_kr_market_cap_panel.pkl.

산출물: new_batches_capacity_grid_summary.csv, new_batches_capacity_grid_trades.csv
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import tournament as tour

INITIAL_CAPITAL = 100_000.0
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


def run_group(strategies_trades: dict[str, list], market: str, universe: dict,
             master_dates, mc_lookup, summary_rows, all_logs):
    close_cache = {s: df["close"] for s, df in universe.items()}
    close_lookup = make_close_lookup(close_cache)
    for strat_name, trades in strategies_trades.items():
        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        if not candidates_by_day:
            continue
        costs = dt.MARKET_COSTS[market]
        for cap in CAPACITIES:
            for rot_key, rot_label in cgl.available_rotations(mc_lookup):
                for sizing_key, sizing_label in cgl.SIZING_MODES:
                    r = cgl.simulate(strat_name, candidates_by_day, close_lookup, master_dates, cap,
                                     rot_key, "r_multiple", sizing_key, costs, INITIAL_CAPITAL, RISK_PCT,
                                     mc_lookup=mc_lookup)
                    if r is None:
                        continue
                    summary_rows.append({
                        "strategy": strat_name, "market": market, "capacity": cap, "rotation": rot_label,
                        "sizing_mode": sizing_label, "n_trades": r["n_trades"],
                        "trades_per_year": r["trades_per_year"], "win_rate": r["win_rate"],
                        "avg_pnl_pct": r["avg_pnl_pct"], "cagr": r["cagr"], "mdd": r["mdd"],
                        "final_capital": r["final_capital"], "n_rotated_out": r["n_rotated_out"],
                        "n_unaffordable": r["n_unaffordable"],
                    })
                    all_logs.append(r["log"])
        print(f"  {strat_name}/{market}: 완료", flush=True)


def main():
    summary_rows, all_logs = [], []

    # 그룹1: screened top-40 US (survivor 11 + S1-S20나머지13-US)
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
    run_group({**survivor, **s1_s20_us}, "US", screened_us, us500_dates, mc_lookup_us, summary_rows, all_logs)

    # 그룹2: screened top-25 KR (S1-S20나머지13-KR)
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
    run_group(s1_s20_kr, "KR", screened_kr, ks11_dates, mc_lookup_kr, summary_rows, all_logs)

    # 그룹3: 전체 497 US (S25/S26/INSIDER_CLUSTER/SHORT_SQUEEZE)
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
    run_group(grp3_trades, "US", us_uni, us500_dates, mc_lookup_us, summary_rows, all_logs)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv("new_batches_capacity_grid_summary.csv", index=False)
    trades_all = pd.concat(all_logs, ignore_index=True)
    trades_all.to_csv("new_batches_capacity_grid_trades.csv", index=False)
    print(f"\n저장: new_batches_capacity_grid_summary.csv ({len(summary)}행), "
         f"new_batches_capacity_grid_trades.csv ({len(trades_all)}건)")


if __name__ == "__main__":
    main()
