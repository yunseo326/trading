"""
run_expensive_stoprr_sweep.py — 2026-08-09, Phase C2. SHORT_SQUEEZE/INSIDER_CLUSTER/
S25/S26(전부 497종목 풀유니버스라 조합당 100~300초대로 비쌈)에 -3/-5/-7% x
RR(1:1~1:4) 12조합 신규 스윕을 추가한다. 기존 5/7.5/10% 그리드 pkl은 건드리지 않고
(회귀 위험 방지) 새 파일에 신규 조합만 저장한다. 각 전략은 stop_pct를 직접 받는
설계라(ATR 계열 아님) override 불필요.

산출물: expensive_stoprr_trades.pkl — {(strategy, stop_pct, rr): {"trades":.., "equity":..}}
"""
from __future__ import annotations

import pickle
import time
import warnings

import pandas as pd

import data as dt
import engine as eng
import indicators as ind
import insider_strategy as ins
import short_interest_strategy as sis
import strategies as strat

warnings.filterwarnings("ignore")

STOP_GRID = [0.03, 0.05, 0.07]
RR_GRID = [1.0, 2.0, 3.0, 4.0]
US_START = "2006-09-01"
US_START_SI = "2017-01-01"
US_END = "2024-12-31"
OUT_PATH = "expensive_stoprr_trades.pkl"


def load_universe(start):
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start=start, end=US_END, use_cache=True)
    return uni


def main():
    results: dict[tuple, dict] = {}

    uni = load_universe(US_START)
    print(f"US universe (2006~): {len(uni)} symbols", flush=True)

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            signals = {s: strat.macd_rsi_sma200(df, stop_pct=stop_pct) for s, df in uni.items()}
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("S25", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S25 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open(OUT_PATH, "wb") as f:
                pickle.dump(results, f)

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            signals = {s: strat.rsi14_sma200_dip(df, stop_pct=stop_pct) for s, df in uni.items()}
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("S26", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S26 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open(OUT_PATH, "wb") as f:
                pickle.dump(results, f)

    events = pd.read_csv("insider_cluster_events.csv", parse_dates=["trigger_date"])
    events = events[events["n_distinct_insiders"] >= 2]
    trigger_map = events.groupby("ticker")["trigger_date"].apply(list).to_dict()
    for stop_pct in STOP_GRID:
        signals = {s: ins.insider_cluster_signal(df, trigger_map.get(s, []), stop_pct=stop_pct)
                  for s, df in uni.items()}
        for rr in RR_GRID:
            t0 = time.time()
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("INSIDER_CLUSTER", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"INSIDER_CLUSTER stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open(OUT_PATH, "wb") as f:
                pickle.dump(results, f)

    uni_si = load_universe(US_START_SI)
    print(f"US universe (2017~, short-interest): {len(uni_si)} symbols", flush=True)
    si = pd.read_parquet("short_interest_all.parquet")
    si["publicationDate"] = pd.to_datetime(si["publicationDate"])
    si = si.sort_values(["symbolCode", "settlementDate"])
    trigger_map_si = {}
    for sym, g in si[si["symbolCode"].isin(uni_si.keys())].groupby("symbolCode"):
        triggers = sis.squeeze_trigger_dates(g, days_to_cover_min=4.0, change_pct_min=20.0)
        if triggers:
            trigger_map_si[sym] = triggers
    for stop_pct in STOP_GRID:
        signals = {s: sis.short_squeeze_signal(df, trigger_map_si.get(s, []), stop_pct=stop_pct)
                  for s, df in uni_si.items()}
        for rr in RR_GRID:
            t0 = time.time()
            trades, eq = eng.backtest_portfolio(uni_si, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("SHORT_SQUEEZE", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"SHORT_SQUEEZE stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open(OUT_PATH, "wb") as f:
                pickle.dump(results, f)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
