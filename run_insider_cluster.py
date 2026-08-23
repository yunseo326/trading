"""
run_insider_cluster.py — 2026-08-06 배치 실행: 내부자 클러스터 매수(SEC EDGAR
Form 3/4/5, `insider_data.py`) 전략을 S&P500 현재 구성종목 유니버스에서
stop%(5/7.5/10%) x RR(1/2/3/4) 그리드로 백테스트. run_new_strategies.py/
run_s25_s26.py와 동일 패턴.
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

warnings.filterwarnings("ignore")

US_START = "2006-09-01"
US_END = "2024-12-31"
STOP_GRID = [0.05, 0.075, 0.10]
RR_GRID = [1.0, 2.0, 3.0, 4.0]
MIN_INSIDERS = 2
WINDOW_DAYS = 30


def load_universe():
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start=US_START, end=US_END, use_cache=True)
    index_df = dt.fetch_ohlcv("US500", start=US_START, end=US_END, use_cache=True)
    print(f"universe: {len(uni)}/{len(syms)} symbols fetched, index rows={len(index_df)}", flush=True)
    return uni, index_df


def main():
    uni, index_df = load_universe()
    regime = dt.classify_regime(index_df, confirm_days=5)
    regime.to_csv("insider_cluster_regime.csv")

    events = pd.read_csv("insider_cluster_events.csv", parse_dates=["trigger_date"])
    events = events[events["n_distinct_insiders"] >= MIN_INSIDERS]
    trigger_map = events.groupby("ticker")["trigger_date"].apply(list).to_dict()
    matched = [s for s in uni if s in trigger_map]
    print(f"클러스터 이벤트 보유 종목: {len(matched)}/{len(uni)} (S&P500 현재 구성종목 기준)",
         flush=True)

    signal_cache = {
        s: ins.insider_cluster_signal(df, trigger_map.get(s, []), stop_pct=0.075)
        for s, df in uni.items()
    }
    n_total_events = sum(int(sig["entry"].sum()) for sig in signal_cache.values())
    print(f"총 신호(트리거) 수: {n_total_events}건", flush=True)

    results: dict[tuple, dict] = {}
    for stop_pct in STOP_GRID:
        signals = {s: ins.insider_cluster_signal(df, trigger_map.get(s, []), stop_pct=stop_pct)
                  for s, df in uni.items()}
        for rr in RR_GRID:
            t0 = time.time()
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("INSIDER_CLUSTER", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"INSIDER_CLUSTER stop={stop_pct} rr={rr}: n_trades={len(trades)} "
                 f"({time.time()-t0:.1f}s)", flush=True)
            with open("insider_cluster_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    dv_panel = pd.DataFrame({s: ind.dollar_volume_ma(df, period=20) for s, df in uni.items()}).sort_index()
    dv_panel.to_pickle("insider_cluster_dollar_vol_panel.pkl")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
