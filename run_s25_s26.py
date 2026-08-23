"""
run_s25_s26.py — 2026-08-06 배치 실행: S25(MACD+RSI+200SMA)/S26(RSI14+200SMA
눌림목) 신규 2개 전략을 S&P500 현재 구성종목 유니버스에서 stop%(5/7.5/10%) x
RR(1/2/3/4) 그리드로 백테스트. run_new_strategies.py(S21-S24, 2026-08-04)와
동일한 유니버스/기간/그리드/캐시 재사용 패턴 — 새 fetch 거의 없음.
"""
from __future__ import annotations

import pickle
import time
import warnings

import pandas as pd

import data as dt
import engine as eng
import indicators as ind
import strategies as strat

warnings.filterwarnings("ignore")

US_START = "2006-09-01"
US_END = "2024-12-31"
STOP_GRID = [0.05, 0.075, 0.10]
RR_GRID = [1.0, 2.0, 3.0, 4.0]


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
    regime.to_csv("s25_s26_regime.csv")

    results: dict[tuple, dict] = {}

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            signals = {s: strat.macd_rsi_sma200(df, stop_pct=stop_pct) for s, df in uni.items()}
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("S25", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S25 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open("s25_s26_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            signals = {s: strat.rsi14_sma200_dip(df, stop_pct=stop_pct) for s, df in uni.items()}
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("S26", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S26 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open("s25_s26_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    dv_panel = pd.DataFrame({s: ind.dollar_volume_ma(df, period=20) for s, df in uni.items()}).sort_index()
    dv_panel.to_pickle("s25_s26_dollar_vol_panel.pkl")

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
