"""
run_short_interest.py — 2026-08-07 배치 실행: 공매도 잔고 스퀴즈 셋업 전략을
S&P500 현재 구성종목 유니버스에서 stop%(5/7.5/10%) x RR(1:1~4:1) 그리드로
백테스트. run_new_strategies.py/run_insider_cluster.py와 동일 패턴.

기간이 짧다(FINRA 데이터가 2017-12-29부터만 존재 — short_interest_data.py
docstring 참고): 이 전략만 예외적으로 2017-12-29~2024-12-31(~7년) 범위로
walk-forward를 진행한다.
"""
from __future__ import annotations

import pickle
import time
import warnings

import pandas as pd

import data as dt
import engine as eng
import indicators as ind
import short_interest_strategy as sis

warnings.filterwarnings("ignore")

# short interest 데이터 시작에 맞춰 OHLCV도 여유를 두고(신호 전 트레일링 지표용) 앞당겨 받는다
US_START = "2017-01-01"
US_END = "2024-12-31"
STOP_GRID = [0.05, 0.075, 0.10]
RR_GRID = [1.0, 2.0, 3.0, 4.0]
DAYS_TO_COVER_MIN = 4.0
CHANGE_PCT_MIN = 20.0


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
    regime.to_csv("short_interest_regime.csv")

    si = pd.read_parquet("short_interest_all.parquet")
    si["publicationDate"] = pd.to_datetime(si["publicationDate"])
    si = si.sort_values(["symbolCode", "settlementDate"])

    trigger_map = {}
    for sym, g in si[si["symbolCode"].isin(uni.keys())].groupby("symbolCode"):
        triggers = sis.squeeze_trigger_dates(g, days_to_cover_min=DAYS_TO_COVER_MIN,
                                             change_pct_min=CHANGE_PCT_MIN)
        if triggers:
            trigger_map[sym] = triggers
    print(f"공매도 스퀴즈 트리거 보유 종목: {len(trigger_map)}/{len(uni)}", flush=True)
    n_total = sum(len(v) for v in trigger_map.values())
    print(f"총 트리거 수: {n_total}건", flush=True)

    results: dict[tuple, dict] = {}
    for stop_pct in STOP_GRID:
        signals = {s: sis.short_squeeze_signal(df, trigger_map.get(s, []), stop_pct=stop_pct)
                  for s, df in uni.items()}
        for rr in RR_GRID:
            t0 = time.time()
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("SHORT_SQUEEZE", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"SHORT_SQUEEZE stop={stop_pct} rr={rr}: n_trades={len(trades)} "
                 f"({time.time()-t0:.1f}s)", flush=True)
            with open("short_interest_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    dv_panel = pd.DataFrame({s: ind.dollar_volume_ma(df, period=20) for s, df in uni.items()}).sort_index()
    dv_panel.to_pickle("short_interest_dollar_vol_panel.pkl")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
