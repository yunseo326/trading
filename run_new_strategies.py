"""
run_new_strategies.py — 2026-08-04 배치 실행: S21(RSI2+200SMA)/S22(RSI+ADX+IBS)/
S23(12-1 모멘텀)/S24(52주 신고가 근접) 4개 신규 전략을 S&P500 현재 구성종목
유니버스(생존편향 있음, data.get_index_constituents 경고 그대로 적용 —
QUESTIONS.md 기록)에서 stop%(5/7.5/10%) x RR(1/2/3/4) 그리드로 백테스트한다.

산출물: new_strategies_trades.pkl(그리드별 trades+equity), regime/dollar-volume
패널(연도별·레짐별·거래대금 3분위 사후분석용), extra_trades.pkl(가중방식/
리밸런싱주기/스크리닝폭 보조비교, 대표 설정 1개에서만). 무거운 그리드 계산은
여기서 한 번만 하고, 분석(승률/수익률/E[R]/연도별/레짐별/S&P500 무구분 vs
거래대금 3분위)은 analyze_new_strategies.py가 이 pickle을 읽어 수행한다 —
재계산 없이 재분석/재보고할 수 있게 분리.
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
import swing_screens as ss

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
    regime.to_csv("new_strategies_regime.csv")

    results: dict[tuple, dict] = {}

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            signals = {s: strat.rsi2_sma200_connors_exit(df, stop_pct=stop_pct) for s, df in uni.items()}
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr,
                                                max_hold_bars=5, dynamic_slippage=True)
            results[("S21", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S21 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open("new_strategies_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            signals = {s: strat.rsi_adx_ibs(df, stop_pct=stop_pct) for s, df in uni.items()}
            trades, eq = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
            results[("S22", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S22 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open("new_strategies_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    panel = dt.close_panel(uni)
    dv_panel = pd.DataFrame({s: ind.dollar_volume_ma(df, period=20) for s, df in uni.items()}).sort_index()
    dv_panel.to_pickle("new_strategies_dollar_vol_panel.pkl")

    sel23 = ss.momentum_12_1_selections(panel, top_pct=0.25, freq="M")
    sel24 = ss.week52_high_proximity_selections(uni, band_low_pct=0.05, band_high_pct=0.10, freq="M")
    with open("new_strategies_selections.pkl", "wb") as f:
        pickle.dump({"S23": sel23, "S24": sel24}, f)

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            trades, eq = ss.backtest_periodic_selection(uni, sel23, market="US", weight_scheme="equal",
                                                         stop_pct=stop_pct, rr=rr)
            results[("S23", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S23 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open("new_strategies_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    for stop_pct in STOP_GRID:
        for rr in RR_GRID:
            t0 = time.time()
            trades, eq = ss.backtest_periodic_selection(uni, sel24, market="US", weight_scheme="equal",
                                                         stop_pct=stop_pct, rr=rr)
            results[("S24", stop_pct, rr)] = {"trades": trades, "equity": eq}
            print(f"S24 stop={stop_pct} rr={rr}: n_trades={len(trades)} ({time.time()-t0:.1f}s)", flush=True)
            with open("new_strategies_trades.pkl", "wb") as f:
                pickle.dump(results, f)

    # Secondary comparison (weight scheme / rebalance freq / screen width) at ONE
    # representative stop/RR (7.5%/2:1) rather than a full cross-product with the
    # main grid — CLAUDE.md automode "합리적 기본값" scoping call, QUESTIONS.md 기록.
    extra = {}
    extra[("S23", "dollar_vol", "M", 0.25)] = ss.backtest_periodic_selection(
        uni, sel23, market="US", weight_scheme="dollar_vol", dollar_vol_panel=dv_panel,
        stop_pct=0.075, rr=2.0)
    sel23_q = ss.momentum_12_1_selections(panel, top_pct=0.25, freq="Q")
    extra[("S23", "equal", "Q", 0.25)] = ss.backtest_periodic_selection(
        uni, sel23_q, market="US", weight_scheme="equal", stop_pct=0.075, rr=2.0)
    sel23_30 = ss.momentum_12_1_selections(panel, top_pct=0.30, freq="M")
    extra[("S23", "equal", "M", 0.30)] = ss.backtest_periodic_selection(
        uni, sel23_30, market="US", weight_scheme="equal", stop_pct=0.075, rr=2.0)
    sel23_20 = ss.momentum_12_1_selections(panel, top_pct=0.20, freq="M")
    extra[("S23", "equal", "M", 0.20)] = ss.backtest_periodic_selection(
        uni, sel23_20, market="US", weight_scheme="equal", stop_pct=0.075, rr=2.0)

    extra[("S24", "dollar_vol", "M", "5-10")] = ss.backtest_periodic_selection(
        uni, sel24, market="US", weight_scheme="dollar_vol", dollar_vol_panel=dv_panel,
        stop_pct=0.075, rr=2.0)
    sel24_q = ss.week52_high_proximity_selections(uni, band_low_pct=0.05, band_high_pct=0.10, freq="Q")
    extra[("S24", "equal", "Q", "5-10")] = ss.backtest_periodic_selection(
        uni, sel24_q, market="US", weight_scheme="equal", stop_pct=0.075, rr=2.0)
    sel24_wide = ss.week52_high_proximity_selections(uni, band_low_pct=0.0, band_high_pct=0.10, freq="M")
    extra[("S24", "equal", "M", "0-10")] = ss.backtest_periodic_selection(
        uni, sel24_wide, market="US", weight_scheme="equal", stop_pct=0.075, rr=2.0)

    with open("new_strategies_extra_trades.pkl", "wb") as f:
        pickle.dump(extra, f)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
