"""
build_full_vs_screened_comparison.py — 2026-08-10, 사용자 지시 "40개로 좁히지
않고 497개 전체에서 돌리면 어떻게 되는지 비교". 상위 6개 전략(A1,S8,S13,S3,
S17,S14 — 원래 top-40 surge-screened 유니버스)을 사전 스크리닝 없이 S&P500
전체(~497종목, S21-S27이 쓰는 것과 동일 유니버스)에서 그대로 돌려 비교한다.

canonical(스냅샷고정) 방식과 동일한 단순 비교를 위해 재스크리닝 없이(전체
유니버스라 애초에 "스크리닝"이라는 단계 자체가 없음 — 이게 이 실험의 핵심)
2010-01-01 이후 트레이드로 capacity_grid_lib.simulate()를 동일 capacity/
rotation 설정(원금500만원 표와 동일)으로 재실행.

산출물: full_vs_screened_comparison.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour

TOP6 = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
       "S3_darvas_box", "S17_fibonacci_retracement_bounce", "S14_adx_trend_breakout"]

ROT_LABEL_TO_KEY = {
    "시가총액(큰 종목 방출)": "mktcap_desc", "시가총액(작은 종목 방출)": "mktcap_asc",
    "손익비(최악 R배수 방출)": "pnl", "수익률(최악 %수익률 방출)": "return",
    "시간(최오래보유 방출)": "time", "변수의 극단값(진입신호 최약 방출)": "extreme",
}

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


def winning_configs():
    summ = pd.read_csv("all_strategies_summary.csv")
    vmap = {(r.strategy, r.market): r.verdict for r in summ.itertuples()}
    krw = pd.read_json("artifact_build_all/unified_krw5m.json")
    krw["verdict"] = krw.apply(lambda r: vmap.get((r.strategy, r.market)), axis=1)
    surv = krw[krw["verdict"].astype(str).str.startswith("생존", na=False)].copy()
    surv["score"] = surv.cagr / surv.mdd.abs().clip(lower=0.01)
    best = surv.loc[surv.groupby(["strategy", "market"])["score"].idxmax()]
    return {(r.strategy, r.market): (int(r.capacity), r.rotation) for r in best.itertuples()}


def main():
    configs = winning_configs()
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start="2006-09-01", end="2026-08-10", use_cache=True)
    print(f"전체 유니버스: {len(uni)}종목", flush=True)

    close_cache = {s: df["close"] for s, df in uni.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end="2026-08-10", use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    rows = []
    for name in TOP6:
        cap, rot_label = configs[(name, "US")]
        rot_key = ROT_LABEL_TO_KEY[rot_label]
        rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in uni.items()}
        trades, _ = eng.backtest_portfolio(uni, signals, market="US", rr=rr, dynamic_slippage=True)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp("2010-01-01")]
        print(f"{name}: 497종목 전체에서 트레이드 {len(trades)}건 (40종목 스크리닝판 대비 후보 폭 크게 증가)", flush=True)

        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                         "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
        if r is None:
            print(f"{name}: 시뮬레이션 결과 없음", flush=True)
            continue
        rows.append({"strategy": name, "capacity": cap, "rotation": rot_label,
                     "full_sp500_cagr": r["cagr"], "full_sp500_mdd": r["mdd"],
                     "full_sp500_n_trades": r["n_trades"], "full_sp500_win_rate": r["win_rate"]})
        print(f"{name}: 497종목 전체 CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%} n={r['n_trades']}", flush=True)
        pd.DataFrame(rows).to_csv("full_vs_screened_partial.csv", index=False)  # 중단 대비 즉시저장

    summary = pd.DataFrame(rows)
    honest = pd.read_csv("honest_walkforward_summary.csv")
    merged = summary.merge(honest[["strategy", "snapshot_cagr", "honest_cagr", "snapshot_mdd", "honest_mdd"]],
                           on="strategy")
    merged.to_csv("full_vs_screened_comparison.csv", index=False)

    print("\n=== 40종목 스크리닝 vs 497종목 전체 ===", flush=True)
    print(merged[["strategy", "honest_cagr", "full_sp500_cagr", "honest_mdd", "full_sp500_mdd"]].to_string(index=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
