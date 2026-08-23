"""
build_live_trade_journal.py — 2026-08-10, 사용자 지시 "상위 전략 6개를 기준으로
2026년 5월부터 어떻게 매매했어야했는지 알려줘. 그리고 지금 종목 스크리닝을
알려줘".

상위 6개(A1,S8,S13,S3,S17,S14 — 원금500만원 추천 점수 1~6위, 전부 screened
top-40 US 유니버스)를 각자의 승리 조합(capacity/rotation, 원금500만원 표와
동일)으로 **2026-08-10까지 데이터 확장**해 재시뮬레이션하고, 2026-05-01 이후
실제 매매(진입/청산/현재보유)를 추출한다. 재백테스트가 아니라 "이미 검증된
전략+승리조합을 최신 데이터로 계속 실행하면"이라는 라이브 연장.

**"지금 종목 스크리닝"**: `screen_surge_universe`를 screen_end=오늘로 다시 돌려
현재 top-40 후보 리스트도 별도로 뽑는다 — 2024-12-30에 고정 스크리닝된 표/추천
카드의 유니버스와는 다를 수 있음(그 사실 자체가 정보) — 참고용으로만 제공.

산출물: live_trade_journal.csv (2026-05-01 이후 매매), live_screening_top40.csv
(오늘 기준 재스크리닝 결과)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour

TODAY = "2026-08-10"
LIVE_START = "2026-05-01"

TOP6 = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
       "S3_darvas_box", "S17_fibonacci_retracement_bounce", "S14_adx_trend_breakout"]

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


ROT_LABEL_TO_KEY = {
    "시가총액(큰 종목 방출)": "mktcap_desc", "시가총액(작은 종목 방출)": "mktcap_asc",
    "손익비(최악 R배수 방출)": "pnl", "수익률(최악 %수익률 방출)": "return",
    "시간(최오래보유 방출)": "time", "변수의 극단값(진입신호 최약 방출)": "extreme",
}


def main():
    configs = winning_configs()
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    # --- 원본 스크리닝(2024-12-30 고정, 표/추천카드와 동일 유니버스) 그대로 쓰되
    #     데이터만 오늘까지 확장 ---
    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    ranked = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end="2024-12-30",
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    universe = {s: candidate_data[s] for s in ranked.index}
    print(f"고정 스크리닝(2024-12-30 기준) 유니버스: {len(universe)}종목, 데이터는 {TODAY}까지 확장", flush=True)

    close_cache = {s: df["close"] for s, df in universe.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    all_journal_rows = []
    for name in TOP6:
        cap, rot_label = configs[(name, "US")]
        rot_key = ROT_LABEL_TO_KEY[rot_label]
        rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in universe.items()}
        trades, _ = eng.backtest_portfolio(universe, signals, market="US", rr=rr, dynamic_slippage=True)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp("2010-01-01")]
        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                         "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
        if r is None:
            print(f"{name}: 시뮬레이션 결과 없음", flush=True)
            continue
        log = r["log"]
        recent = log[log["entry_date"] >= pd.Timestamp(LIVE_START)].copy()
        recent.insert(1, "rotation_label", rot_label)
        all_journal_rows.append(recent)
        n_open_now = len(log[(log["entry_date"] < pd.Timestamp(LIVE_START)) &
                             (log["exit_date"] >= pd.Timestamp(LIVE_START))])
        print(f"{name}: {LIVE_START} 이후 매매 {len(recent)}건 (그 이전에 열려서 이 기간 넘어온 것 {n_open_now}건 별도 확인 필요)", flush=True)

    if all_journal_rows:
        journal = pd.concat(all_journal_rows, ignore_index=True).sort_values("entry_date")
        journal.to_csv("live_trade_journal.csv", index=False)
        print(f"\n저장: live_trade_journal.csv ({len(journal)}건)", flush=True)
    else:
        print("\n2026-05-01 이후 매매 없음", flush=True)

    # --- 지금(오늘) 기준 재스크리닝 ---
    ranked_now = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end=TODAY,
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    ranked_now.to_csv("live_screening_top40.csv")
    overlap = set(ranked_now.index) & set(universe.keys())
    print(f"\n오늘({TODAY}) 기준 재스크리닝 top-40 저장: live_screening_top40.csv — "
         f"기존(2024-12-30) 유니버스와 겹치는 종목 {len(overlap)}/40", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
