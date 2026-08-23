"""
build_momentum_screened_cadence.py — 2026-08-13, §58 우선순위3(20:00 예약).
MOMENTUM_*(trend_template/cup_handle/vcp_surge/vcp_buildup)는 run_momentum_breakout.py의
build_raw_signals -> gate_signals -> apply_fixed_stop/adr_stop 파이프라인으로 만든
signals딕셔너리를 eng.backtest_portfolio에 직접 넘기는 구조라(entry/stop_price
컬럼 방식, strategies.py SINGLE_NAME과 동일 인터페이스) build_s2125의
apply_eligibility_mask를 그대로 끼워넣을 수 있다 — 별도 어댑터가 필요하다고
PROGRESS.md §58에 적었지만 실제로는 INSIDER_CLUSTER/SHORT_SQUEEZE와 같은 패턴.

각 전략의 stop_rule/sizing은 momentum_breakout_results.pkl에 저장된 stage1
config(우선순위2에서 재사용한 것과 동일)를 그대로 씀 — 손절/사이징 축은
건드리지 않고 스크리닝 축만 추가.

CANONICAL 대신 이 4개 전략 고유의 저장된 stop_rule/sizing 사용(다른 축 고정,
스크리닝 효과만 순수 비교). rotation은 우선순위2에서 확인한 각 전략 최고
조합(전부 시가총액 큰 종목 방출)로 고정, capacity(5/15)만 sweep.

전체16년(2010-01-01~TODAY) 기준.

산출물: momentum_screened_cadence.csv (append, 사용법:
  python build_momentum_screened_cadence.py <6month|monthly|weekly>)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import momentum_screens as ms
import run_momentum_breakout as rmb
import tournament as tour

TODAY = "2026-08-10"
TEST_START = "2010-01-01"
ALL_CADENCES = {"6month": 126, "monthly": 21, "weekly": 5}
CAPACITIES = [5, 15]
ROTATION = "mktcap_desc"

STRATEGIES = {
    "MOMENTUM_trend_template": "trend_template",
    "MOMENTUM_cup_handle": "cup_handle",
    "MOMENTUM_vcp_surge": "vcp_surge",
    "MOMENTUM_vcp_buildup": "vcp_buildup",
}

MC_PANEL_US = pd.read_pickle("new_strategies_market_cap_panel.pkl")

_orig_fetch_ohlcv = dt.fetch_ohlcv
_ohlcv_full_cache: dict[str, pd.DataFrame] = {}


def _memoized_fetch_ohlcv(symbol, start, end, use_cache=True):
    full = _ohlcv_full_cache.get(symbol)
    if full is None or full.index.min() > pd.Timestamp(start):
        full = _orig_fetch_ohlcv(symbol, start=min(start, "2006-09-01"), end=TODAY, use_cache=use_cache)
        _ohlcv_full_cache[symbol] = full
    return full.loc[:end]


dt.fetch_ohlcv = _memoized_fetch_ohlcv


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


def build_epochs(trading_days: pd.DatetimeIndex, step: int) -> list[tuple]:
    epochs = []
    for i in range(0, len(trading_days), step):
        start = trading_days[i]
        end_i = min(i + step - 1, len(trading_days) - 1)
        epochs.append((start, trading_days[end_i]))
    return epochs


def build_eligibility(epochs, candidate_data):
    union_symbols = set()
    epoch_universes = []
    n = len(epochs)
    for i, (start, end) in enumerate(epochs):
        screen_end = (start - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        ranked = dt.screen_surge_universe(
            None, "US", start="2006-09-01", end=screen_end,
            lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
            min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
        syms = set(ranked.index)
        union_symbols |= syms
        epoch_universes.append((start, end, syms))
        if (i + 1) % 200 == 0 or i == n - 1:
            print(f"  재스크리닝 진행 {i+1}/{n}, 합집합 {len(union_symbols)}종목", flush=True)
    return union_symbols, epoch_universes


def apply_eligibility_mask(signals, eligible):
    for sym, sig in signals.items():
        if sym not in eligible.columns:
            sig["entry"] = 0
            continue
        elig_col = eligible[sym].reindex(sig.index).fillna(False)
        sig["entry"] = sig["entry"].where(elig_col, 0)


OUT_CSV = "momentum_screened_cadence.csv"


def main(cadence_name: str):
    step = ALL_CADENCES[cadence_name]
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    with open("momentum_breakout_results.pkl", "rb") as f:
        mom = pickle.load(f)

    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)

    uni, index_df = rmb.load_universe()
    regime_mask = ms.regime_index_above_sma200(index_df)

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True)
    trading_days = us500.index[us500.index >= pd.Timestamp(TEST_START)]
    costs = dt.MARKET_COSTS["US"]

    existing = pd.read_csv(OUT_CSV) if Path(OUT_CSV).exists() else pd.DataFrame()
    rows = []

    print(f"\n=== {cadence_name}({step}거래일) 전체16년 재스크리닝 준비 ===", flush=True)
    epochs = build_epochs(trading_days, step)
    print(f"{cadence_name}: {len(epochs)}개 재스크리닝 시점 예정", flush=True)
    union_symbols, epoch_universes = build_eligibility(epochs, candidate_data)

    all_dates = sorted(set().union(*(df.index for df in uni.values())))
    eligible = pd.DataFrame(False, index=pd.DatetimeIndex(all_dates), columns=sorted(union_symbols))
    for start, end, syms in epoch_universes:
        mask_dates = eligible.index[(eligible.index >= start) & (eligible.index <= end)]
        cols = [s for s in syms if s in eligible.columns]
        eligible.loc[mask_dates, cols] = True

    close_cache = {s: df["close"] for s, df in uni.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = us500.index

    for name, screen in STRATEGIES.items():
        cfg = mom[("stage1", screen)]
        stop_rule, sizing = cfg["stop_rule"], cfg["sizing"]
        raw = rmb.build_raw_signals(uni, screen)
        gated = ms.gate_signals(raw, uni, regime_mask=regime_mask, liquidity_kwargs=rmb.LIQUIDITY_KWARGS)
        kind, params = stop_rule
        if kind == "fixed":
            sig = {s: ms.apply_fixed_stop(df, uni[s], **params) for s, df in gated.items()}
        else:
            sig = {s: ms.apply_adr_stop(df, uni[s], **params) for s, df in gated.items()}
        n_before = sum(int(s["entry"].sum()) for s in sig.values())
        apply_eligibility_mask(sig, eligible)
        n_after = sum(int(s["entry"].sum()) for s in sig.values())
        print(f"{name}: 신호 {n_before}건 -> 스크리닝 후 {n_after}건", flush=True)

        trades, _ = eng.backtest_portfolio(uni, sig, market="US", dynamic_slippage=True, **sizing)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp(TEST_START)]
        print(f"{name}: 트레이드 {len(trades)}건", flush=True)

        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        if not candidates_by_day:
            print(f"{cadence_name}/{name}: 후보 없음", flush=True)
            continue
        for cap in CAPACITIES:
            r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, ROTATION,
                             "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
            if r is None:
                print(f"{cadence_name}/{name}/cap{cap}: 시뮬레이션 결과 없음", flush=True)
                continue
            rows.append({"cadence": cadence_name, "strategy": name, "capacity": cap, "rotation": ROTATION,
                        "cagr": r["cagr"], "mdd": r["mdd"], "n_trades": r["n_trades"], "win_rate": r["win_rate"]})
            print(f"{cadence_name}/{name}/cap{cap}: CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%} n={r['n_trades']}", flush=True)
            combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
            combined.to_csv(OUT_CSV, index=False)

    print(f"\n=== {cadence_name} 완료 ===", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ALL_CADENCES:
        print(f"사용법: python {sys.argv[0]} <6month|monthly|weekly>")
        sys.exit(1)
    main(sys.argv[1])
