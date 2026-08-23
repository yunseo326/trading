"""
build_rerank_screened_cadence.py — 2026-08-14, 사용자 지시 "재랭킹 방식으로도
비교해줘"(§64 후속). §64에서 S23/S24/QUALITY/PBR_FSCORE/VALUE_MOMENTUM/
PBR_FSCORE_VALUE_MOMENTUM 6개 바스켓 전략에 "선택 후 필터링"(전체 유니버스
기준으로 top_pct/bottom_pct/threshold를 계산한 뒤, 그 결과에서 스크리닝 밖
종목만 제거) 방식을 썼다. 이번엔 **재랭킹**(스크리닝된 좁은 풀 안에서 다시
top_pct/bottom_pct를 계산) 방식으로 재실행해 비교한다.

**6개 중 4개만 재실행하면 되는 이유**(수학적으로 동치인 2개는 스킵):
- S24(week52_high_proximity_selections)와 QUALITY(fscore_quality_selections)는
  **threshold/band 기준 포함**(52주 고점 대비 -5~-10%, F스코어>=7) — "먼저
  전체에서 걸러내고 나중에 스크리닝 필터를 곱하는" 것과 "먼저 스크리닝 필터를
  곱하고 나중에 threshold를 거는" 것이 정확히 같은 집합을 만든다(교집합 연산은
  순서 무관). 재실행해도 §64와 같은 결과가 나올 뿐이라 스킵.
- S23(momentum_12_1_selections)와 VALUE_MOMENTUM/PBR_FSCORE/
  PBR_FSCORE_VALUE_MOMENTUM(내부에 pbr_value_selections의 bottom_pct 랭킹이
  들어감)은 **top_pct/bottom_pct 기준 선택**이라 순서가 결과를 바꾼다 — n_pick도
  `len(그 시점 랭킹대상 유니버스) x pct`로 계산되므로, 전체(~500종목) 중 25%를
  뽑은 뒤 스크리닝으로 거르는 것과, 스크리닝된 ~40종목 안에서 다시 25%를
  뽑는 것은 서로 다른 종목·다른 개수를 만든다. 이 4개만 재랭킹판으로 다시
  돌린다.

momentum_12_1_selections/pbr_value_selections 원본(swing_screens.py/
fundamentals_strategy.py)은 건드리지 않고, 이 스크립트 안에 "그 시점 스크리닝
결과로 랭킹 대상 자체를 먼저 제한하는" sibling 버전을 새로 구현한다(원본
로직과 완전히 동일, 랭킹 전에 컬럼을 eligible_syms로 제한하는 한 줄만 다름).

CANONICAL=(0.075, 2.0), rotation/capacity(5/15)는 §64와 동일 조건으로 고정 —
스크리닝 "방식"(post-filter vs re-rank) 하나만 순수 비교.

산출물: rerank_screened_cadence.csv (append, 사용법:
  python build_rerank_screened_cadence.py <6month|monthly|weekly>)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import fundamentals_strategy as fst
import swing_screens as ss
import tournament as tour

TODAY = "2026-08-10"
TEST_START = "2010-01-01"
CANONICAL_STOP = 0.075
CANONICAL_RR = 2.0
ALL_CADENCES = {"6month": 126, "monthly": 21, "weekly": 5}
CAPACITIES = [5, 15]
ROTATION = {"S23": "time", "VALUE_MOMENTUM": "mktcap_desc",
           "PBR_FSCORE": "mktcap_desc", "PBR_FSCORE_VALUE_MOMENTUM": "mktcap_desc"}
VALUE_BOTTOM_PCT = 0.30
QUALITY_MIN_SCORE = 7.0
MOMENTUM_TOP_PCT = 0.30  # VALUE_MOMENTUM/PBR_FSCORE_VALUE_MOMENTUM의 모멘텀 축
S23_TOP_PCT = 0.25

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


def eligible_symbols_at(eligible: pd.DataFrame, d: pd.Timestamp) -> pd.Index:
    if d not in eligible.index:
        pos = eligible.index.searchsorted(d)
        if pos == 0:
            return pd.Index([])
        d = eligible.index[pos - 1]
    row = eligible.loc[d]
    return row[row].index


def momentum_12_1_selections_reranked(panel, eligible, top_pct=0.25, freq="M"):
    """swing_screens.momentum_12_1_selections과 동일 로직, 랭킹 직전에
    그 시점 스크리닝 결과로 후보 컬럼을 먼저 제한(재랭킹)."""
    formation = ss.formation_return_12_1(panel)
    dates = ss.rebalance_dates(panel.index, freq)
    out = {}
    for d in dates:
        if d not in formation.index:
            continue
        elig_syms = eligible_symbols_at(eligible, d)
        cols = [c for c in elig_syms if c in formation.columns]
        if not cols:
            continue
        row = formation.loc[d, cols].dropna()
        if row.empty:
            continue
        n_pick = max(1, int(np.ceil(len(row) * top_pct)))
        out[d] = row.nlargest(n_pick).index.tolist()
    return out


def pbr_value_selections_reranked(pbr_panel, eligible, bottom_pct=0.30, freq="M", min_universe=20):
    """fundamentals_strategy.pbr_value_selections과 동일 로직, 재랭킹 버전."""
    dates = ss.rebalance_dates(pbr_panel.index, freq)
    out = {}
    for d in dates:
        if d not in pbr_panel.index:
            continue
        elig_syms = eligible_symbols_at(eligible, d)
        cols = [c for c in elig_syms if c in pbr_panel.columns]
        if not cols:
            continue
        row = pbr_panel.loc[d, cols].dropna()
        row = row[row > 0]
        if len(row) < min_universe:
            continue
        n_pick = max(1, int(np.ceil(len(row) * bottom_pct)))
        out[d] = row.nsmallest(n_pick).index.tolist()
    return out


OUT_CSV = "rerank_screened_cadence.csv"


def run_grid(name, uni, screened_sel, master_dates, close_lookup, costs, existing, rows,
            cadence_name, INITIAL_CAPITAL, RISK_PCT):
    if not screened_sel:
        print(f"{cadence_name}/{name}: 재랭킹 후 선택 없음, 스킵", flush=True)
        return
    trades, _ = ss.backtest_periodic_selection(uni, screened_sel, market="US", weight_scheme="equal",
                                                stop_pct=CANONICAL_STOP, rr=CANONICAL_RR)
    trades = [t for t in trades if t.entry_date >= pd.Timestamp(TEST_START)]
    print(f"{name}: 트레이드 {len(trades)}건", flush=True)

    candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
    if not candidates_by_day:
        print(f"{cadence_name}/{name}: 후보 없음", flush=True)
        return
    rot_key = ROTATION[name]
    for cap in CAPACITIES:
        r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                         "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
        if r is None:
            print(f"{cadence_name}/{name}/cap{cap}: 시뮬레이션 결과 없음", flush=True)
            continue
        rows.append({"cadence": cadence_name, "strategy": name, "capacity": cap, "rotation": rot_key,
                    "cagr": r["cagr"], "mdd": r["mdd"], "n_trades": r["n_trades"], "win_rate": r["win_rate"]})
        print(f"{cadence_name}/{name}/cap{cap}: CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%} n={r['n_trades']}", flush=True)
        combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        combined.to_csv(OUT_CSV, index=False)


def main(cadence_name: str):
    step = ALL_CADENCES[cadence_name]
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)
    costs = dt.MARKET_COSTS["US"]
    existing = pd.read_csv(OUT_CSV) if Path(OUT_CSV).exists() else pd.DataFrame()
    rows = []

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True)
    trading_days = us500.index[us500.index >= pd.Timestamp(TEST_START)]
    print(f"\n=== {cadence_name}({step}거래일) 전체16년 재스크리닝 준비 ===", flush=True)
    epochs = build_epochs(trading_days, step)
    union_symbols, epoch_universes = build_eligibility(epochs, candidate_data)

    # --- S23 (S&P500 유니버스) ---
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni_sp = dt.fetch_universe(syms, start="2006-09-01", end=TODAY, use_cache=True)
    all_dates_sp = sorted(set().union(*(df.index for df in uni_sp.values())))
    eligible_sp = pd.DataFrame(False, index=pd.DatetimeIndex(all_dates_sp), columns=sorted(union_symbols))
    for start, end, esyms in epoch_universes:
        mask_dates = eligible_sp.index[(eligible_sp.index >= start) & (eligible_sp.index <= end)]
        cols = [s for s in esyms if s in eligible_sp.columns]
        eligible_sp.loc[mask_dates, cols] = True

    close_cache_sp = {s: df["close"] for s, df in uni_sp.items()}
    def close_lookup_sp(sym, date):
        s = close_cache_sp.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = us500.index

    panel_sp = dt.close_panel(uni_sp)
    sel23_rerank = momentum_12_1_selections_reranked(panel_sp, eligible_sp, top_pct=S23_TOP_PCT, freq="M")
    n_after = sum(len(v) for v in sel23_rerank.values())
    print(f"S23(재랭킹): 리밸런싱 선택 {n_after}건", flush=True)
    run_grid("S23", uni_sp, sel23_rerank, master_dates, close_lookup_sp, costs, existing, rows,
             cadence_name, INITIAL_CAPITAL, RISK_PCT)

    # --- 펀더멘털 3개 (fundamentals_snapshots 유니버스) ---
    with open("fundamentals_snapshots.pkl", "rb") as f:
        snapshots = pickle.load(f)
    uni_f = dt.fetch_universe(list(snapshots.keys()), start="2006-09-01", end=TODAY, use_cache=True)
    all_dates_f = sorted(set().union(*(df.index for df in uni_f.values())))
    eligible_f = pd.DataFrame(False, index=pd.DatetimeIndex(all_dates_f), columns=sorted(union_symbols))
    for start, end, esyms in epoch_universes:
        mask_dates = eligible_f.index[(eligible_f.index >= start) & (eligible_f.index <= end)]
        cols = [s for s in esyms if s in eligible_f.columns]
        eligible_f.loc[mask_dates, cols] = True

    close_cache_f = {s: df["close"] for s, df in uni_f.items()}
    def close_lookup_f(sym, date):
        s = close_cache_f.get(sym)
        return np.nan if s is None else s.get(date, np.nan)

    price_panel = dt.close_panel(uni_f)
    pbr_panel, fscore_panel = fst.build_panels(snapshots, price_panel)
    value_sel_rerank = pbr_value_selections_reranked(pbr_panel, eligible_f, bottom_pct=VALUE_BOTTOM_PCT, freq="M")
    momentum_sel_rerank = momentum_12_1_selections_reranked(price_panel, eligible_f, top_pct=MOMENTUM_TOP_PCT, freq="M")
    quality_sel = fst.fscore_quality_selections(fscore_panel, min_score=QUALITY_MIN_SCORE, freq="M")

    strategies = {
        "VALUE_MOMENTUM": fst.intersect_selections(value_sel_rerank, momentum_sel_rerank),
        "PBR_FSCORE": fst.intersect_selections(value_sel_rerank, quality_sel),
        "PBR_FSCORE_VALUE_MOMENTUM": fst.intersect_selections(value_sel_rerank, quality_sel, momentum_sel_rerank),
    }
    for name, sel in strategies.items():
        n_after = sum(len(v) for v in sel.values())
        print(f"{name}(재랭킹): 리밸런싱 선택 {n_after}건", flush=True)
        run_grid(name, uni_f, sel, master_dates, close_lookup_f, costs, existing, rows,
                 cadence_name, INITIAL_CAPITAL, RISK_PCT)

    print(f"\n=== {cadence_name} 완료 ===", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ALL_CADENCES:
        print(f"사용법: python {sys.argv[0]} <6month|monthly|weekly>")
        sys.exit(1)
    main(sys.argv[1])
