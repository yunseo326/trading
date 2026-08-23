"""
build_fundamentals_screened_cadence.py — 2026-08-13, §58 우선순위3(20:00 예약).
QUALITY/PBR_FSCORE/VALUE_MOMENTUM/PBR_FSCORE_VALUE_MOMENTUM은 run_fundamentals_strategies.py가
swing_screens.backtest_periodic_selection(월간 리밸런싱, fundamentals_selections.pkl의
intersect_selections 결과)로 도는 바스켓 전략 — build_s2324_screened_cadence.py와
완전히 동일한 패턴(리밸런싱일마다 뽑힌 선택종목을 그 시점 "활발한 40종목"
스크리닝으로 사후필터링)을 그대로 적용한다.

PBR_FSCORE/PBR_FSCORE_VALUE_MOMENTUM은 §58 우선순위1 정식 walk-forward에서
이미 "실패" 판정을 받았다(ALPHA_LOG §63) — 그래도 스크리닝 축은 독립 실험이라
PROGRESS.md §58 지시대로 4개 전부 진행하되, 결과 해석 시 이미 실패 판정된
전략이라는 점을 감안해야 함(ALPHA_LOG에 명시).

CANONICAL=(0.075, 2.0) 고정. rotation은 시가총액(큰 종목 방출)로 고정,
capacity(5/15)만 sweep. 섹터 제외(금융/부동산) 서브셋 유니버스 그대로 사용
(fundamentals_data.py 사유).

전체16년 지시가 있었지만 XBRL 데이터 가용성 한계로 펀더멘털 패널은 실질
2009~2010년 이후부터 채워짐(run_fundamentals_strategies.py 원본 docstring
참고) — 그대로 반영(인위적 단축 아님).

산출물: fundamentals_screened_cadence.csv (append, 사용법:
  python build_fundamentals_screened_cadence.py <6month|monthly|weekly>)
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
ROTATION = "mktcap_desc"
VALUE_BOTTOM_PCT = 0.30
QUALITY_MIN_SCORE = 7.0
MOMENTUM_TOP_PCT = 0.30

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


def filter_selections(selections, eligible):
    out = {}
    for d, syms in selections.items():
        if d not in eligible.index:
            pos = eligible.index.searchsorted(d)
            if pos == 0:
                continue
            row_date = eligible.index[pos - 1]
        else:
            row_date = d
        row = eligible.loc[row_date]
        kept = [s for s in syms if row.get(s, False)]
        if kept:
            out[d] = kept
    return out


OUT_CSV = "fundamentals_screened_cadence.csv"


def main(cadence_name: str):
    step = ALL_CADENCES[cadence_name]
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    with open("fundamentals_snapshots.pkl", "rb") as f:
        snapshots = pickle.load(f)

    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)

    uni = dt.fetch_universe(list(snapshots.keys()), start="2006-09-01", end=TODAY, use_cache=True)
    print(f"펀더멘털 유니버스: {len(uni)}/{len(snapshots)}종목", flush=True)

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

    price_panel = dt.close_panel(uni)
    pbr_panel, fscore_panel = fst.build_panels(snapshots, price_panel)
    value_sel = fst.pbr_value_selections(pbr_panel, bottom_pct=VALUE_BOTTOM_PCT, freq="M")
    quality_sel = fst.fscore_quality_selections(fscore_panel, min_score=QUALITY_MIN_SCORE, freq="M")
    momentum_sel = ss.momentum_12_1_selections(price_panel, top_pct=MOMENTUM_TOP_PCT, freq="M")

    strategies = {
        "QUALITY": quality_sel,
        "PBR_FSCORE": fst.intersect_selections(value_sel, quality_sel),
        "VALUE_MOMENTUM": fst.intersect_selections(value_sel, momentum_sel),
        "PBR_FSCORE_VALUE_MOMENTUM": fst.intersect_selections(value_sel, quality_sel, momentum_sel),
    }

    for name, sel in strategies.items():
        if not sel:
            print(f"{name}: 선정 결과 없음, 스킵", flush=True)
            continue
        screened_sel = filter_selections(sel, eligible)
        n_before = sum(len(v) for v in sel.values())
        n_after = sum(len(v) for v in screened_sel.values())
        print(f"{name}: 리밸런싱 선택 {n_before}건 -> 스크리닝 후 {n_after}건", flush=True)
        if not screened_sel:
            print(f"{name}: 스크리닝 후 선택 없음, 스킵", flush=True)
            continue
        trades, _ = ss.backtest_periodic_selection(uni, screened_sel, market="US", weight_scheme="equal",
                                                    stop_pct=CANONICAL_STOP, rr=CANONICAL_RR)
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
