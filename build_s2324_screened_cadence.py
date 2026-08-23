"""
build_s2324_screened_cadence.py — 2026-08-13, §58 우선순위3(20:00 예약).
S23(12-1모멘텀)/S24(52주 신고가 근접)은 swing_screens.backtest_periodic_selection
기반 바스켓 리밸런싱 전략이라 build_s2125_screened_cadence.py처럼 signals딕셔너리에
직접 entry마스크를 끼울 수 없다 — 대신 각 리밸런싱일(월간, S23/S24 자체 리밸런싱
주기는 그대로 유지)에 뽑힌 선택종목 리스트를 그 시점 "활발한 40종목" 스크리닝
결과로 사후필터링한다(build_s2125의 apply_eligibility_mask와 동일한 "스크리닝
밖이면 제외" 방식을 리스트 필터로 재구현).

주의: 여기서 6개월/월간/주간은 상위40종목 **재스크리닝** 주기이지, S23/S24
자체의 포트폴리오 리밸런싱 주기(월간 고정, momentum_12_1_selections/
week52_high_proximity_selections 원본 설정 그대로)가 아니다.

CANONICAL=(0.075, 2.0) 고정. rotation은 기존 497-유니버스 KRW5M 그리드에서
평균적으로 가장 좋았던 것으로 고정(S23=시간/최오래보유 방출, S24=시가총액 큰
종목 방출) — capacity(5/15)만 sweep.

전체16년(2010-01-01~TODAY) 기준.

산출물: s2324_screened_cadence.csv (append, 사용법:
  python build_s2324_screened_cadence.py <6month|monthly|weekly>)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import swing_screens as ss
import tournament as tour

TODAY = "2026-08-10"
TEST_START = "2010-01-01"
CANONICAL_STOP = 0.075
CANONICAL_RR = 2.0
ALL_CADENCES = {"6month": 126, "monthly": 21, "weekly": 5}
CAPACITIES = [5, 15]
ROTATION = {"S23": "time", "S24": "mktcap_desc"}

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
    """리밸런싱일 d에 뽑힌 종목 리스트에서, 그 시점 스크리닝 밖(비활발) 종목 제외."""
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


OUT_CSV = "s2324_screened_cadence.csv"


def main(cadence_name: str):
    step = ALL_CADENCES[cadence_name]
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)

    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start="2006-09-01", end=TODAY, use_cache=True)
    print(f"S&P500 유니버스: {len(uni)}/{len(syms)}종목", flush=True)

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

    panel = dt.close_panel(uni)
    sel23 = ss.momentum_12_1_selections(panel, top_pct=0.25, freq="M")
    sel24 = ss.week52_high_proximity_selections(uni, band_low_pct=0.05, band_high_pct=0.10, freq="M")

    for name, selections in [("S23", sel23), ("S24", sel24)]:
        screened_sel = filter_selections(selections, eligible)
        n_before = sum(len(v) for v in selections.values())
        n_after = sum(len(v) for v in screened_sel.values())
        print(f"{name}: 리밸런싱 선택 {n_before}건 -> 스크리닝 후 {n_after}건", flush=True)
        trades, _ = ss.backtest_periodic_selection(uni, screened_sel, market="US", weight_scheme="equal",
                                                    stop_pct=CANONICAL_STOP, rr=CANONICAL_RR)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp(TEST_START)]
        print(f"{name}: 트레이드 {len(trades)}건", flush=True)

        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        if not candidates_by_day:
            print(f"{cadence_name}/{name}: 후보 없음", flush=True)
            continue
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

    print(f"\n=== {cadence_name} 완료 ===", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ALL_CADENCES:
        print(f"사용법: python {sys.argv[0]} <6month|monthly|weekly>")
        sys.exit(1)
    main(sys.argv[1])
