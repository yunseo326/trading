"""
build_insider_short_screened_cadence.py — 2026-08-13, §58 우선순위3(20:00 예약).
INSIDER_CLUSTER/SHORT_SQUEEZE는 run_insider_cluster.py/run_short_interest.py가
eng.backtest_portfolio를 직접 호출하는 구조라 build_s2125_screened_cadence.py의
build_eligibility()+apply_eligibility_mask() 패턴을 그대로 끼워넣을 수 있다
(strat.SINGLE_NAME 딕셔너리 대신 insider_strategy.insider_cluster_signal/
short_interest_strategy.short_squeeze_signal을 신호 소스로 사용하는 점만 다름).

CANONICAL=(0.075, 2.0) 고정(스크리닝 효과만 순수 비교, §53/54 관례).
6개월/월간/주간 3주기 x capacity 5/15.

기간: 두 전략 모두 트리거 원본 데이터가 2024-12-31까지만 존재(insider_cluster_events.csv/
short_interest_all.parquet — run_insider_cluster.py/run_short_interest.py 원본도
이 때문에 US_END=2024-12-31을 씀). "전체16년(2010-2026)" 지시를 데이터가 허용하는
한도까지 적용 — INSIDER_CLUSTER는 2010-01-01~2024-12-31, SHORT_SQUEEZE는 공매도
잔고 보고 자체가 2017-12-29부터 시작이라 2017-12-29~2024-12-31로 조정
(QUESTIONS.md에 가정 기록).

산출물: insider_short_screened_cadence.csv (append, 사용법:
  python build_insider_short_screened_cadence.py <6month|monthly|weekly>)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import insider_strategy as ins
import short_interest_strategy as sis
import tournament as tour

TODAY = "2026-08-10"
CANONICAL_STOP = 0.075
CANONICAL_RR = 2.0
ALL_CADENCES = {"6month": 126, "monthly": 21, "weekly": 5}
CAPACITIES = [5, 15]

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


OUT_CSV = "insider_short_screened_cadence.csv"

STRATEGIES = {
    "INSIDER_CLUSTER": {
        "test_start": "2010-01-01", "test_end": "2024-12-31",
        "rotation": "mktcap_desc",
    },
    "SHORT_SQUEEZE": {
        "test_start": "2017-12-29", "test_end": "2024-12-31",
        "rotation": "mktcap_desc",
    },
}


def load_insider_signals():
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start="2006-09-01", end="2024-12-31", use_cache=True)
    events = pd.read_csv("insider_cluster_events.csv", parse_dates=["trigger_date"])
    events = events[events["n_distinct_insiders"] >= 2]
    trigger_map = events.groupby("ticker")["trigger_date"].apply(list).to_dict()
    matched = {s: df for s, df in uni.items() if s in trigger_map}
    signals = {s: ins.insider_cluster_signal(df, trigger_map.get(s, []), stop_pct=CANONICAL_STOP)
              for s, df in matched.items()}
    return matched, signals


def load_short_signals():
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start="2017-01-01", end="2024-12-31", use_cache=True)
    si = pd.read_parquet("short_interest_all.parquet")
    si["publicationDate"] = pd.to_datetime(si["publicationDate"])
    si = si.sort_values(["symbolCode", "settlementDate"])
    trigger_map = {}
    for sym, g in si[si["symbolCode"].isin(uni.keys())].groupby("symbolCode"):
        triggers = sis.squeeze_trigger_dates(g, days_to_cover_min=4.0, change_pct_min=20.0)
        if triggers:
            trigger_map[sym] = triggers
    matched = {s: df for s, df in uni.items() if s in trigger_map}
    signals = {s: sis.short_squeeze_signal(df, trigger_map.get(s, []), stop_pct=CANONICAL_STOP)
              for s, df in matched.items()}
    return matched, signals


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

    for name, cfg in STRATEGIES.items():
        test_start, test_end = cfg["test_start"], cfg["test_end"]
        idx = dt.fetch_ohlcv("US500", start="2007-01-01", end=test_end, use_cache=True)
        trading_days = idx.index[(idx.index >= pd.Timestamp(test_start)) & (idx.index <= pd.Timestamp(test_end))]
        epochs = build_epochs(trading_days, step)
        print(f"\n=== {name}/{cadence_name}({step}거래일): {len(epochs)}개 재스크리닝 시점 ===", flush=True)
        union_symbols, epoch_universes = build_eligibility(epochs, candidate_data)

        all_dates = sorted(set().union(*(d.index for d in candidate_data.values() if not d.empty)))
        eligible = pd.DataFrame(False, index=pd.DatetimeIndex(all_dates), columns=sorted(union_symbols))
        for start, end, syms in epoch_universes:
            mask_dates = eligible.index[(eligible.index >= start) & (eligible.index <= end)]
            cols = [s for s in syms if s in eligible.columns]
            eligible.loc[mask_dates, cols] = True

        matched, signals = load_insider_signals() if name == "INSIDER_CLUSTER" else load_short_signals()
        apply_eligibility_mask(signals, eligible)
        n_after = sum(int(s["entry"].sum()) for s in signals.values())
        print(f"{name}: 스크리닝 후 신호 {n_after}건 (유니버스 {len(matched)}종목)", flush=True)

        trades, _ = eng.backtest_portfolio(matched, signals, market="US", rr=CANONICAL_RR, dynamic_slippage=True)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp(test_start)]
        print(f"{name}: 트레이드 {len(trades)}건", flush=True)

        close_cache = {s: df["close"] for s, df in matched.items()}
        def close_lookup(sym, date, _c=close_cache):
            s = _c.get(sym)
            return np.nan if s is None else s.get(date, np.nan)
        master_dates = idx.index

        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        if not candidates_by_day:
            print(f"{cadence_name}/{name}: 후보 없음(스킵)", flush=True)
            continue
        rot_key = cfg["rotation"]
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
