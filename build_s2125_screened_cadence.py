"""
build_s2125_screened_cadence.py — 2026-08-12, 사용자 지시 "s21,s22,s25,s26에
대해서 6개월간, 월간, 주간에 대해서 상위 40종목에 스크리닝을 하는것을 동일하게
백테스트해줘. 그리고 평균회귀나 되돌림전략에서 맞춤 청산 규칙을 실행해서
백테스트를 다시 진행해줘. 단 총 보유종목은 5개,15개로 진행해줘."

S21/S22/S25/S26(전부 RSI/MACD/ADX/IBS 기반 평균회귀·눌림목 계열)은 지금까지
S&P500 전체 497종목(스크리닝 없음)으로만 테스트됐다. 이번엔 상위 6개 전략
(A1/S8/S13/S3/S17/S14)에 썼던 것과 동일한 point-in-time "활발한 40종목"
재스크리닝 방식을 6개월/월간/주간 3개 주기로 적용한다(daily는 이번 요청에
없어 생략). capacity는 사용자 지시대로 5/15 두 값만(10 제외).

**맞춤 청산 규칙은 이미 strategies.py에 구현되어 있다** — S21/S22/S25/S26
전부 `sig["exit_signal"]`을 채워 반환한다(engine.py 2026-08-04, "RSI(2)+200SMA/
RSI+ADX+IBS는 이 프로젝트의 균일 ATR스탑/RR목표 모델과 안 맞는 자체 청산
규칙이 있다"). `eng.backtest_portfolio`는 signals에 `exit_signal` 컬럼이 있으면
자동으로 우선 적용하므로, 이 스크립트가 strat.SINGLE_NAME[name](df)의 반환값을
그대로 넘기기만 하면 별도 구현 없이 맞춤 청산이 자동 적용된다(entry 마스킹만
건드리고 exit_signal은 손대지 않음).

stop_pct/rr는 이 4개 전략의 기존 497-유니버스 결과와 동일하게 CANONICAL=(0.075,
2.0)를 그대로 사용(analyze_new_strategies.py 관례) — 스크리닝 효과만 순수하게
비교하기 위해 다른 축은 고정.

각 전략의 rotation은 기존 497-유니버스 KRW5M 그리드에서 점수(CAGR/|MDD|)가
가장 높았던 것으로 고정(S21/S22/S25=시가총액 큰 종목 방출, S26=수익률 최약
방출) — capacity만 5/15로 sweep.

전체16년(2010-01-01~TODAY) 기준. build_rescreen_cadence_full16y.py의 벤치마크
메모이즈 패치를 동일하게 적용(SSL 크래시 방지).

산출물: s2125_screened_cadence.csv (append, 사용법:
  python build_s2125_screened_cadence.py <6month|monthly|weekly>)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour

TODAY = "2026-08-10"
TEST_START = "2010-01-01"
TARGET4 = ["S21_rsi2_sma200_connors_exit", "S22_rsi_adx_ibs", "S25_macd_rsi_sma200", "S26_rsi14_sma200_dip"]
ROTATION = {
    "S21_rsi2_sma200_connors_exit": "mktcap_desc",
    "S22_rsi_adx_ibs": "mktcap_desc",
    "S25_macd_rsi_sma200": "mktcap_desc",
    "S26_rsi14_sma200_dip": "mktcap_desc" if False else "return",
}
CANONICAL_RR = 2.0
ALL_CADENCES = {"6month": 126, "monthly": 21, "weekly": 5}
CAPACITIES = [5, 15]

MC_PANEL_US = pd.read_pickle("new_strategies_market_cap_panel.pkl")

# build_rescreen_cadence_full16y.py에서 발견/수정한 벤치마크 캐시미스 SSL 크래시
# 예방 패치와 동일 — screen_surge_universe가 매 에폭 다른 end로 벤치마크를 다시
# fetch_ohlcv하는데 캐시키가 {symbol}_{start}_{end}라 매번 네트워크가 나간다.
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


OUT_CSV = "s2125_screened_cadence.csv"


def main(cadence_name: str):
    step = ALL_CADENCES[cadence_name]
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True)
    trading_days = us500.index[us500.index >= pd.Timestamp(TEST_START)]
    costs = dt.MARKET_COSTS["US"]

    existing = pd.read_csv(OUT_CSV) if Path(OUT_CSV).exists() else pd.DataFrame()
    rows = []

    print(f"\n=== {cadence_name}({step}거래일) 전체16년 재스크리닝 준비 ===", flush=True)
    epochs = build_epochs(trading_days, step)
    print(f"{cadence_name}: {len(epochs)}개 재스크리닝 시점 예정", flush=True)
    union_symbols, epoch_universes = build_eligibility(epochs, candidate_data)
    union_universe = {s: candidate_data[s] for s in union_symbols if s in candidate_data}
    print(f"{cadence_name}: 합집합 {len(union_universe)}종목", flush=True)

    all_dates = sorted(set().union(*(df.index for df in union_universe.values())))
    eligible = pd.DataFrame(False, index=pd.DatetimeIndex(all_dates), columns=sorted(union_universe.keys()))
    for start, end, syms in epoch_universes:
        mask_dates = eligible.index[(eligible.index >= start) & (eligible.index <= end)]
        cols = [s for s in syms if s in eligible.columns]
        eligible.loc[mask_dates, cols] = True

    close_cache = {s: df["close"] for s, df in union_universe.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True).index

    for name in TARGET4:
        fn = strat.SINGLE_NAME[name]
        signals = {sym: fn(df) for sym, df in union_universe.items()}
        has_exit_rule = any("exit_signal" in s.columns for s in signals.values())
        apply_eligibility_mask(signals, eligible)
        trades, _ = eng.backtest_portfolio(union_universe, signals, market="US", rr=CANONICAL_RR, dynamic_slippage=True)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp(TEST_START)]
        print(f"{name}: 트레이드 {len(trades)}건 (exit_signal 맞춤청산 적용={has_exit_rule})", flush=True)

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
