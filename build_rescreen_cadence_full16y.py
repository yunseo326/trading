"""
build_rescreen_cadence_full16y.py — 2026-08-11, 사용자 지시 "전체 16년을
기준으로 일간, 주간, 월간을 재스크리닝 해서 전체 맥락을 아티팩트에 최신화해줘".

build_rescreen_cadence_comparison.py(최근 1년 스코프)와 동일한 로직이지만
TEST_START를 전체 백테스트 기간 시작(2010-01-01, `honest_walkforward` 등
기존 전체기간 분석과 동일 기준)으로 넓혀 일간/주간/월간 재스크리닝을 16년
전체에 적용한다. 6개월 주기는 이미 §43(`honest_walkforward_summary.csv`)에
전체기간 기준으로 존재하므로 여기서는 반복하지 않는다(daily/weekly/monthly만).

**컴퓨터 발열 우려 지속 고려**: 전체기간 daily 재스크리닝은 ~4100회 screen
호출이 필요해(추정 3.9시간) 최근 1년판(약 14분)보다 훨씬 크다 — 한 번에 1개
주기만 실행 + 완료 시마다 CSV에 append하는 동일 패턴을 유지해, 중간에 세션이
끊겨도 이미 완료된 주기 결과는 보존된다. 비용이 작은 monthly -> weekly -> daily
순으로 실행해 파이프라인을 먼저 검증한다.

산출물: rescreen_cadence_full16y.csv (append, 사용법:
  python build_rescreen_cadence_full16y.py <daily|weekly|monthly>)
"""
from __future__ import annotations

import dataclasses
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
TOP6 = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
       "S3_darvas_box", "S17_fibonacci_retracement_bounce", "S14_adx_trend_breakout"]
ALL_CADENCES = {"daily": 1, "weekly": 5, "monthly": 21}

ROT_LABEL_TO_KEY = {
    "시가총액(큰 종목 방출)": "mktcap_desc", "시가총액(작은 종목 방출)": "mktcap_asc",
    "손익비(최악 R배수 방출)": "pnl", "수익률(최악 %수익률 방출)": "return",
    "시간(최오래보유 방출)": "time", "변수의 극단값(진입신호 최약 방출)": "extreme",
}
MC_PANEL_US = pd.read_pickle("new_strategies_market_cap_panel.pkl")

# 원인 파악(2026-08-11 daily 크래시): screen_surge_universe()는 매 호출마다
# end=screen_end(에폭마다 달라짐)로 벤치마크(US500)를 dt.fetch_ohlcv에 넘기는데,
# 그 캐시 키가 {symbol}_{start}_{end}라 end가 매번 다르면 캐시가 매번 미스 -> 매
# 에폭(daily=4174회)마다 야후파이낸스에 실제 네트워크 호출이 나갔다. 장시간 반복
# 호출 끝에 SSL EOF 에러로 프로세스가 죽음. 벤치마크는 어차피 전체기간 한 번만
# 받아서 메모리에서 슬라이스하면 되므로(정확히 `universe=` 인자가 후보 종목에
# 이미 적용 중인 패턴과 동일), dt.fetch_ohlcv를 이 프로세스 안에서만 메모이즈
# 래퍼로 교체해 실제 네트워크 호출을 심볼당 1회로 줄인다(data.py 자체는 다른
# 배치들이 공유하므로 건드리지 않음).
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


def winning_configs():
    summ = pd.read_csv("all_strategies_summary.csv")
    vmap = {(r.strategy, r.market): r.verdict for r in summ.itertuples()}
    krw = pd.read_json("artifact_build_all/unified_krw5m.json")
    krw["verdict"] = krw.apply(lambda r: vmap.get((r.strategy, r.market)), axis=1)
    surv = krw[krw["verdict"].astype(str).str.startswith("생존", na=False)].copy()
    surv["score"] = surv.cagr / surv.mdd.abs().clip(lower=0.01)
    best = surv.loc[surv.groupby(["strategy", "market"])["score"].idxmax()]
    return {(r.strategy, r.market): (int(r.capacity), r.rotation) for r in best.itertuples()}


def build_epochs(trading_days: pd.DatetimeIndex, step: int) -> list[tuple]:
    """test 구간을 step 거래일 단위로 잘라 (epoch_start, epoch_end) 리스트 반환."""
    epochs = []
    for i in range(0, len(trading_days), step):
        start = trading_days[i]
        end_i = min(i + step - 1, len(trading_days) - 1)
        end = trading_days[end_i]
        epochs.append((start, end))
    return epochs


def build_eligibility(epochs, candidate_data, print_prefix=""):
    """폴드마다 그 폴드 시작 전날까지의 정보로 재스크리닝 -> 신규진입 허용
    마스크 + "이탈일" 기록(직전 폴드엔 있었는데 이번 폴드엔 없는 종목 -> 이번
    폴드 시작일이 이탈일)."""
    union_symbols = set()
    epoch_universes = []
    prev_syms = None
    dropout_events = {}  # symbol -> [dropout_date, ...]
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
        if prev_syms is not None:
            for sym in prev_syms - syms:
                dropout_events.setdefault(sym, []).append(start)
        prev_syms = syms
        if (i + 1) % 200 == 0 or i == n - 1:
            print(f"{print_prefix}  재스크리닝 진행 {i+1}/{n}, 합집합 {len(union_symbols)}종목", flush=True)
    return union_symbols, epoch_universes, dropout_events


def apply_eligibility_mask(signals, eligible):
    for sym, sig in signals.items():
        if sym not in eligible.columns:
            sig["entry"] = 0
            continue
        elig_col = eligible[sym].reindex(sig.index).fillna(False)
        sig["entry"] = sig["entry"].where(elig_col, 0)


def truncate_on_dropout(trades, dropout_events, close_lookup, costs):
    """자연청산 전에 종목이 이탈하면 이탈일 종가로 강제청산."""
    out = []
    for t in trades:
        events = dropout_events.get(t.symbol, [])
        future_dropouts = [d for d in events if t.entry_date < d < t.exit_date]
        if not future_dropouts:
            out.append(t)
            continue
        dropout_date = min(future_dropouts)
        px = close_lookup(t.symbol, dropout_date)
        if px is None or pd.isna(px):
            out.append(t)
            continue
        exit_fill = px * (1 - costs["slippage"])
        entry_cost = t.shares * t.entry_price * (1 + costs["commission"])
        sell_proceeds = t.shares * exit_fill * (1 - costs["commission"] - costs["sell_tax"])
        pnl = sell_proceeds - entry_cost
        stop_dist = t.entry_price - t.stop_level
        r_multiple = pnl / (t.shares * stop_dist) if stop_dist > 0 else np.nan
        out.append(dataclasses.replace(t, exit_date=dropout_date, exit_price=exit_fill,
                                       pnl=pnl, r_multiple=r_multiple, exit_reason="screen_dropout"))
    return out


OUT_CSV = "rescreen_cadence_full16y.csv"


def main(cadence_name: str):
    step = ALL_CADENCES[cadence_name]
    configs = winning_configs()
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

    print(f"\n=== {cadence_name}({step}거래일) 전체16년({TEST_START}~{TODAY}) 재스크리닝 준비 ===", flush=True)
    epochs = build_epochs(trading_days, step)
    print(f"{cadence_name}: {len(epochs)}개 재스크리닝 시점 예정", flush=True)
    union_symbols, epoch_universes, dropout_events = build_eligibility(epochs, candidate_data, print_prefix=cadence_name)
    union_universe = {s: candidate_data[s] for s in union_symbols if s in candidate_data}
    print(f"{cadence_name}: {len(epochs)}개 재스크리닝 시점, 합집합 {len(union_universe)}종목, "
         f"이탈이벤트 {sum(len(v) for v in dropout_events.values())}건", flush=True)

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

    for name in TOP6:
        cap, rot_label = configs[(name, "US")]
        rot_key = ROT_LABEL_TO_KEY[rot_label]
        rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in union_universe.items()}
        apply_eligibility_mask(signals, eligible)
        trades, _ = eng.backtest_portfolio(union_universe, signals, market="US", rr=rr, dynamic_slippage=True)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp(TEST_START)]

        for variant_name, variant_trades in [
            ("hold_to_exit", trades),
            ("force_sell_on_dropout", truncate_on_dropout(trades, dropout_events, close_lookup, costs)),
        ]:
            candidates_by_day = cgl.build_candidates_generic(variant_trades, natural_col="r_multiple")
            if not candidates_by_day:
                print(f"{cadence_name}/{name}/{variant_name}: 후보 없음", flush=True)
                continue
            r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                             "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
            if r is None:
                print(f"{cadence_name}/{name}/{variant_name}: 시뮬레이션 결과 없음", flush=True)
                continue
            rows.append({"cadence": cadence_name, "strategy": name, "variant": variant_name,
                        "cagr": r["cagr"], "mdd": r["mdd"], "n_trades": r["n_trades"],
                        "win_rate": r["win_rate"]})
            print(f"{cadence_name}/{name}/{variant_name}: CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%} n={r['n_trades']}", flush=True)
            combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
            combined.to_csv(OUT_CSV, index=False)

    print(f"\n=== {cadence_name}(전체16년) 완료 ===", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ALL_CADENCES:
        print(f"사용법: python {sys.argv[0]} <daily|weekly|monthly>")
        sys.exit(1)
    main(sys.argv[1])
