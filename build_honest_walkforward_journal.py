"""
build_honest_walkforward_journal.py — 2026-08-10, 사용자 지시 "그럼 진짜
신뢰할 수 있는 방식으로 다시 계산해줘". 지금까지 표/추천카드/자본곡선의 CAGR·
MDD는 2024-12-30 시점 스냅샷 스크리닝을 과거~현재 전체에 고정해서 계산한
것이었다(§42-43 논의, 미래정보로 과거를 유리하게 고른 셈) — 이번엔 진짜
포인트인타임(그 시점까지의 정보만 사용) 방식으로 다시 계산한다.

**방법**: `walkforward.py`가 이미 검증 판정(생존/실패)에 쓰던 것과 동일한
6개월 롤링 재스크리닝(`_fold_universe`와 동일 원리, `tour.screen_surge_
universe`를 매 폴드 시작 전날까지의 데이터로만 재호출)을 쓰되, 이번엔 판정이
아니라 **연속된 하나의 자본곡선**을 만든다:
  1. 2010-01~2026-08을 6개월 폴드로 나눈다(wf.build_folds).
  2. 폴드마다 "그 폴드 시작 전날까지의 데이터로만" 상위 40종목을 다시 뽑는다
     (미래정보 없음).
  3. 어느 폴드에서든 한 번이라도 뽑힌 종목의 전체 후보군("합집합 유니버스")에
     대해 전략 신호를 계산하되, **그 종목이 실제로 뽑혔던 폴드 기간에만
     신규진입을 허용**하도록 마스킹한다(이미 열린 포지션은 다음 폴드에서 그
     종목이 빠지더라도 자연 청산까지 그대로 유지 — 실제 트레이더가 재스크리닝
     때문에 보유종목을 강제로 안 파는 것과 동일).
  4. 마스킹된 신호로 `engine.backtest_portfolio`를 전체기간 한 번에 돌려
     연속 트레이드를 얻는다(폴드마다 따로 안 돌림 — 포지션이 폴드 경계를
     자연스럽게 넘어가게).
  5. 기존에 확정된 capacity/rotation 조합(원금500만원 표와 동일 설정 — 이번엔
     조합 자체를 재탐색하지 않음, QUESTIONS.md 기록)으로 `capacity_grid_lib.
     simulate()`에 넣어 최종 CAGR/MDD를 낸다.

산출물: honest_walkforward_summary.csv (전략별 진짜 CAGR/MDD vs 기존 스냅샷값
비교), honest_walkforward_trades.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour
import walkforward as wf

TODAY = "2026-08-10"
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

    # 1) 폴드 경계(walkforward.py와 동일 규칙, 오늘까지 확장)
    folds = wf.build_folds("2007-01-01", "2010-01-01", end=TODAY)
    print(f"{len(folds)}개 폴드: {folds[0]['oos_start'].date()}..{folds[-1]['oos_end'].date()}", flush=True)

    # 2) 후보 풀(S&P500 전체, 이미 캐시됨) 한 번만 fetch
    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)

    # 3) 폴드마다 "그 폴드 시작 전날까지"만으로 재스크리닝 -> 신규진입 허용 마스크 구축
    union_symbols = set()
    fold_universes = []  # [(oos_start, oos_end, set(symbols)), ...]
    for fold in folds:
        screen_end = (fold["oos_start"] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        ranked = dt.screen_surge_universe(
            None, "US", start="2006-09-01", end=screen_end,
            lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
            min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
        syms = set(ranked.index)
        union_symbols |= syms
        fold_universes.append((fold["oos_start"], fold["oos_end"], syms))
        print(f"  폴드 {fold['oos_start'].date()}: screen_end={screen_end}, {len(syms)}종목 "
             f"(합집합 누적 {len(union_symbols)})", flush=True)

    union_universe = {s: candidate_data[s] for s in union_symbols if s in candidate_data}
    print(f"\n합집합 유니버스: {len(union_universe)}종목 (전체 기간 통틀어 한 번이라도 뽑힌 종목)", flush=True)

    # 4) 신규진입 허용 마스크(날짜 x 종목, True=그 폴드에 그 종목이 뽑혀있었음)
    all_dates = sorted(set().union(*(df.index for df in union_universe.values())))
    eligible = pd.DataFrame(False, index=pd.DatetimeIndex(all_dates), columns=sorted(union_universe.keys()))
    for oos_start, oos_end, syms in fold_universes:
        mask_dates = eligible.index[(eligible.index >= oos_start) & (eligible.index <= oos_end)]
        cols = [s for s in syms if s in eligible.columns]
        eligible.loc[mask_dates, cols] = True
    print(f"신규진입 허용 마스크 구축 완료: {eligible.shape}", flush=True)

    close_cache = {s: df["close"] for s, df in union_universe.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    summary_rows = []
    all_journal = []
    for name in TOP6:
        cap, rot_label = configs[(name, "US")]
        rot_key = ROT_LABEL_TO_KEY[rot_label]
        rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in union_universe.items()}
        # 신규진입 마스킹: eligible이 False인 (날짜,종목)의 entry를 0으로
        for sym, sig in signals.items():
            elig_col = eligible[sym].reindex(sig.index).fillna(False)
            sig["entry"] = sig["entry"].where(elig_col, 0)

        trades, _ = eng.backtest_portfolio(union_universe, signals, market="US", rr=rr, dynamic_slippage=True)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp("2010-01-01")]
        print(f"{name}: 포인트인타임 마스킹 후 트레이드 {len(trades)}건", flush=True)

        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        KRW_PER_USD = 1_380.0
        INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
        r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                         "r_multiple", "whole_share", costs, INITIAL_CAPITAL, 0.01, mc_lookup=mc_lookup)
        if r is None:
            print(f"{name}: 시뮬레이션 결과 없음", flush=True)
            continue
        summary_rows.append({
            "strategy": name, "capacity": cap, "rotation": rot_label,
            "honest_cagr": r["cagr"], "honest_mdd": r["mdd"], "honest_n_trades": r["n_trades"],
            "honest_win_rate": r["win_rate"],
        })
        r["log"]["strategy"] = name
        all_journal.append(r["log"])
        print(f"{name}: 진짜(포인트인타임) CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%} n={r['n_trades']}", flush=True)

    summary = pd.DataFrame(summary_rows)
    old = pd.read_json("artifact_build_all/unified_krw5m.json")
    old_best = old[old.strategy.isin(TOP6)].copy()
    old_best["score"] = old_best.cagr / old_best.mdd.abs().clip(lower=0.01)
    old_best = old_best.loc[old_best.groupby("strategy")["score"].idxmax()]
    merged = summary.merge(old_best[["strategy", "cagr", "mdd"]].rename(
        columns={"cagr": "snapshot_cagr", "mdd": "snapshot_mdd"}), on="strategy")
    merged.to_csv("honest_walkforward_summary.csv", index=False)
    pd.concat(all_journal, ignore_index=True).to_csv("honest_walkforward_trades.csv", index=False)

    print("\n=== 진짜(포인트인타임) vs 기존(스냅샷고정) 비교 ===", flush=True)
    print(merged[["strategy", "snapshot_cagr", "honest_cagr", "snapshot_mdd", "honest_mdd"]].to_string(index=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
