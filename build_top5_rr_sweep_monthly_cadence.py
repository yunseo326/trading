"""
build_top5_rr_sweep_monthly_cadence.py — 2026-08-17, 사용자 지시 "상위전략
5개에 대해 실제로 사용하고 싶어 ... 월간 스크리닝이 좋은건 알겠는데 손익비
기반이나 수익률 기반 정보가 없어서 판단이 서지 않아"(항목2) + 이후 항목3~8의
선행조건(레짐×시가총액 결합 분석은 월간 40종목 스크리닝 트레이드 기준으로
하기로 사용자 확인).

`build_rescreen_cadence_full16y.py`(원본 불변, import만 재사용)의 월간
재스크리닝 파이프라인을 확장한다:
  1. 스크리닝 적격성(`build_eligibility`)은 RR/전략과 무관하므로 딱 한 번만
     구성 — 5전략×4RR=20콤보 전체가 재사용(계산량을 지배하는 부분을 1회로
     묶는 핵심 최적화).
  2. `cgl.simulate()`가 이미 반환하는 `log`(트레이드 단위 DataFrame)를 원본
     스크립트처럼 버리지 않고 보존 — `candidates_by_day`의 레코드(entry_price/
     stop_level 포함)와 (symbol, entry_date)로 조인해 stop_dist_pct/
     r_multiple_realized를 파생한다.
  3. entry_date로부터 그 트레이드를 적격시킨 재스크리닝 시점
     (screening_epoch_start)을 역산할 수 있게 epoch 시작일 배열을 같이
     저장 — Component 3(항목3, 스크리닝시점 vs 진입시점 레짐 태깅 비교)가
     이 pickle만 읽고 재백테스트 없이 계산할 수 있도록.
  4. canonical RR(SURVIVOR_PARAMS 값)에서만 force_sell_on_dropout 변형도
     같이 돌려 hold_to_exit이 여전히 우세한지 무결성 스팟체크(ALPHA_LOG §51
     결론 재확인, 전체 스윕은 하지 않음).

콤보(strategy, rr)별로 체크포인트 저장 — 세션이 끊겨도 재실행 시 완료된
콤보는 스킵.

산출물: top5_monthly_cadence_trades.pkl ({(strategy, rr): {...}}),
       artifact_build_top5/top5_rr_sweep_monthly.json (집계행)
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import build_rescreen_cadence_full16y as brc  # 원본은 안 건드림, import만
import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour

STRATEGIES5 = [
    "A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
    "S3_darvas_box", "S17_fibonacci_retracement_bounce",
]
RR_GRID = [1.0, 2.0, 3.0, 4.0]
TEST_START = brc.TEST_START
TODAY = brc.TODAY
OUT_PKL = "top5_monthly_cadence_trades.pkl"
OUT_JSON = "artifact_build_top5/top5_rr_sweep_monthly.json"


def clean_json(v):
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return v


def enrich_log(log_df, cand_lookup, epoch_starts):
    """capacity-제약 트레이드 log(DataFrame)에 entry_price/stop_level을
    candidates_by_day 레코드에서 조인 복원 -> stop_dist_pct/
    r_multiple_realized 파생 + screening_epoch_start 태깅."""
    if log_df is None or log_df.empty:
        return log_df
    log_df = log_df.copy()
    prices, stops = [], []
    for row in log_df.itertuples():
        rec = cand_lookup.get((row.symbol, pd.Timestamp(row.entry_date)))
        if rec is None:
            prices.append(np.nan)
            stops.append(np.nan)
        else:
            prices.append(rec["entry_price"])
            stops.append(rec["stop_level"])
    log_df["entry_price"] = prices
    log_df["stop_level"] = stops
    log_df["stop_dist_pct"] = (log_df["entry_price"] - log_df["stop_level"]) / log_df["entry_price"]
    log_df["r_multiple_realized"] = log_df["pnl_pct"] / log_df["stop_dist_pct"]

    idx = np.searchsorted(epoch_starts, log_df["entry_date"].values, side="right") - 1
    idx = np.clip(idx, 0, len(epoch_starts) - 1)
    log_df["screening_epoch_start"] = pd.DatetimeIndex(epoch_starts)[idx]
    return log_df


def save_checkpoint(results, rows):
    with open(OUT_PKL, "wb") as f:
        pickle.dump(results, f)
    with open(OUT_JSON, "w") as f:
        clean = [{k: clean_json(v) for k, v in row.items()} for row in rows]
        json.dump(clean, f, ensure_ascii=False, allow_nan=False)


def main():
    step = brc.ALL_CADENCES["monthly"]
    configs = brc.winning_configs()
    KRW_PER_USD = 1_380.0
    INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
    RISK_PCT = 0.01

    # tour.build_candidate_pool()은 US만 필요해도 KOSPI/KOSDAQ까지 항상 같이
    # 가져오다 FDR 레이트리밋(HTTP 429)에 걸린 적이 있어 US만 직접 구성.
    sp500 = dt.get_index_constituents("S&P500")
    us_pool = sorted(set(sp500))
    candidate_data = dt.fetch_universe(us_pool, "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True)
    trading_days = us500.index[us500.index >= pd.Timestamp(TEST_START)]
    costs = dt.MARKET_COSTS["US"]

    epochs = brc.build_epochs(trading_days, step)
    print(f"monthly: {len(epochs)}개 재스크리닝 시점 예정", flush=True)
    union_symbols, epoch_universes, dropout_events = brc.build_eligibility(
        epochs, candidate_data, print_prefix="monthly(top5 rr sweep)")
    union_universe = {s: candidate_data[s] for s in union_symbols if s in candidate_data}
    print(f"monthly: 합집합 {len(union_universe)}종목, "
         f"이탈이벤트 {sum(len(v) for v in dropout_events.values())}건", flush=True)
    epoch_starts = np.array([start for start, _end, _syms in epoch_universes])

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

    master_dates = us500.index

    results: dict = {}
    if Path(OUT_PKL).exists():
        with open(OUT_PKL, "rb") as f:
            results = pickle.load(f)
        print(f"기존 체크포인트 로드: {len(results)}개 콤보 완료됨", flush=True)
    rows = [v["_row"] for k, v in results.items() if isinstance(k, tuple) and len(k) == 2 and "_row" in v]

    for name in STRATEGIES5:
        cap, rot_label = configs[(name, "US")]
        rot_key = brc.ROT_LABEL_TO_KEY[rot_label]
        canonical_rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in union_universe.items()}
        brc.apply_eligibility_mask(signals, eligible)

        for rr in RR_GRID:
            key = (name, rr)
            if key in results:
                print(f"{name} rr={rr}: 이미 완료(스킵)", flush=True)
                continue
            t0 = time.time()
            raw_trades, _ = eng.backtest_portfolio(
                union_universe, signals, market="US", rr=rr, dynamic_slippage=True)
            raw_trades = [t for t in raw_trades if t.entry_date >= pd.Timestamp(TEST_START)]

            candidates_by_day = cgl.build_candidates_generic(raw_trades, natural_col="r_multiple")
            cand_lookup = {(rec["symbol"], rec["entry_date"]): rec
                          for recs in candidates_by_day.values() for rec in recs}
            if not candidates_by_day:
                print(f"{name} rr={rr}: 후보 없음(스킵)", flush=True)
                continue

            r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                             "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT,
                             mc_lookup=brc.mc_lookup)
            if r is None:
                print(f"{name} rr={rr}: 시뮬레이션 결과 없음(스킵)", flush=True)
                continue
            log_df = enrich_log(r["log"], cand_lookup, epoch_starts)

            r_raw = np.array([t.r_multiple for t in raw_trades])
            n_raw = len(raw_trades)
            expected_return_R_raw = float(r_raw.mean()) if n_raw else float("nan")
            win_rate_raw = float((r_raw > 0).mean()) if n_raw else float("nan")

            n_filled = r["n_trades"]
            min_sample_ok = n_filled >= eng.MIN_SAMPLE_OOS
            if r["cagr"] is not None and r["cagr"] > 0:
                verdict = "생존" if min_sample_ok else "참고용(표본부족)"
            else:
                verdict = "실패"

            row = {
                "strategy": name, "market": "US", "rr": rr, "cadence": "monthly",
                "variant": "hold_to_exit", "capacity": cap, "rotation": rot_key,
                "n_trades_raw": n_raw, "expected_return_R_raw": expected_return_R_raw,
                "win_rate_raw": win_rate_raw, "n_trades_filled": n_filled,
                "win_rate_filled": r["win_rate"], "cagr": r["cagr"], "mdd": r["mdd"],
                "min_sample_ok": min_sample_ok, "verdict": verdict,
            }
            results[key] = {
                "strategy": name, "rr": rr, "cadence": "monthly", "variant": "hold_to_exit",
                "capacity": cap, "rotation": rot_key,
                "raw_trades": raw_trades, "filled_log": log_df, "_row": row,
            }
            rows.append(row)
            save_checkpoint(results, rows)

            print(f"{name} rr={rr}: raw n={n_raw} E[R]_raw={expected_return_R_raw:+.3f} | "
                 f"filled n={n_filled} CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%} "
                 f"({time.time()-t0:.1f}s)", flush=True)

        # canonical RR 무결성 스팟체크: force_sell_on_dropout (전체 스윕 아님)
        spot_key = (name, canonical_rr, "force_sell_on_dropout")
        if (name, canonical_rr) in results and spot_key not in results:
            raw_trades_c, _ = eng.backtest_portfolio(
                union_universe, signals, market="US", rr=canonical_rr, dynamic_slippage=True)
            raw_trades_c = [t for t in raw_trades_c if t.entry_date >= pd.Timestamp(TEST_START)]
            fsod_trades = brc.truncate_on_dropout(raw_trades_c, dropout_events, close_lookup, costs)
            cbd = cgl.build_candidates_generic(fsod_trades, natural_col="r_multiple")
            r2 = cgl.simulate(name, cbd, close_lookup, master_dates, cap, rot_key,
                              "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT,
                              mc_lookup=brc.mc_lookup) if cbd else None
            if r2:
                hold_row = results[(name, canonical_rr)]["_row"]
                score_hold = hold_row["cagr"] / max(abs(hold_row["mdd"]), 0.01)
                score_fsod = r2["cagr"] / max(abs(r2["mdd"]), 0.01)
                verdict_note = "hold_to_exit 우세 확인" if score_hold > score_fsod else "!! 역전 발생 !!"
                print(f"[스팟체크] {name} canonical rr={canonical_rr}: "
                     f"hold_to_exit score={score_hold:.3f} vs "
                     f"force_sell_on_dropout score={score_fsod:.3f} ({verdict_note})", flush=True)
                results[spot_key] = {"cagr": r2["cagr"], "mdd": r2["mdd"], "n_trades": r2["n_trades"],
                                     "score_hold": score_hold, "score_fsod": score_fsod}
                save_checkpoint(results, rows)

    print(f"\nDONE: {len(rows)} aggregate rows -> {OUT_JSON}, "
         f"{len(results)} combos -> {OUT_PKL}")


if __name__ == "__main__":
    main()
