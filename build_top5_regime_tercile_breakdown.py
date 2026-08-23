"""
build_top5_regime_tercile_breakdown.py — 2026-08-17, 사용자 지시 "상위전략
5개에 대해 실제로 사용하고 싶어" 항목4~8(전략별 레짐×시가총액 조건부 결과).

`top5_monthly_cadence_trades.pkl`(canonical RR의 filled_log)과
`new_strategies_market_cap_panel.pkl`만 읽고 재백테스트 없이 계산한다.
- 시가총액 3분위 태깅: `analyze_market_cap_tercile.py`와 동일 방법론(심볼별
  전체기간 평균 시총 `pd.qcut`).
- 레짐 태깅: 기본 entry_date 기준(이 프로젝트 전역 관례) — 단
  `top5_regime_tagging_comparison.json`(항목3 결과)에서 어떤 전략이 ±2%
  기준을 통과 못 했으면 그 전략만 caveat 플래그를 남긴다.
- `analyze_new_strategies.summarize()`는 `list[eng.Trade]`를 받는데
  filled_log는 DataFrame 행이라 타입이 안 맞아 DataFrame-native 버전
  (`summarize_df`)을 새로 작성(동일 필드: win_rate/avg_return_pct/
  expectancy_R/expected_return_pct_of_principal/min_sample_ok).

전략별 3x3(레짐x시총) 전체 교차표를 먼저 산출(투명성) + 사용자가 명시한 5개
헤드라인 슬라이스:
  - A1(항목4): 강세+횡보(약세 제외) ∩ 소형
  - S8(항목5): 약세 ∩ 전체(시총 무분류)
  - S13(항목6): 강세+횡보 ∩ 소형+중형
  - S17(항목7): 전체 레짐(무필터) ∩ 소형+중형
  - S3(항목8): 강세+횡보 ∩ 소형

산출물: artifact_build_top5/top5_regime_tercile_breakdown.json
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import tournament as tour
from build_top5_regime_tagging_comparison import _MiniTrade, tag_series

PKL = "top5_monthly_cadence_trades.pkl"
MC_PANEL_PATH = "new_strategies_market_cap_panel.pkl"
TAGGING_JSON = "artifact_build_top5/top5_regime_tagging_comparison.json"
OUT_JSON = "artifact_build_top5/top5_regime_tercile_breakdown.json"
TODAY = "2026-08-10"

TIERS = ["소형(하위1/3)", "중형(중위1/3)", "대형(상위1/3)"]

# (regime_filter | None=전체, tercile_filter | None=전체) — 사용자가 명시한 헤드라인 슬라이스
HEADLINE_SLICE = {
    "A1_volatility_breakout": (4, {"bull", "sideways"}, {"소형(하위1/3)"}),
    "S8_lw_volatility_breakout": (5, {"bear"}, None),
    "S13_nr7_breakout": (6, {"bull", "sideways"}, {"소형(하위1/3)", "중형(중위1/3)"}),
    "S17_fibonacci_retracement_bounce": (7, None, {"소형(하위1/3)", "중형(중위1/3)"}),
    "S3_darvas_box": (8, {"bull", "sideways"}, {"소형(하위1/3)"}),
}


def summarize_df(bucket: pd.DataFrame, risk_pct: float) -> dict:
    n = len(bucket)
    if n == 0:
        return {"n_trades": 0, "win_rate": np.nan, "avg_return_pct": np.nan,
                "expectancy_R": np.nan, "expected_return_pct_of_principal": np.nan,
                "min_sample_ok": False}
    win_rate = float((bucket["pnl"] > 0).mean())
    avg_return_pct = float(bucket["pnl_pct"].mean())
    expectancy_R = float(bucket["r_multiple_realized"].mean())
    return {
        "n_trades": n, "win_rate": win_rate, "avg_return_pct": avg_return_pct,
        "expectancy_R": expectancy_R,
        "expected_return_pct_of_principal": expectancy_R * risk_pct,
        "min_sample_ok": n >= eng.MIN_SAMPLE_OOS,
    }


def annualized_cagr(bucket_df: pd.DataFrame) -> float:
    if bucket_df.empty:
        return float("nan")
    bucket_df = bucket_df.sort_values("entry_date")
    trades = [_MiniTrade(row.entry_date, row.exit_date, row.r_multiple_realized)
             for row in bucket_df.itertuples() if pd.notna(row.r_multiple_realized)]
    if len(trades) < 2:
        return float("nan")
    res = eng.bootstrap_sizing_paths(trades, risk_pct=eng.DEFAULT_RISK_PCT, n_sims=1000)
    return res["cagr"]


def verdict_of(m: dict) -> str:
    if m["n_trades"] == 0 or pd.isna(m["expectancy_R"]):
        return "실패"
    if m["expectancy_R"] > 0:
        return "생존" if m["min_sample_ok"] else "참고용(표본부족)"
    return "실패"


def clean(v):
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return v


def main():
    with open(PKL, "rb") as f:
        results = pickle.load(f)
    mc_panel = pd.read_pickle(MC_PANEL_PATH)
    avg_mc = mc_panel.mean(axis=0, skipna=True).dropna()
    tercile_labels = pd.qcut(avg_mc, 3, labels=TIERS)
    sym_to_tercile = tercile_labels.to_dict()

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True)
    regime = dt.classify_regime(us500, confirm_days=5)
    label = regime["trend_label"]

    caveat_strategies = set()
    try:
        with open(TAGGING_JSON) as f:
            for row in json.load(f):
                if row.get("applicable") and row.get("pass_2pct_threshold") is False:
                    caveat_strategies.add(row["strategy"])
    except FileNotFoundError:
        print("경고: top5_regime_tagging_comparison.json 없음 - caveat 체크 스킵", flush=True)

    out = []
    for name, (item_no, regime_filter, tercile_filter) in HEADLINE_SLICE.items():
        canonical_rr, _atr = tour.SURVIVOR_PARAMS[name]
        key = (name, canonical_rr)
        if key not in results:
            print(f"{name}: canonical RR({canonical_rr}) 콤보 없음 - 스킵", flush=True)
            continue
        log_df = results[key]["filled_log"]
        if log_df is None or log_df.empty:
            print(f"{name}: filled_log 없음 - 스킵", flush=True)
            continue
        log_df = log_df.copy()
        log_df["regime_entry"] = tag_series(log_df["entry_date"], label)
        log_df["tercile"] = log_df["symbol"].map(sym_to_tercile)

        # --- 전체 3x3 교차표(+행/열 마진 + 총계) ---
        crosstab_rows = []
        for reg in ["bull", "sideways", "bear", None]:
            for tier in TIERS + [None]:
                bucket = log_df
                if reg is not None:
                    bucket = bucket[bucket["regime_entry"] == reg]
                if tier is not None:
                    bucket = bucket[bucket["tercile"] == tier]
                m = summarize_df(bucket, eng.DEFAULT_RISK_PCT)
                crosstab_rows.append({
                    "strategy": name, "answers_item": None, "is_full_crosstab_cell": True,
                    "regime_filter": reg or "전체", "tercile_filter": tier or "전체",
                    **m, "annualized_return_bootstrap": annualized_cagr(bucket),
                    "verdict": verdict_of(m),
                })
        out.extend(crosstab_rows)

        # --- 헤드라인 슬라이스(사용자 지정 항목4~8) ---
        bucket = log_df
        if regime_filter is not None:
            bucket = bucket[bucket["regime_entry"].isin(regime_filter)]
        if tercile_filter is not None:
            bucket = bucket[bucket["tercile"].isin(tercile_filter)]
        m = summarize_df(bucket, eng.DEFAULT_RISK_PCT)
        headline = {
            "strategy": name, "answers_item": item_no, "is_full_crosstab_cell": False,
            "regime_filter": "+".join(sorted(regime_filter)) if regime_filter else "전체",
            "tercile_filter": "+".join(sorted(tercile_filter)) if tercile_filter else "전체",
            **m, "annualized_return_bootstrap": annualized_cagr(bucket),
            "verdict": verdict_of(m),
            "regime_tagging_caveat": name in caveat_strategies,
        }
        out.append(headline)
        print(f"항목{item_no} {name}: n={m['n_trades']} win={m['win_rate']:.1%} "
             f"E[R]={m['expectancy_R']:+.3f} CAGR(bootstrap)={headline['annualized_return_bootstrap']:+.2%} "
             f"verdict={headline['verdict']}"
             f"{' [caveat: 태깅방식 2%초과]' if headline['regime_tagging_caveat'] else ''}", flush=True)

    with open(OUT_JSON, "w") as f:
        clean_rows = [{k: clean(v) for k, v in row.items()} for row in out]
        json.dump(clean_rows, f, ensure_ascii=False, allow_nan=False)
    print(f"\nDONE: {len(out)} rows -> {OUT_JSON}")


if __name__ == "__main__":
    main()
