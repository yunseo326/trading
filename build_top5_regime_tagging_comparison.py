"""
build_top5_regime_tagging_comparison.py — 2026-08-17, 사용자 지시 "이게
약세장일때 스크리닝 한건지 아니면 수익률 계산이 약세장일때를 기준으로 한건지
말해줘. 이 2개 사이에서 차이가 연평균 2%이내인지 여부도 알려줘"(항목3).

`top5_monthly_cadence_trades.pkl`(build_top5_rr_sweep_monthly_cadence.py 산출,
canonical RR의 filled_log)만 읽고 재백테스트 없이 계산한다. 각 트레이드를
두 가지 방식으로 레짐 태깅:
  - entry_date 기준(이 프로젝트 전역 관례, `yearly_regime_breakdown`과 동일)
  - screening_epoch_start 기준(그 트레이드를 적격시킨 월간 재스크리닝 시점)
전략별로 항목4~8이 실제 쓰는 레짐 필터를 적용해 두 태깅 방식의 연환산 수익률
(`eng.bootstrap_sizing_paths`, R-multiple 리샘플링 — capacity 재실행은 필터링이
동시보유 경쟁구조 자체를 바꿔버려 부적절, tournament.run_survivor_sizing_sweep이
이미 쓰는 기법 재사용)을 비교, ±2%p 기준 pass/fail 판정.

S17_fibonacci_retracement_bounce는 항목7에서 레짐 필터가 없어(전체 레짐) 이
비교 자체가 무의미 — N/A로 표시.

산출물: artifact_build_top5/top5_regime_tagging_comparison.json
"""
from __future__ import annotations

import dataclasses
import json
import pickle

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import tournament as tour

PKL = "top5_monthly_cadence_trades.pkl"
OUT_JSON = "artifact_build_top5/top5_regime_tagging_comparison.json"
TODAY = "2026-08-10"

# 전략별로 4~8번이 실제 쓰는 레짐 필터(None = 필터 없음 = 비교 자체가 무의미)
REGIME_FILTER = {
    "A1_volatility_breakout": {"bull", "sideways"},       # 항목4: 약세장 제외
    "S8_lw_volatility_breakout": {"bear"},                 # 항목5: 약세장만
    "S13_nr7_breakout": {"bull", "sideways"},              # 항목6: 강세+횡보
    "S17_fibonacci_retracement_bounce": None,               # 항목7: 전체 레짐
    "S3_darvas_box": {"bull", "sideways"},                  # 항목8: 강세+횡보
}


@dataclasses.dataclass
class _MiniTrade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    r_multiple: float


def tag_series(dates: pd.Series, label: pd.Series) -> list[str]:
    """searchsorted 폴백(`yearly_regime_breakdown._tag`와 동일 패턴)으로
    각 날짜를 레짐 라벨로 태깅."""
    idx = label.index
    out = []
    for d in dates:
        d = pd.Timestamp(d)
        if d in idx:
            out.append(label.loc[d])
            continue
        pos = idx.searchsorted(d)
        out.append(label.iloc[max(0, pos - 1)] if pos > 0 else np.nan)
    return out


def annualized_cagr(bucket_df: pd.DataFrame) -> tuple[float, int]:
    if bucket_df.empty:
        return float("nan"), 0
    bucket_df = bucket_df.sort_values("entry_date")
    trades = [_MiniTrade(row.entry_date, row.exit_date, row.r_multiple_realized)
             for row in bucket_df.itertuples()
             if pd.notna(row.r_multiple_realized)]
    if len(trades) < 2:
        return float("nan"), len(trades)
    res = eng.bootstrap_sizing_paths(trades, risk_pct=eng.DEFAULT_RISK_PCT, n_sims=1000)
    return res["cagr"], len(trades)


def main():
    with open(PKL, "rb") as f:
        results = pickle.load(f)

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True)
    regime = dt.classify_regime(us500, confirm_days=5)
    label = regime["trend_label"]

    out = []
    for name, regime_set in REGIME_FILTER.items():
        canonical_rr, _atr = tour.SURVIVOR_PARAMS[name]
        key = (name, canonical_rr)
        if key not in results:
            print(f"{name}: canonical RR({canonical_rr}) 콤보가 아직 없음 - 스킵", flush=True)
            continue
        log_df = results[key]["filled_log"]
        if log_df is None or log_df.empty:
            print(f"{name}: filled_log 없음 - 스킵", flush=True)
            continue

        log_df = log_df.copy()
        log_df["regime_entry"] = tag_series(log_df["entry_date"], label)
        log_df["regime_screen"] = tag_series(log_df["screening_epoch_start"], label)

        appendix = []
        for reg in ["bull", "sideways", "bear"]:
            for method, col in [("screening_epoch_start", "regime_screen"), ("entry_date", "regime_entry")]:
                bucket = log_df[log_df[col] == reg]
                cagr, n = annualized_cagr(bucket)
                appendix.append({"regime": reg, "tagging_method": method, "n_trades": n,
                                "annualized_return": cagr})

        if regime_set is None:
            out.append({
                "strategy": name, "regime_filter_used": "전체(필터없음)",
                "applicable": False, "note": "이 전략(항목7)은 레짐 필터가 없어 태깅 방식 비교가 무의미함",
                "appendix": appendix,
            })
            print(f"{name}: 레짐 필터 없음(항목7) - N/A", flush=True)
            continue

        bucket_screen = log_df[log_df["regime_screen"].isin(regime_set)]
        bucket_entry = log_df[log_df["regime_entry"].isin(regime_set)]
        cagr_screen, n_screen = annualized_cagr(bucket_screen)
        cagr_entry, n_entry = annualized_cagr(bucket_entry)
        diff_pp = abs(cagr_screen - cagr_entry) if pd.notna(cagr_screen) and pd.notna(cagr_entry) else float("nan")
        pass_2pct = bool(diff_pp < 0.02) if pd.notna(diff_pp) else None
        min_sample_ok_both = bool(n_screen >= eng.MIN_SAMPLE_OOS and n_entry >= eng.MIN_SAMPLE_OOS)

        out.append({
            "strategy": name, "regime_filter_used": "+".join(sorted(regime_set)),
            "applicable": True,
            "n_trades_screen_tag": n_screen, "n_trades_entry_tag": n_entry,
            "annualized_return_screen_tag": cagr_screen, "annualized_return_entry_tag": cagr_entry,
            "diff_pp": diff_pp, "pass_2pct_threshold": pass_2pct,
            "min_sample_ok_both": min_sample_ok_both,
            "appendix": appendix,
        })
        print(f"{name}: screen_tag CAGR={cagr_screen:+.2%}(n={n_screen}) vs "
             f"entry_tag CAGR={cagr_entry:+.2%}(n={n_entry}) diff={diff_pp:.2%} "
             f"pass_2%={pass_2pct}", flush=True)

    def clean(v):
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        return v

    def clean_row(row):
        return {k: (clean(v) if not isinstance(v, list) else
                    [{kk: clean(vv) for kk, vv in item.items()} for item in v])
               for k, v in row.items()}

    with open(OUT_JSON, "w") as f:
        json.dump([clean_row(r) for r in out], f, ensure_ascii=False, allow_nan=False)
    print(f"\nDONE: {len(out)} strategies -> {OUT_JSON}")


if __name__ == "__main__":
    main()
