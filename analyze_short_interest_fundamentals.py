"""
analyze_short_interest_fundamentals.py — 2026-08-07. 공매도잔고 스퀴즈(SHORT_
SQUEEZE) + 펀더멘털 4전략(QUALITY/PBR_FSCORE/VALUE_MOMENTUM/PBR_FSCORE_VALUE_
MOMENTUM)의 walk-forward 그리드, 연도x레짐, 거래대금 3분위, 하루1거래 CAGR을
`analyze_new4_strategies.py`(2026-08-06)의 DataFrame 기반 파이프라인 그대로
재사용해 산출한다 — 새 로직 없음, 입력만 이 두 배치의 pkl로 교체.

**공매도잔고는 fold 구조가 다르다**: FINRA 데이터가 2017-12-29부터만 존재해
(short_interest_data.py 근거) walk-forward 폴드를 표준 FOLD_DATA_START=2007
대신 2017부터, 그것도 IS 윈도우가 짧아 30개가 아니라 훨씬 적은 폴드 수가
나온다 — MIN_FOLDS_FOR_VERDICT(5) 이상만 나오면 판정은 유효, 폴드 수 자체가
적은 것은 데이터 보존기간의 실제 한계(QUESTIONS.md 기록).
"""
from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd

import data as dt
import indicators as ind
import walkforward as wf
from analyze_new4_strategies import (
    trades_from_engine_grid, summarize_df, walkforward_grid_summary_df,
    yearly_regime_breakdown_df, dollar_volume_tercile_breakdown_df, build_tercile_map,
    trade_frequency_report, CANONICAL, RISK_PCT,
)

warnings.filterwarnings("ignore")

SI_FOLD_DATA_START = "2017-12-29"
SI_FOLD_FIRST_OOS = "2019-06-01"


def walkforward_grid_summary_short_window(strategy, grid_map, risk_pct, data_start, first_oos, end="2024-12-31"):
    """walkforward_grid_summary_df와 동일 로직, 폴드 구간만 짧은 데이터
    보존기간(공매도잔고)에 맞게 파라미터화."""
    import analyze_new4_strategies as a4
    orig = (a4.FOLD_DATA_START, a4.FOLD_FIRST_OOS)
    a4.FOLD_DATA_START, a4.FOLD_FIRST_OOS = data_start, first_oos
    try:
        return walkforward_grid_summary_df(strategy, grid_map, risk_pct)
    finally:
        a4.FOLD_DATA_START, a4.FOLD_FIRST_OOS = orig


def main():
    # ---------------- SHORT_SQUEEZE ----------------
    with open("short_interest_trades.pkl", "rb") as f:
        si_grid_raw = pickle.load(f)
    si_grid = trades_from_engine_grid(si_grid_raw, "SHORT_SQUEEZE")
    si_regime = pd.read_csv("short_interest_regime.csv", index_col=0, parse_dates=True)
    si_dv_panel = pd.read_pickle("short_interest_dollar_vol_panel.pkl")
    si_tercile_map = build_tercile_map(si_dv_panel)

    si_grid_summary = walkforward_grid_summary_short_window(
        "SHORT_SQUEEZE", si_grid, RISK_PCT, SI_FOLD_DATA_START, SI_FOLD_FIRST_OOS)
    si_canon = si_grid.get(CANONICAL)
    si_yearly = yearly_regime_breakdown_df("SHORT_SQUEEZE", si_canon, si_regime, RISK_PCT) if si_canon is not None and not si_canon.empty else pd.DataFrame()
    si_tercile = dollar_volume_tercile_breakdown_df("SHORT_SQUEEZE", si_canon, si_tercile_map, RISK_PCT) if si_canon is not None and not si_canon.empty else pd.DataFrame()
    si_freq = trade_frequency_report("SHORT_SQUEEZE", si_canon, RISK_PCT) if si_canon is not None and not si_canon.empty else []

    si_grid_summary.to_csv("short_interest_walkforward_grid.csv", index=False)
    si_yearly.to_csv("short_interest_yearly_regime.csv", index=False)
    si_tercile.to_csv("short_interest_dollar_vol_tercile.csv", index=False)
    pd.DataFrame(si_freq).to_csv("short_interest_trade_frequency_cagr.csv", index=False)

    print("=== SHORT_SQUEEZE walk-forward grid ===")
    print(si_grid_summary.to_string(index=False))

    # ---------------- fundamentals 4 strategies ----------------
    with open("fundamentals_trades.pkl", "rb") as f:
        fnd_grid_raw = pickle.load(f)
    strategy_names = sorted({k[0] for k in fnd_grid_raw})
    fnd_regime = pd.read_csv("fundamentals_regime.csv", index_col=0, parse_dates=True)

    with open("fundamentals_selections.pkl", "rb") as f:
        selections = pickle.load(f)
    with open("fundamentals_snapshots.pkl", "rb") as f:
        snapshots = pickle.load(f)
    uni = dt.fetch_universe(list(snapshots.keys()), start="2006-09-01", end="2024-12-31", use_cache=True)
    fnd_dv_panel = pd.DataFrame({s: ind.dollar_volume_ma(df, period=20) for s, df in uni.items()}).sort_index()
    fnd_tercile_map = build_tercile_map(fnd_dv_panel)

    grid_summaries, yearly_tables, tercile_tables, freq_rows = [], [], [], []
    for name in strategy_names:
        grid_map = trades_from_engine_grid(fnd_grid_raw, name)
        grid_summaries.append(walkforward_grid_summary_df(name, grid_map, RISK_PCT))
        canon = grid_map.get(CANONICAL)
        if canon is None or canon.empty:
            continue
        yearly_tables.append(yearly_regime_breakdown_df(name, canon, fnd_regime, RISK_PCT))
        tercile_tables.append(dollar_volume_tercile_breakdown_df(name, canon, fnd_tercile_map, RISK_PCT))
        freq_rows.extend(trade_frequency_report(name, canon, RISK_PCT))

    pd.concat(grid_summaries, ignore_index=True).to_csv("fundamentals_walkforward_grid.csv", index=False)
    pd.concat(yearly_tables, ignore_index=True).to_csv("fundamentals_yearly_regime.csv", index=False)
    pd.concat(tercile_tables, ignore_index=True).to_csv("fundamentals_dollar_vol_tercile.csv", index=False)
    pd.DataFrame(freq_rows).to_csv("fundamentals_trade_frequency_cagr.csv", index=False)

    print("\n=== 펀더멘털 4전략 walk-forward grid (canonical rows) ===")
    all_grid = pd.concat(grid_summaries, ignore_index=True)
    print(all_grid[(all_grid.stop_pct == CANONICAL[0]) & (all_grid.rr == CANONICAL[1])].to_string(index=False))
    print("\n=== 하루1거래 vs 모든거래 (canonical) ===")
    print(pd.DataFrame(freq_rows).to_string(index=False))


if __name__ == "__main__":
    main()
