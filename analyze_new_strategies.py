"""
analyze_new_strategies.py — 2026-08-04 배치 분석: run_new_strategies.py가 저장한
pickle을 읽어 (1) walk-forward stop%xRR 그리드별 승률/수익률/E[R], (2) 연도별x
레짐(강세장/횡보장/전체) 분해, (3) 거래대금 3분위("시총구간" 근사) 사후분석 vs
S&P500 무구분(풀링) 베이스라인, (4) S23/S24 가중방식·리밸런싱주기·스크리닝폭
보조비교를 전부 CSV로 저장한다. 재계산 없음 — 순수 후처리.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd

import engine as eng
import walkforward as wf

warnings.filterwarnings("ignore")

US_END = "2024-12-31"
FOLD_DATA_START = "2007-01-01"
FOLD_FIRST_OOS = "2010-01-01"
MIN_TRADES = wf.MIN_TRADES_FOR_TEST          # 30, ALPHA_LOG.md §1 최소표본 방어선
MIN_FOLDS_FOR_VERDICT = wf.MIN_FOLDS_FOR_VERDICT   # 5
SURVIVAL_FOLD_FRACTION = wf.SURVIVAL_FOLD_FRACTION  # 0.70
CANONICAL = (0.075, 2.0)  # stop_pct, rr — used for yearly/regime/tercile breakdowns


def trade_return_pct(t: eng.Trade) -> float:
    """Literal per-trade % return on the capital committed to that position
    (pnl / cost basis) — the project's `r_multiple` is normalized by RISK
    (pnl/risk_dollars), not by position size, so it isn't itself a '%
    return'; this is the direct analog requested ('수익률')."""
    basis = t.shares * t.entry_price
    return t.pnl / basis if basis else np.nan


def trades_df(trades: list[eng.Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=["entry_date", "exit_date", "symbol", "pnl", "r_multiple",
                                     "return_pct", "win", "exit_reason"])
    rows = [{
        "entry_date": t.entry_date, "exit_date": t.exit_date, "symbol": t.symbol,
        "pnl": t.pnl, "r_multiple": t.r_multiple, "return_pct": trade_return_pct(t),
        "win": t.pnl > 0, "exit_reason": t.exit_reason,
    } for t in trades]
    return pd.DataFrame(rows)


def summarize(sub_trades: list[eng.Trade], equity: pd.Series | None, rr: float, risk_pct: float) -> dict:
    """win_rate / avg_return_pct / expectancy_R / expected_return_pct_of_principal
    for one bucket of trades, min-sample-gated exactly like ALPHA_LOG.md §0/§1."""
    n = len(sub_trades)
    if n == 0:
        return {"n_trades": 0, "win_rate": np.nan, "avg_return_pct": np.nan,
                "expectancy_R": np.nan, "expected_return_pct_of_principal": np.nan,
                "min_sample_ok": False}
    df = trades_df(sub_trades)
    win_rate = float(df["win"].mean())
    avg_return_pct = float(df["return_pct"].mean())
    expectancy_R = float(df["r_multiple"].mean())
    return {
        "n_trades": n, "win_rate": win_rate, "avg_return_pct": avg_return_pct,
        "expectancy_R": expectancy_R,
        "expected_return_pct_of_principal": expectancy_R * risk_pct,
        "min_sample_ok": n >= MIN_TRADES,
    }


def slice_by_date(trades: list[eng.Trade], start: pd.Timestamp, end: pd.Timestamp) -> list[eng.Trade]:
    return [t for t in trades if start <= t.entry_date <= end]


# --------------------------------------------------------------------------- #
# (1) walk-forward stop% x RR grid
# --------------------------------------------------------------------------- #

def walkforward_grid_summary(strategy: str, grid_results: dict, risk_pct: float) -> pd.DataFrame:
    folds = wf.build_folds(FOLD_DATA_START, FOLD_FIRST_OOS, end=US_END)
    rows = []
    for (strat_name, stop_pct, rr), payload in grid_results.items():
        if strat_name != strategy:
            continue
        trades = payload["trades"]
        fold_rows = []
        for fold in folds:
            is_trades = slice_by_date(trades, fold["is_start"], fold["is_end"])
            oos_trades = slice_by_date(trades, fold["oos_start"], fold["oos_end"])
            m_is = summarize(is_trades, None, rr, risk_pct)
            m_oos = summarize(oos_trades, None, rr, risk_pct)
            is_passed = m_is["n_trades"] >= MIN_TRADES and m_is["expectancy_R"] > 0 if m_is["n_trades"] else False
            oos_survived = m_oos["n_trades"] >= MIN_TRADES and (not np.isnan(m_oos["expectancy_R"])) and m_oos["expectancy_R"] > 0
            fold_rows.append({"oos_start": fold["oos_start"], "oos_end": fold["oos_end"],
                              "is_passed": is_passed, "oos_survived": oos_survived,
                              "oos_n_trades": m_oos["n_trades"], "oos_expectancy_R": m_oos["expectancy_R"],
                              "oos_win_rate": m_oos["win_rate"], "oos_avg_return_pct": m_oos["avg_return_pct"]})
        fold_df = pd.DataFrame(fold_rows)
        is_pass = fold_df[fold_df["is_passed"]]
        n_is_pass = len(is_pass)
        n_survive = int(is_pass["oos_survived"].sum()) if n_is_pass else 0
        frac = n_survive / n_is_pass if n_is_pass else np.nan
        fold_bar_met = (n_is_pass >= MIN_FOLDS_FOR_VERDICT and not np.isnan(frac)
                        and frac >= SURVIVAL_FOLD_FRACTION)
        survived_folds = is_pass[is_pass["oos_survived"]]
        n_oos_pooled = int(survived_folds["oos_n_trades"].sum()) if len(survived_folds) else 0
        if len(survived_folds) and n_oos_pooled > 0:
            pooled_er = float(np.average(survived_folds["oos_expectancy_R"], weights=survived_folds["oos_n_trades"]))
            pooled_wr = float(np.average(survived_folds["oos_win_rate"], weights=survived_folds["oos_n_trades"]))
            pooled_ret = float(np.average(survived_folds["oos_avg_return_pct"], weights=survived_folds["oos_n_trades"]))
        else:
            pooled_er = pooled_wr = pooled_ret = np.nan
        min_sample_ok = n_oos_pooled >= MIN_TRADES
        if not fold_bar_met:
            verdict = "실패"
        elif min_sample_ok:
            verdict = "생존"
        else:
            verdict = "참고용(표본부족)"

        full_metrics = summarize(trades, None, rr, risk_pct)

        rows.append({
            "strategy": strategy, "stop_pct": stop_pct, "rr": rr,
            "n_folds_total": len(fold_df), "n_folds_is_passed": n_is_pass,
            "n_folds_oos_survived": n_survive, "survival_fraction": frac,
            "n_oos_trades_pooled": n_oos_pooled,
            "oos_win_rate": pooled_wr, "oos_avg_return_pct": pooled_ret,
            "oos_expected_return_R": pooled_er,
            "oos_expected_return_pct_of_principal": pooled_er * risk_pct if not np.isnan(pooled_er) else np.nan,
            "min_sample_ok": min_sample_ok, "verdict": verdict,
            "full_period_n_trades": full_metrics["n_trades"],
            "full_period_win_rate": full_metrics["win_rate"],
            "full_period_avg_return_pct": full_metrics["avg_return_pct"],
            "full_period_expected_return_R": full_metrics["expectancy_R"],
        })
    return pd.DataFrame(rows).sort_values(["stop_pct", "rr"])


# --------------------------------------------------------------------------- #
# (2) yearly x regime breakdown, canonical config
# --------------------------------------------------------------------------- #

def yearly_regime_breakdown(strategy: str, trades: list[eng.Trade], regime: pd.DataFrame,
                            rr: float, risk_pct: float) -> pd.DataFrame:
    label = regime["trend_label"]
    rows = []
    if not trades:
        return pd.DataFrame(rows)
    years = sorted({t.entry_date.year for t in trades})
    for year in years:
        year_trades = [t for t in trades if t.entry_date.year == year]

        def _tag(t):
            d = t.entry_date
            if d in label.index:
                return label.loc[d]
            pos = label.index.searchsorted(d)
            return label.iloc[max(0, pos - 1)] if pos > 0 else np.nan

        for scope in ("all", "bull", "sideways", "bear"):
            if scope == "all":
                bucket = year_trades
            else:
                bucket = [t for t in year_trades if _tag(t) == scope]
            m = summarize(bucket, None, rr, risk_pct)
            rows.append({"strategy": strategy, "year": year, "regime": scope, **m})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# (3) dollar-volume tercile ("시총구간" 근사) vs 무구분 baseline
# --------------------------------------------------------------------------- #

def dollar_volume_tercile_breakdown(strategy: str, trades: list[eng.Trade],
                                    dv_panel: pd.DataFrame, rr: float, risk_pct: float) -> pd.DataFrame:
    avg_dv = dv_panel.mean(axis=0, skipna=True)
    valid = avg_dv.dropna()
    tercile_labels = pd.qcut(valid, 3, labels=["소형(하위1/3)", "중형(중위1/3)", "대형(상위1/3)"])
    sym_to_tercile = tercile_labels.to_dict()

    rows = []
    m_all = summarize(trades, None, rr, risk_pct)
    rows.append({"strategy": strategy, "segment": "S&P500 무구분(전체 풀링)", **m_all})
    for tier in ["소형(하위1/3)", "중형(중위1/3)", "대형(상위1/3)"]:
        bucket = [t for t in trades if sym_to_tercile.get(t.symbol) == tier]
        m = summarize(bucket, None, rr, risk_pct)
        rows.append({"strategy": strategy, "segment": f"거래대금 {tier}", **m})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    with open("new_strategies_trades.pkl", "rb") as f:
        grid_results = pickle.load(f)
    with open("new_strategies_extra_trades.pkl", "rb") as f:
        extra_results = pickle.load(f)
    regime = pd.read_csv("new_strategies_regime.csv", index_col=0, parse_dates=True)
    dv_panel = pd.read_pickle("new_strategies_dollar_vol_panel.pkl")

    grid_summaries = []
    yearly_tables = []
    tercile_tables = []

    for strategy in ["S21", "S22", "S23", "S24"]:
        risk_pct = eng.DEFAULT_RISK_PCT if strategy in ("S21", "S22") else 1.0  # S23/S24 use direct pct-of-position, not risk-based sizing
        grid_summaries.append(walkforward_grid_summary(strategy, grid_results, risk_pct))

        canon_key = (strategy, *CANONICAL)
        canon_trades = grid_results[canon_key]["trades"]
        yearly_tables.append(yearly_regime_breakdown(strategy, canon_trades, regime, CANONICAL[1], risk_pct))
        tercile_tables.append(dollar_volume_tercile_breakdown(strategy, canon_trades, dv_panel, CANONICAL[1], risk_pct))

    pd.concat(grid_summaries, ignore_index=True).to_csv("new_strategies_walkforward_grid.csv", index=False)
    pd.concat(yearly_tables, ignore_index=True).to_csv("new_strategies_yearly_regime.csv", index=False)
    pd.concat(tercile_tables, ignore_index=True).to_csv("new_strategies_dollar_vol_tercile.csv", index=False)

    extra_rows = []
    for (strategy, weight_scheme, freq, screen), (trades, equity) in extra_results.items():
        m = summarize(trades, None, CANONICAL[1], 1.0)
        extra_rows.append({"strategy": strategy, "weight_scheme": weight_scheme, "freq": freq,
                           "screen": screen, **m})
    pd.DataFrame(extra_rows).to_csv("new_strategies_extra_comparison.csv", index=False)

    print("=== walk-forward grid summary ===")
    print(pd.concat(grid_summaries, ignore_index=True).to_string(index=False))
    print("\n=== extra comparison (weight/freq/screen) ===")
    print(pd.DataFrame(extra_rows).to_string(index=False))


if __name__ == "__main__":
    main()
