"""
analyze_new4_strategies.py — 2026-08-06, 사용자 지시: S25(MACD+RSI+200SMA)/
S26(RSI14+200SMA 눌림목)/S27(페어트레이딩)/INSIDER_CLUSTER(내부자 클러스터 매수)
4개 신규 전략의 (1) walk-forward stop%xRR 그리드, (2) 연도x레짐(강세/횡보/약세)
분해, (3) 거래대금 3분위("시총구간" 근사), (4) **하루 1거래 제약**(사용자 브리프
"하루에 거래가능한 종목은 1개") 반영 연 수익률·거래당 기대수익률을 산출한다.

analyze_new_strategies.py(S21-S24, 2026-08-04)의 walk-forward/연도x레짐/거래대금
분석 로직을 그대로 재사용하되, 입력을 eng.Trade 리스트 대신 공통 DataFrame
스키마로 통일해 4개 전략(엔진 출력 형태가 서로 다름 — S25/S26/INSIDER는
backtest_portfolio의 eng.Trade, S27은 pairs_trading.py의 평평한 DataFrame)을
같은 파이프라인에 태운다.

하루 1거래 규칙(regime_combo_s22_dedup.py, 2026-08-06 선례 재사용): 같은 진입일에
여러 트레이드가 있으면 "종목명 알파벳순 첫 번째"만 채택 — 결과를 보고 고르는 게
아니라 사전에 정할 수 있는 임의 규칙(룩어헤드 없음). "모든 거래"(동시진입 허용)
시나리오도 참고용으로 병기하되, §11-1과 동일하게 "동시 리스크 무제한 가정이라
비현실적 상한"이라고 명시한다.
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
MIN_TRADES = wf.MIN_TRADES_FOR_TEST
MIN_FOLDS_FOR_VERDICT = wf.MIN_FOLDS_FOR_VERDICT
SURVIVAL_FOLD_FRACTION = wf.SURVIVAL_FOLD_FRACTION
CANONICAL = (0.075, 2.0)  # stop_pct, rr
RISK_PCT = eng.DEFAULT_RISK_PCT  # 0.01


# --------------------------------------------------------------------------- #
# Common trade-table adapters
# --------------------------------------------------------------------------- #

def trade_return_pct(t: eng.Trade) -> float:
    basis = t.shares * t.entry_price
    return t.pnl / basis if basis else np.nan


def trades_from_engine_grid(grid_results: dict, strategy_key: str) -> dict[tuple, pd.DataFrame]:
    """grid_results: dict[(strategy, stop_pct, rr)] -> {"trades": list[eng.Trade]}."""
    out = {}
    for (name, stop_pct, rr), payload in grid_results.items():
        if name != strategy_key:
            continue
        trades = payload["trades"]
        if trades:
            df = pd.DataFrame([{
                "symbol": t.symbol, "entry_date": pd.Timestamp(t.entry_date),
                "exit_date": pd.Timestamp(t.exit_date), "r_multiple": t.r_multiple,
                "return_pct": trade_return_pct(t), "win": t.pnl > 0,
            } for t in trades])
        else:
            df = pd.DataFrame(columns=["symbol", "entry_date", "exit_date", "r_multiple",
                                       "return_pct", "win"])
        out[(stop_pct, rr)] = df
    return out


def trades_from_pairs_csv(path: str = "pairs_trading_trades.csv") -> dict[tuple, pd.DataFrame]:
    raw = pd.read_csv(path, parse_dates=["entry_date", "exit_date"])
    out = {}
    for (stop_pct, rr), g in raw.groupby(["stop_pct", "rr"]):
        df = g.rename(columns={"pair": "symbol"})[
            ["symbol", "entry_date", "exit_date", "r_multiple", "return_pct", "win"]
        ].reset_index(drop=True)
        out[(round(stop_pct, 4), round(rr, 4))] = df
    return out


# --------------------------------------------------------------------------- #
# (1) walk-forward grid, (2) yearly x regime, (3) dollar-volume tercile
# — DataFrame-native re-implementation of analyze_new_strategies.py's logic
# --------------------------------------------------------------------------- #

def summarize_df(df: pd.DataFrame, risk_pct: float) -> dict:
    n = len(df)
    if n == 0:
        return {"n_trades": 0, "win_rate": np.nan, "avg_return_pct": np.nan,
                "expectancy_R": np.nan, "expected_return_pct_of_principal": np.nan,
                "min_sample_ok": False}
    win_rate = float(df["win"].mean())
    avg_return_pct = float(df["return_pct"].mean())
    expectancy_R = float(df["r_multiple"].mean())
    return {"n_trades": n, "win_rate": win_rate, "avg_return_pct": avg_return_pct,
           "expectancy_R": expectancy_R,
           "expected_return_pct_of_principal": expectancy_R * risk_pct,
           "min_sample_ok": n >= MIN_TRADES}


def _slice(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df["entry_date"] >= start) & (df["entry_date"] <= end)]


def walkforward_grid_summary_df(strategy: str, grid_map: dict[tuple, pd.DataFrame],
                                risk_pct: float) -> pd.DataFrame:
    folds = wf.build_folds(FOLD_DATA_START, FOLD_FIRST_OOS, end=US_END)
    rows = []
    for (stop_pct, rr), trades in grid_map.items():
        fold_rows = []
        for fold in folds:
            is_t = _slice(trades, fold["is_start"], fold["is_end"])
            oos_t = _slice(trades, fold["oos_start"], fold["oos_end"])
            m_is = summarize_df(is_t, risk_pct)
            m_oos = summarize_df(oos_t, risk_pct)
            is_passed = m_is["n_trades"] >= MIN_TRADES and m_is["expectancy_R"] > 0 if m_is["n_trades"] else False
            oos_survived = (m_oos["n_trades"] >= MIN_TRADES and not np.isnan(m_oos["expectancy_R"])
                           and m_oos["expectancy_R"] > 0)
            fold_rows.append({"is_passed": is_passed, "oos_survived": oos_survived,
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
        verdict = "실패" if not fold_bar_met else ("생존" if min_sample_ok else "참고용(표본부족)")
        full_m = summarize_df(trades, risk_pct)
        rows.append({
            "strategy": strategy, "stop_pct": stop_pct, "rr": rr,
            "n_folds_total": len(fold_df), "n_folds_is_passed": n_is_pass,
            "n_folds_oos_survived": n_survive, "survival_fraction": frac,
            "n_oos_trades_pooled": n_oos_pooled, "oos_win_rate": pooled_wr,
            "oos_avg_return_pct": pooled_ret, "oos_expected_return_R": pooled_er,
            "oos_expected_return_pct_of_principal": pooled_er * risk_pct if not np.isnan(pooled_er) else np.nan,
            "min_sample_ok": min_sample_ok, "verdict": verdict,
            "full_period_n_trades": full_m["n_trades"], "full_period_win_rate": full_m["win_rate"],
            "full_period_avg_return_pct": full_m["avg_return_pct"],
            "full_period_expected_return_R": full_m["expectancy_R"],
        })
    return pd.DataFrame(rows).sort_values(["stop_pct", "rr"])


def yearly_regime_breakdown_df(strategy: str, trades: pd.DataFrame, regime: pd.DataFrame,
                               risk_pct: float) -> pd.DataFrame:
    label = regime["trend_label"]
    rows = []
    if trades.empty:
        return pd.DataFrame(rows)
    years = sorted(trades["entry_date"].dt.year.unique())

    def _tag(d):
        if d in label.index:
            return label.loc[d]
        pos = label.index.searchsorted(d)
        return label.iloc[max(0, pos - 1)] if pos > 0 else np.nan

    tags = trades["entry_date"].apply(_tag)
    for year in years:
        year_mask = trades["entry_date"].dt.year == year
        for scope in ("all", "bull", "sideways", "bear"):
            if scope == "all":
                bucket = trades[year_mask]
            else:
                bucket = trades[year_mask & (tags == scope)]
            m = summarize_df(bucket, risk_pct)
            rows.append({"strategy": strategy, "year": year, "regime": scope, **m})
    return pd.DataFrame(rows)


def dollar_volume_tercile_breakdown_df(strategy: str, trades: pd.DataFrame,
                                       sym_to_tercile: dict, risk_pct: float) -> pd.DataFrame:
    rows = [{"strategy": strategy, "segment": "무구분(전체 풀링)", **summarize_df(trades, risk_pct)}]
    for tier in ["소형(하위1/3)", "중형(중위1/3)", "대형(상위1/3)"]:
        bucket = trades[trades["symbol"].map(sym_to_tercile) == tier]
        rows.append({"strategy": strategy, "segment": f"거래대금 {tier}", **summarize_df(bucket, risk_pct)})
    return pd.DataFrame(rows)


def build_tercile_map(dv_panel: pd.DataFrame) -> dict:
    avg_dv = dv_panel.mean(axis=0, skipna=True).dropna()
    return pd.qcut(avg_dv, 3, labels=["소형(하위1/3)", "중형(중위1/3)", "대형(상위1/3)"]).to_dict()


def pair_tercile_map(sym_to_tercile: dict) -> dict:
    """페어("A-B") -> 두 레그 거래대금 3분위의 (근사) 평균 등급. 두 레그 등급이
    다르면 더 큰(유동성 높은) 쪽 등급으로 근사(보수적으로 대형주 취급 방지 방향)."""
    order = {"소형(하위1/3)": 0, "중형(중위1/3)": 1, "대형(상위1/3)": 2}
    inv = {v: k for k, v in order.items()}
    out = {}
    for pair_dir in set():
        pass
    return out  # unused placeholder; real mapping built inline in main() per-row


# --------------------------------------------------------------------------- #
# (4) 하루 1거래 제약 — 연 수익률/거래당 기대수익률
# --------------------------------------------------------------------------- #

def day_compound_cagr(dates: pd.Series, r_multiples: pd.Series, risk_pct: float) -> dict:
    df = pd.DataFrame({"date": pd.to_datetime(dates), "r": r_multiples}).sort_values("date")
    daily = df.groupby("date")["r"].sum() * risk_pct
    capital = 100_000.0
    curve = []
    for d, ret in daily.items():
        capital *= (1 + ret)
        curve.append((d, capital))
    eq = pd.Series([c for _, c in curve], index=[d for d, _ in curve])
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else float("nan")
    peak = eq.cummax()
    mdd = float(((eq - peak) / peak).min())
    return {"years_span": round(years, 2), "cagr": cagr,
           "total_return": eq.iloc[-1] / eq.iloc[0] - 1, "mdd": mdd, "final_capital": eq.iloc[-1]}


def one_trade_per_day(trades: pd.DataFrame) -> pd.DataFrame:
    return (trades.sort_values(["entry_date", "symbol"])
            .groupby("entry_date", as_index=False).first())


def trade_frequency_report(strategy: str, trades: pd.DataFrame, risk_pct: float) -> list[dict]:
    rows = []
    trades_one = one_trade_per_day(trades)
    for label, sub in [("모든 거래(동시진입 허용, 비현실적 상한)", trades), ("하루 1거래만", trades_one)]:
        if sub.empty:
            continue
        years = (sub["exit_date"].max() - sub["entry_date"].min()).days / 365.25
        n = len(sub)
        cagr_stats = day_compound_cagr(sub["entry_date"], sub["r_multiple"], risk_pct)
        rows.append({
            "strategy": strategy, "scenario": label, "n_trades": n,
            "start": sub["entry_date"].min(), "end": sub["exit_date"].max(),
            "years_span": years, "trades_per_year": n / years if years > 0 else np.nan,
            "avg_return_pct_per_trade": float(sub["return_pct"].mean()),
            "win_rate": float(sub["win"].mean()),
            "expected_return_pct_of_principal_per_trade": float(sub["r_multiple"].mean()) * risk_pct,
            "cagr_day_compound": cagr_stats["cagr"], "total_return": cagr_stats["total_return"],
            "mdd": cagr_stats["mdd"], "final_capital": cagr_stats["final_capital"],
        })
    return rows


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    with open("s25_s26_trades.pkl", "rb") as f:
        s25_s26_grid = pickle.load(f)
    with open("insider_cluster_trades.pkl", "rb") as f:
        insider_grid = pickle.load(f)

    grid_maps = {
        "S25": trades_from_engine_grid(s25_s26_grid, "S25"),
        "S26": trades_from_engine_grid(s25_s26_grid, "S26"),
        "S27_pairs": trades_from_pairs_csv("pairs_trading_trades.csv"),
        "INSIDER_CLUSTER": trades_from_engine_grid(insider_grid, "INSIDER_CLUSTER"),
    }

    regime = pd.read_csv("s25_s26_regime.csv", index_col=0, parse_dates=True)
    dv_panel = pd.read_pickle("s25_s26_dollar_vol_panel.pkl")
    sym_to_tercile = build_tercile_map(dv_panel)

    grid_summaries, yearly_tables, tercile_tables, freq_rows = [], [], [], []

    for strategy, grid_map in grid_maps.items():
        grid_summaries.append(walkforward_grid_summary_df(strategy, grid_map, RISK_PCT))

        canon_trades = grid_map.get(CANONICAL)
        if canon_trades is None or canon_trades.empty:
            continue
        yearly_tables.append(yearly_regime_breakdown_df(strategy, canon_trades, regime, RISK_PCT))

        if strategy == "S27_pairs":
            def sym_tercile(pair_name: str):
                a, b = pair_name.split("-")
                ta, tb = sym_to_tercile.get(a), sym_to_tercile.get(b)
                order = {"소형(하위1/3)": 0, "중형(중위1/3)": 1, "대형(상위1/3)": 2}
                inv = {0: "소형(하위1/3)", 1: "중형(중위1/3)", 2: "대형(상위1/3)"}
                vals = [order[t] for t in (ta, tb) if t in order]
                return inv[max(vals)] if vals else None
            this_map = {p: sym_tercile(p) for p in canon_trades["symbol"].unique()}
        else:
            this_map = sym_to_tercile
        tercile_tables.append(dollar_volume_tercile_breakdown_df(strategy, canon_trades, this_map, RISK_PCT))

        freq_rows.extend(trade_frequency_report(strategy, canon_trades, RISK_PCT))

    pd.concat(grid_summaries, ignore_index=True).to_csv("new4_walkforward_grid.csv", index=False)
    pd.concat(yearly_tables, ignore_index=True).to_csv("new4_yearly_regime.csv", index=False)
    pd.concat(tercile_tables, ignore_index=True).to_csv("new4_dollar_vol_tercile.csv", index=False)
    pd.DataFrame(freq_rows).to_csv("new4_trade_frequency_cagr.csv", index=False)

    print("=== walk-forward grid summary (canonical rows highlighted separately) ===")
    print(pd.concat(grid_summaries, ignore_index=True).to_string(index=False))
    print("\n=== 하루1거래 vs 모든거래 — 연수익률/거래당수익률 (stop=7.5%, RR=2:1) ===")
    print(pd.DataFrame(freq_rows).to_string(index=False))


if __name__ == "__main__":
    main()
