"""
build_ensemble_krw5m.py — 2026-08-12, 사용자 지시 "다중전략결합 전략의 결과가
아티팩트에 없는것같은데 추가해줄 수 있어?".

ENSEMBLE_* 4~5개(majority_vote_15/regime_switch/cross_style_confirm/
momentum_only_majority/reversion_only_majority)는 통합 랭킹 표(섹션2)에는 이미
있었지만(all_strategies_summary.csv/unified_summary.json에 있었음), 원금500만원
capacity 그리드(unified_krw5m.json)와 자본곡선(top_equity_curves.json)에는 한
번도 추가된 적이 없어서 그 두 섹션/추천카드/자본곡선 뷰어에서는 빠져 있었다.

`ensemble_backtest_results.pkl`(build_ensemble_backtest.py 산출물)에 이미
engine.Trade 리스트가 있으므로, 다른 전략들과 동일하게 capacity_grid_lib로
5/10/15 x 6개 교체기준 그리드를 만들고, 기존 unified_krw5m.json/
top_equity_curves.json에 이어붙인다(덮어쓰지 않음).
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt

KRW_PER_USD = 1_380.0
INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
RISK_PCT = 0.01
TODAY = "2026-08-10"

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


def extract_from_events(equity_events, initial_capital, mdd_ref=None, cagr_ref=None):
    equity_events = equity_events[1:] if len(equity_events) > 1 else equity_events
    dates = [pd.Timestamp(d) for d, _ in equity_events]
    vals = [v for _, v in equity_events]
    eq = pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()
    eq = eq[~eq.index.duplicated(keep="last")]
    peak = eq.cummax()
    dd = (eq - peak) / peak
    mdd = float(mdd_ref) if mdd_ref is not None else float(dd.min())
    trough_date = dd.idxmin()
    peak_date = eq.loc[:trough_date].idxmax()
    post_trough = eq.loc[trough_date:]
    recovered = post_trough[post_trough >= peak.loc[trough_date]]
    recovery_date = recovered.index[0] if len(recovered) else None
    points = [[d.strftime("%Y-%m-%d"), float(v), float(x)] for d, v, x in zip(eq.index, eq.values, dd.values)]
    if cagr_ref is not None:
        cagr = float(cagr_ref)
    else:
        years = (eq.index[-1] - eq.index[0]).days / 365.25
        cagr = (eq.iloc[-1] / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan
    return {"points": points, "mdd": mdd, "cagr": float(cagr),
            "peak_date": peak_date.strftime("%Y-%m-%d"), "peak_value": float(eq.loc[peak_date]),
            "trough_date": trough_date.strftime("%Y-%m-%d"), "trough_value": float(eq.loc[trough_date]),
            "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date is not None else None}


def main():
    with open("ensemble_backtest_results.pkl", "rb") as f:
        results = pickle.load(f)

    all_symbols = sorted({t.symbol for v in results.values() for t in v["trades"]})
    universe = dt.fetch_universe(all_symbols, start="2006-09-01", end=TODAY, use_cache=True)
    close_cache = {s: df["close"] for s, df in universe.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    krw_rows = []
    curves = {}
    for variant, payload in results.items():
        name = f"ENSEMBLE_{variant}"
        trades = [t for t in payload["trades"] if t.entry_date >= pd.Timestamp("2010-01-01")]
        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        if not candidates_by_day:
            print(f"{name}: 후보 없음(스킵)", flush=True)
            continue
        best = None
        for cap in [5, 10, 15]:
            for rot_key, rot_label in cgl.available_rotations(mc_lookup):
                r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                                 "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
                if r is None:
                    continue
                krw_rows.append({"strategy": name, "market": "US", "capacity": cap, "rotation": rot_label,
                                 "n_trades": r["n_trades"], "cagr": r["cagr"], "mdd": r["mdd"],
                                 "final_capital_usd": r.get("final_capital", np.nan),
                                 "n_unaffordable": r.get("n_unaffordable", 0)})
                score = r["cagr"] / max(abs(r["mdd"]), 0.01)
                if best is None or score > best[0]:
                    best = (score, cap, rot_label, r)
            print(f"{name} capacity={cap} 완료", flush=True)
        if best and best[3].get("equity_events"):
            _, cap, rot_label, r = best
            curves[f"{name}_US"] = extract_from_events(r["equity_events"], INITIAL_CAPITAL, mdd_ref=r["mdd"], cagr_ref=r["cagr"])
            print(f"{name}: 최고조합 capacity={cap}/{rot_label} CAGR={r['cagr']:+.2%} MDD={r['mdd']:.1%}", flush=True)

    existing_krw = json.load(open("artifact_build_all/unified_krw5m.json"))
    existing_krw.extend(krw_rows)
    with open("artifact_build_all/unified_krw5m.json", "w") as f:
        json.dump(existing_krw, f)
    print(f"unified_krw5m.json에 {len(krw_rows)}행 추가 (총 {len(existing_krw)}행)", flush=True)

    existing_curves = json.load(open("artifact_build_all/top_equity_curves.json"))
    existing_curves.update(curves)
    with open("artifact_build_all/top_equity_curves.json", "w") as f:
        json.dump(existing_curves, f)
    print(f"top_equity_curves.json에 {len(curves)}개 추가 (총 {len(existing_curves)}개)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
