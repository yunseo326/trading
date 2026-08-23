"""
build_momentum_krw5m.py — 2026-08-13, §58 갭 해소 계획 우선순위2(17:00 예약).
MOMENTUM_* 4개(momentum_breakout_results.pkl은 트레이드 원본을 저장 안 해서
run_momentum_breakout.py의 stage1 설정 그대로 재실행해 트레이드를 복원 —
새 백테스트가 아니라 이미 검증된 동일 config 재현) 트레이드로 capacity_grid_lib
5/10/15 x 6교체기준 그리드를 만들어 unified_krw5m.json에 추가한다
(build_ensemble_krw5m.py와 동일 패턴).
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import momentum_screens as ms
import run_momentum_breakout as rmb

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


def main():
    with open("momentum_breakout_results.pkl", "rb") as f:
        mom = pickle.load(f)

    uni, index_df = rmb.load_universe()
    regime_mask = ms.regime_index_above_sma200(index_df)

    STRATEGIES = {
        "MOMENTUM_trend_template": "trend_template",
        "MOMENTUM_cup_handle": "cup_handle",
        "MOMENTUM_vcp_surge": "vcp_surge",
        "MOMENTUM_vcp_buildup": "vcp_buildup",
    }

    close_cache = {s: df["close"] for s, df in uni.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    krw_rows = []
    for name, screen in STRATEGIES.items():
        cfg = mom[("stage1", screen)]
        stop_rule, sizing = cfg["stop_rule"], cfg["sizing"]
        trades, _ = rmb.run_one(uni, regime_mask, screen, stop_rule, sizing)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp("2010-01-01")]
        print(f"{name}: 트레이드 {len(trades)}건(원본 n_trades_full={cfg['n_trades_full']} — "
             f"2010-01-01 이후 필터라 다를 수 있음)", flush=True)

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
        if best:
            print(f"{name}: 최고조합 capacity={best[1]}/{best[2]} CAGR={best[3]['cagr']:+.2%} MDD={best[3]['mdd']:.1%}", flush=True)

    existing = json.load(open("artifact_build_all/unified_krw5m.json"))
    existing.extend(krw_rows)
    with open("artifact_build_all/unified_krw5m.json", "w") as f:
        json.dump(existing, f, ensure_ascii=False, allow_nan=False)
    print(f"\nunified_krw5m.json에 {len(krw_rows)}행 추가 (총 {len(existing)}행)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
