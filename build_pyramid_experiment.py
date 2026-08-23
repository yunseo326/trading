"""
build_pyramid_experiment.py — 2026-08-13, 사용자 지시 "최초만 신호로 보는게
아니라 추가로 신호가 오면...추가매수를 실행해보는거지(불타기)...보유종목수와
손익비, 손절폭 등에 대해서는 다시 백테스트해야 할 것 같아...1:1,1:2,1:3,1:4등등".

상위 4개 전략(A1/S8/S13/S17b)에 engine.backtest_portfolio_pyramid()(같은 종목
재신호도 독립 포지션으로 추가매수)을 적용, RR 1~4(S17b는 동적청산이라 스킵,
기존 §53 관례대로 rr=3.0 백스톱만 고정)로 트레이드를 만들고, 그 트레이드를
capacity_grid_lib.simulate_pyramid()으로 capacity(5/10/15) x rotation(6종) x
selection_mode(normal/exclude_repeat/prioritize_repeat) 전체 조합에 돌린다.

유니버스는 기존 SURVIVOR_PARAMS 배치와 동일하게 단일 스크리닝 스냅샷(전체기간
2010-2026에 고정 적용) — 이번 실험의 초점은 재스크리닝 주기가 아니라 불타기/RR/
capacity/선택모드이므로 그 축은 이미 §48-51에서 충분히 다뤘던 걸 그대로 고정.

산출물: pyramid_experiment_trades.csv(요약), pyramid_experiment_grid.csv(전체 그리드)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour

TODAY = "2026-08-10"
TEST_START = "2010-01-01"
KRW_PER_USD = 1_380.0
INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
RISK_PCT = 0.01

TARGETS = {
    "A1_volatility_breakout": {"rr_grid": [1.0, 2.0, 3.0, 4.0], "is_dynamic": False},
    "S8_lw_volatility_breakout": {"rr_grid": [1.0, 2.0, 3.0, 4.0], "is_dynamic": False},
    "S13_nr7_breakout": {"rr_grid": [1.0, 2.0, 3.0, 4.0], "is_dynamic": False},
    "S17b_fibonacci_bounce_custom_exit": {"rr_grid": [3.0], "is_dynamic": True},  # §53 관례(백스톱), 스윕 제외
}
CAPACITIES = [5, 10, 15]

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
    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", TODAY, use_cache=True)
    print(f"후보 풀: {len(candidate_data)}종목", flush=True)
    ranked = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end="2024-12-30",
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    universe = {s: candidate_data[s] for s in ranked.index}
    print(f"스크리닝 유니버스: {len(universe)}종목 (스냅샷 2024-12-30, SURVIVOR_PARAMS 관례)", flush=True)

    close_cache = {s: df["close"] for s, df in universe.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end=TODAY, use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    grid_rows = []
    for name, cfg in TARGETS.items():
        is_dynamic = cfg["is_dynamic"]
        rr_grid = cfg["rr_grid"]
        fn = strat.SINGLE_NAME[name]
        signals = {sym: fn(df) for sym, df in universe.items()}
        for rr in rr_grid:
            trades, _ = eng.backtest_portfolio_pyramid(universe, signals, market="US", rr=rr, dynamic_slippage=True)
            trades = [t for t in trades if t.entry_date >= pd.Timestamp(TEST_START)]
            n_repeat_symbols = 0
            sym_counts: dict[str, int] = {}
            for t in trades:
                sym_counts[t.symbol] = sym_counts.get(t.symbol, 0) + 1
            n_pyramid_legs = sum(c - 1 for c in sym_counts.values() if c > 1)
            print(f"{name} rr=1:{rr:.0f}: 트레이드 {len(trades)}건 (불타기 추가레그 {n_pyramid_legs}건)", flush=True)

            candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
            if not candidates_by_day:
                continue
            for cap in CAPACITIES:
                for rot_key, rot_label in cgl.available_rotations(mc_lookup):
                    for mode, mode_label in cgl.SELECTION_MODES:
                        r = cgl.simulate_pyramid(name, candidates_by_day, close_lookup, master_dates, cap,
                                                 rot_key, mode, "r_multiple", "whole_share", costs,
                                                 INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
                        if r is None:
                            continue
                        grid_rows.append({
                            "strategy": name, "rr": rr, "capacity": cap, "rotation": rot_label,
                            "selection_mode": mode, "cagr": r["cagr"], "mdd": r["mdd"],
                            "n_trades": r["n_trades"], "win_rate": r["win_rate"],
                            "n_rotated_out": r["n_rotated_out"], "n_unaffordable": r["n_unaffordable"],
                        })
            pd.DataFrame(grid_rows).to_csv("pyramid_experiment_grid.csv", index=False)
            print(f"  -> capacity x rotation x mode 그리드 누적 {len(grid_rows)}행 저장", flush=True)

    print(f"\n총 {len(grid_rows)}행 -> pyramid_experiment_grid.csv", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
