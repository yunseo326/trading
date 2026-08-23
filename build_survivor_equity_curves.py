"""
build_survivor_equity_curves.py — 2026-08-09, 사용자 지적 "추천전략은 a1,s8,s13...
아니야?" — 진짜 원인 파악: 자본곡선 뷰어의 "추천순" 그룹이 KRW5M 그리드 기준
진짜 추천 순위(A1,S8,S13,S3,S17,S14,A2,S4,S10 등 survivor 9개가 상위권)가 아니라
훨씬 예전(Phase D1 초기)에 canonical CAGR 기준으로 골랐던 "top-10" 목록만 갖고
있었기 때문 — survivor 11개는애초에 `tournament.get_survivor_trades()`가 trades만
반환하고 equity Series를 버려서 자본곡선 자체가 없었음.

`get_survivor_trades()`와 완전히 동일한 재현(같은 유니버스/스크리닝/SURVIVOR_PARAMS)
을 하되 이번엔 equity를 버리지 않고 저장 — 재백테스트가 아니라 "이미 검증된 값을
다시 계산하며 부산물을 하나 더 챙기는" 것.

산출물: artifact_build_all/top_equity_curves.json에 survivor 9개(상위 추천권만,
S18/S16은 계절성이라 순위가 낮아 일단 제외 — 필요시 확장) 자본곡선 추가.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import strategies as strat
import tournament as tour

TARGET = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
         "S3_darvas_box", "S17_fibonacci_retracement_bounce", "S14_adx_trend_breakout",
         "A2_timeseries_momentum", "S4_rsi2_reversion", "S10_turtle_soup_reversal"]


def extract(equity: pd.Series, initial_capital: float = 100_000.0):
    eq = equity.dropna()
    monthly = eq.resample("ME").last().dropna()
    peak_ser = monthly.cummax()
    dd_ser = (monthly - peak_ser) / peak_ser
    mdd = float(dd_ser.min())
    trough_date = dd_ser.idxmin()
    peak_date = monthly.loc[:trough_date].idxmax()
    post_trough = monthly.loc[trough_date:]
    recovered = post_trough[post_trough >= peak_ser.loc[trough_date]]
    recovery_date = recovered.index[0] if len(recovered) else None
    points = [[d.strftime("%Y-%m-%d"), float(v), float(dd)]
             for d, v, dd in zip(monthly.index, monthly.values, dd_ser.values)]
    years = (monthly.index[-1] - monthly.index[0]).days / 365.25
    cagr = (monthly.iloc[-1] / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan
    return {"points": points, "mdd": mdd, "cagr": float(cagr),
            "peak_date": peak_date.strftime("%Y-%m-%d"), "peak_value": float(monthly.loc[peak_date]),
            "trough_date": trough_date.strftime("%Y-%m-%d"), "trough_value": float(monthly.loc[trough_date]),
            "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date is not None else None}


def main():
    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", "2024-12-31", use_cache=True)
    ranked = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end="2024-12-30",
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    universe = {s: candidate_data[s] for s in ranked.index}
    print(f"screened universe: {len(universe)} symbols", flush=True)

    with open("artifact_build_all/top_equity_curves.json") as f:
        curves = json.load(f)

    for name in TARGET:
        rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in universe.items()}
        trades, equity = eng.backtest_portfolio(universe, signals, market="US", rr=rr, dynamic_slippage=True)
        curves[f"{name}_US"] = extract(equity)
        print(f"{name}: n_trades={len(trades)} CAGR={curves[f'{name}_US']['cagr']:+.2%} "
             f"MDD={curves[f'{name}_US']['mdd']:.1%}", flush=True)

    with open("artifact_build_all/top_equity_curves.json", "w") as f:
        json.dump(curves, f)
    print(f"\n저장 완료, 총 {len(curves)}개 곡선", flush=True)


if __name__ == "__main__":
    main()
