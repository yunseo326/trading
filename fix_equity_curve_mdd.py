"""
fix_equity_curve_mdd.py — 2026-08-09, 사용자 지적 "그래프상으로는 a1 mdd가
-30%도 안 나오는 것 같은데?" — 실제로 확인해보니 월말값만 뽑아 MDD를 계산해서
(월중 저점이 그 달 말에는 이미 회복돼 있으면 낙폭이 얕게 잡힘) A1 기준 실제
일봉 MDD -36.2%가 차트엔 -32.5%로 표시되는 버그였음(3.7%p 오차). 지금까지
만든 21개 자본곡선 전부(`build_top_equity_curves.py`/`build_survivor_equity_
curves.py`가 공유하던 `extract()` 함수) 같은 결함.

**수정**: 표시용 포인트(라인 그래프)는 그대로 월말값(18년치 일봉을 다 찍으면
너무 빽빽해 가독성이 떨어짐 — 시각적 트렌드 파악용으로는 월간이면 충분)로
유지하되, MDD/고점/저점/회복일은 **일봉 기준 진짜 값**으로 다시 계산해서
포인트와 별도로 저장한다. 회복일도 일봉 기준(저점 이후 처음으로 고점 이상
회복한 날)으로 재계산.

이미 계산해둔 pkl들에서 원본 equity Series를 다시 읽어(재백테스트 아님 —
survivor 9개만 유일하게 원본에 equity가 없어서 어쩔 수 없이 재실행, 나머지는
저장된 걸 그대로 재사용) 21개 곡선 전부 갱신.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import strategies as strat
import tournament as tour

CURVES = {}


def extract(equity: pd.Series, initial_capital: float = 100_000.0):
    eq = equity.dropna()
    monthly = eq.resample("ME").last().dropna()

    # MDD/고점/저점/회복일: 일봉 기준 진짜 값(버그 수정 핵심 — 월말값만 쓰면
    # 월중 저점이 그 달 말엔 이미 회복돼 있을 때 낙폭이 얕게 잡힘)
    peak_daily = eq.cummax()
    dd_daily = (eq - peak_daily) / peak_daily
    mdd = float(dd_daily.min())
    trough_date = dd_daily.idxmin()
    peak_date = eq.loc[:trough_date].idxmax()
    post_trough = eq.loc[trough_date:]
    recovered = post_trough[post_trough >= peak_daily.loc[trough_date]]
    recovery_date = recovered.index[0] if len(recovered) else None

    # 표시용 라인은 월말값(18년 일봉을 다 찍으면 빽빽해 가독성 저하)이지만,
    # drawdown 음영은 그 시점까지의 "일봉 기준" peak 대비로 계산 — 월말값 기준
    # peak을 쓰면 음영도 같은 버그를 반복하게 됨.
    peak_daily_at_monthly = peak_daily.reindex(monthly.index, method="ffill")
    dd_at_monthly = (monthly - peak_daily_at_monthly) / peak_daily_at_monthly
    points = [[d.strftime("%Y-%m-%d"), float(v), float(dd)]
             for d, v, dd in zip(monthly.index, monthly.values, dd_at_monthly.values)]

    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan
    return {"points": points, "mdd": mdd, "cagr": float(cagr),
            "peak_date": peak_date.strftime("%Y-%m-%d"), "peak_value": float(eq.loc[peak_date]),
            "trough_date": trough_date.strftime("%Y-%m-%d"), "trough_value": float(eq.loc[trough_date]),
            "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date is not None else None}


def main():
    # 1) 이미 저장된 equity가 있는 12개(canonical + ensemble)
    with open("s1_s20_batch_trades.pkl", "rb") as f:
        d = pickle.load(f)
    for name, market in [("A3_cross_sectional_momentum", "US"), ("C3_low_volatility", "US"),
                         ("C3_low_volatility", "KR"), ("S2_vcp_breakout", "US")]:
        key = (name, market)
        if key in d:
            CURVES[f"{name}_{market}"] = extract(d[key]["equity"])
            print(f"{name}_{market}: 재계산 완료", flush=True)

    with open("fundamentals_trades.pkl", "rb") as f:
        d = pickle.load(f)
    for name in ["VALUE_MOMENTUM", "PBR_FSCORE", "QUALITY", "PBR_FSCORE_VALUE_MOMENTUM"]:
        key = (name, 0.075, 2.0)
        if key in d:
            CURVES[f"{name}_US"] = extract(d[key]["equity"])
            print(f"{name}_US: 재계산 완료", flush=True)

    with open("new_strategies_trades.pkl", "rb") as f:
        d = pickle.load(f)
    for name in ["S22", "S23"]:
        key = (name, 0.075, 2.0)
        if key in d:
            CURVES[f"{name}_US"] = extract(d[key]["equity"])
            print(f"{name}_US: 재계산 완료", flush=True)

    with open("ensemble_backtest_results.pkl", "rb") as f:
        d = pickle.load(f)
    for name in ["reversion_only_majority", "regime_switch"]:
        CURVES[f"ENSEMBLE_{name}_US"] = extract(d[name]["equity"])
        print(f"ENSEMBLE_{name}_US: 재계산 완료", flush=True)

    # 2) survivor 9개 — 원본에 equity가 없어 재실행(get_survivor_trades와 동일 재현)
    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", "2024-12-31", use_cache=True)
    ranked = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end="2024-12-30",
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    universe = {s: candidate_data[s] for s in ranked.index}

    survivor_targets = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
                        "S3_darvas_box", "S17_fibonacci_retracement_bounce", "S14_adx_trend_breakout",
                        "A2_timeseries_momentum", "S4_rsi2_reversion", "S10_turtle_soup_reversal"]
    for name in survivor_targets:
        rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in universe.items()}
        trades, equity = eng.backtest_portfolio(universe, signals, market="US", rr=rr, dynamic_slippage=True)
        CURVES[f"{name}_US"] = extract(equity)
        print(f"{name}_US: 재실행+재계산 완료, MDD={CURVES[f'{name}_US']['mdd']:.1%} "
             f"(기존 월말기준값과 비교 필요)", flush=True)

    with open("artifact_build_all/top_equity_curves.json", "w") as f:
        json.dump(CURVES, f)
    print(f"\n저장 완료: {len(CURVES)}개 곡선 (일봉기준 정확한 MDD로 전면 재계산)", flush=True)


if __name__ == "__main__":
    main()
