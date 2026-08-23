"""
run_ensemble_backtest.py — 2026-08-09, 사용자 지시 "다중 전략 결합 백테스트"
2단계. `ensemble_signals.pkl`(15개 전략의 일일 entry/stop_price, S&P500 497종목
전체)로 3가지 결합 규칙 + 2개 단일그룹 베이스라인을 만들어 `engine.
backtest_portfolio`(프로젝트 표준 엔진, 그대로 재사용 — 신호 형식만 다른
전략처럼 맞춰주면 새 엔진 코드 불필요)로 백테스트한다.

결합 규칙(사용자 승인):
  1) majority_vote_15: 레짐 무관, 15개 중 과반수(&gt;=8개) 같은 날+같은 종목
     진입신호 -> 진입. stop_price=참여전략 평균.
  2) regime_switch: 강세장=모멘텀7개 그룹만 투표(과반), 약세장/횡보장=평균회귀6개
     그룹만 투표(과반), 계절성2개는 항상 두 그룹에 합류.
  3) cross_style_confirm: 레짐 무관, 모멘텀 그룹 중 최소 1개 AND 평균회귀 그룹
     중 최소 1개가 같은 날+같은 종목에서 동시에 신호 -> "상반 스타일이 동의"로
     보고 진입.
  베이스라인: momentum_only_majority(모멘텀7개 과반, 레짐무관),
             reversion_only_majority(평균회귀6개 과반, 레짐무관).

각 신호셋 -> engine.backtest_portfolio(rr=2.0, dynamic_slippage=True) 1회 실행.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

import data as dt
import engine as eng

US_START = "2006-09-01"
US_END = "2026-08-07"  # 2026-08-09 사용자 지시로 확장
RR = 2.0


def load():
    with open("ensemble_signals.pkl", "rb") as f:
        return pickle.load(f)


def to_signals(entry_mask: pd.DataFrame, stop_avg: pd.DataFrame, uni: dict) -> dict[str, pd.DataFrame]:
    """entry_mask/stop_avg: DataFrame[date x symbol]. -> {symbol: DataFrame[entry, stop_price]}
    engine.backtest_portfolio 표준 신호 형식으로 변환, 각 종목 고유 OHLCV 인덱스에 맞춤."""
    signals = {}
    for sym, df in uni.items():
        if sym not in entry_mask.columns:
            continue
        e = entry_mask[sym].reindex(df.index).fillna(False).astype(int)
        s = stop_avg[sym].reindex(df.index)
        signals[sym] = pd.DataFrame({"entry": e, "stop_price": s}, index=df.index)
    return signals


def avg_stop_where(entry_by_strat: dict, stop_by_strat: dict, members: list, mask: pd.DataFrame) -> pd.DataFrame:
    """mask가 True인 (day,symbol)에서, members 중 그날 신호를 낸 전략들의 stop_price 평균."""
    num = None
    den = None
    for m in members:
        e = entry_by_strat[m].astype(int)
        s = stop_by_strat[m].fillna(0) * e
        num = s if num is None else num + s
        den = e if den is None else den + e
    avg = num / den.replace(0, np.nan)
    return avg.where(mask)


def main():
    data = load()
    entry_by_strat, stop_by_strat, regime, groups = data["entry"], data["stop_price"], data["regime"], data["groups"]
    momentum, reversion, seasonal = groups["momentum"], groups["reversion"], groups["seasonal"]

    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start=US_START, end=US_END, use_cache=True)

    label = regime["trend_label"].reindex(list(entry_by_strat.values())[0].index).ffill()
    is_bull = (label == "bull")

    results = {}

    def run_variant(name: str, mask: pd.DataFrame, stop_avg: pd.DataFrame):
        t0 = time.time()
        signals = to_signals(mask, stop_avg, uni)
        n_sig = int(sum(s["entry"].sum() for s in signals.values()))
        trades, equity = eng.backtest_portfolio(uni, signals, market="US", rr=RR, dynamic_slippage=True)
        results[name] = {"trades": trades, "equity": equity}
        print(f"{name}: 신호 {n_sig}건 -> 트레이드 {len(trades)}건 ({time.time()-t0:.1f}s)", flush=True)
        with open("ensemble_backtest_results.pkl", "wb") as f:
            pickle.dump(results, f)

    # 1) majority_vote_15 (레짐 무관, 15개 전체 과반)
    all15 = momentum + reversion + seasonal
    stack15 = sum(entry_by_strat[m].astype(int) for m in all15)
    mask15 = stack15 >= 8  # 15개 중 과반(>=8)
    stop15 = avg_stop_where(entry_by_strat, stop_by_strat, all15, mask15)
    run_variant("majority_vote_15", mask15, stop15)

    # 2) regime_switch: 강세장=모멘텀+계절성 과반, 그외=평균회귀+계절성 과반
    bull_members = momentum + seasonal
    bear_members = reversion + seasonal
    stack_bull = sum(entry_by_strat[m].astype(int) for m in bull_members)
    stack_bear = sum(entry_by_strat[m].astype(int) for m in bear_members)
    mask_bull = stack_bull >= np.ceil(len(bull_members) * 0.5)
    mask_bear = stack_bear >= np.ceil(len(bear_members) * 0.5)
    mask_switch = mask_bull.where(is_bull.reindex(mask_bull.index).fillna(False), other=False) | \
                  mask_bear.where(~is_bull.reindex(mask_bear.index).fillna(True), other=False)
    stop_bull = avg_stop_where(entry_by_strat, stop_by_strat, bull_members, mask_bull)
    stop_bear = avg_stop_where(entry_by_strat, stop_by_strat, bear_members, mask_bear)
    stop_switch = stop_bull.where(is_bull.reindex(stop_bull.index).fillna(False), stop_bear)
    run_variant("regime_switch", mask_switch, stop_switch)

    # 3) cross_style_confirm: 모멘텀 중 1개 이상 AND 평균회귀 중 1개 이상 동시신호(레짐 무관)
    any_momentum = sum(entry_by_strat[m].astype(int) for m in momentum) >= 1
    any_reversion = sum(entry_by_strat[m].astype(int) for m in reversion) >= 1
    mask_cross = any_momentum & any_reversion
    stop_cross_m = avg_stop_where(entry_by_strat, stop_by_strat, momentum, mask_cross)
    stop_cross_r = avg_stop_where(entry_by_strat, stop_by_strat, reversion, mask_cross)
    stop_cross = (stop_cross_m.fillna(0) + stop_cross_r.fillna(0)) / 2
    run_variant("cross_style_confirm", mask_cross, stop_cross)

    # 베이스라인: 단일그룹 과반(레짐 무관)
    stack_mom = sum(entry_by_strat[m].astype(int) for m in momentum)
    mask_mom = stack_mom >= np.ceil(len(momentum) * 0.5)
    stop_mom = avg_stop_where(entry_by_strat, stop_by_strat, momentum, mask_mom)
    run_variant("momentum_only_majority", mask_mom, stop_mom)

    stack_rev = sum(entry_by_strat[m].astype(int) for m in reversion)
    mask_rev = stack_rev >= np.ceil(len(reversion) * 0.5)
    stop_rev = avg_stop_where(entry_by_strat, stop_by_strat, reversion, mask_rev)
    run_variant("reversion_only_majority", mask_rev, stop_rev)

    print("\n=== 요약 ===", flush=True)
    for name, payload in results.items():
        trades = payload["trades"]
        if len(trades) < 2:
            print(f"{name}: n_trades={len(trades)} (표본 부족)", flush=True)
            continue
        m = eng.compute_metrics(trades, payload["equity"], initial_equity=100_000.0, include_ruin_bootstrap=False)
        print(f"{name}: n={len(trades)} E[R]={m.get('expected_return_R'):.4f} "
             f"CAGR={m.get('cagr'):+.2%} MDD={m.get('max_drawdown'):.2%}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
