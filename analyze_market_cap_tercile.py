"""
analyze_market_cap_tercile.py — 2026-08-08, 사용자 지시("진짜 시가총액 순으로 할 방법은
없어? 20일간 거래대금이면 급등주가 포함될 가능성이 있잖아"): S21-S24의 거래대금
3분위("시총구간" 근사, new_strategies_dollar_vol_tercile.csv)를 실제 포인트인타임
시가총액(build_market_cap_panel.py, SEC XBRL shares outstanding x 종가) 3분위로
교체한다. 재계산 없음 — new_strategies_trades.pkl 후처리, dollar_volume_tercile_
breakdown과 동일한 방법론(전체 기간 종목별 평균 시가총액으로 3분위 배정)을 패널만
바꿔 재사용.
"""
from __future__ import annotations

import pickle

import pandas as pd

import engine as eng
from analyze_new_strategies import CANONICAL, summarize

STRATEGY_NAMES = {
    "S21": "RSI(2)+200일선", "S22": "RSI+ADX+IBS",
    "S23": "12-1개월 모멘텀(횡단면)", "S24": "52주 신고가 근접도",
}


def market_cap_tercile_breakdown(strategy: str, trades: list[eng.Trade],
                                 mc_panel: pd.DataFrame, rr: float, risk_pct: float) -> pd.DataFrame:
    avg_mc = mc_panel.mean(axis=0, skipna=True)
    valid = avg_mc.dropna()
    tercile_labels = pd.qcut(valid, 3, labels=["소형(하위1/3)", "중형(중위1/3)", "대형(상위1/3)"])
    sym_to_tercile = tercile_labels.to_dict()

    rows = []
    m_all = summarize(trades, None, rr, risk_pct)
    rows.append({"strategy": strategy, "segment": "S&P500 무구분(전체 풀링)",
                 "n_symbols_in_bucket": len(valid), **m_all})
    for tier in ["소형(하위1/3)", "중형(중위1/3)", "대형(상위1/3)"]:
        n_syms = sum(1 for v in sym_to_tercile.values() if v == tier)
        bucket = [t for t in trades if sym_to_tercile.get(t.symbol) == tier]
        m = summarize(bucket, None, rr, risk_pct)
        rows.append({"strategy": strategy, "segment": f"시가총액 {tier}",
                     "n_symbols_in_bucket": n_syms, **m})
    return pd.DataFrame(rows)


def main():
    with open("new_strategies_trades.pkl", "rb") as f:
        grid_results = pickle.load(f)
    mc_panel = pd.read_pickle("new_strategies_market_cap_panel.pkl")

    n_covered = mc_panel.notna().any(axis=0).sum()
    print(f"시가총액 데이터 확보 종목: {n_covered}/{mc_panel.shape[1]} "
          f"(나머지는 XBRL shares 태그 전무 — 3분위 배정에서 자동 제외)")

    tables = []
    for strategy in ["S21", "S22", "S23", "S24"]:
        risk_pct = eng.DEFAULT_RISK_PCT if strategy in ("S21", "S22") else 1.0
        canon_key = (strategy, *CANONICAL)
        canon_trades = grid_results[canon_key]["trades"]
        tables.append(market_cap_tercile_breakdown(strategy, canon_trades, mc_panel, CANONICAL[1], risk_pct))

    out = pd.concat(tables, ignore_index=True)
    out.to_csv("new_strategies_market_cap_tercile.csv", index=False)
    print("\n=== 실제 시가총액 3분위 (stop=7.5%, RR=2:1) ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
