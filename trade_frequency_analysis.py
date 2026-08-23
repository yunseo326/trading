"""
trade_frequency_analysis.py — 2026-08-06 사용자 지시: "거래 횟수를 통해 연 수익률과
거래당 수익률 얻기. 실제 매매 데이터를 제시하며 사용자가 직접 볼 수 있게 제시하기."

S21-S24(new_strategies_trades.pkl)의 각 전략 최선(walk-forward 생존 중 OOS E[R]
최고) 그리드 설정에서: (1) 거래당 평균 수익률, (2) 그 설정의 실제 트레이드 빈도
(거래횟수/연), (3) 이 둘을 복리로 합성한 "거래횟수 기반 연 수익률"을 계산하고,
(4) 실제 개별 매매 기록 전체를 CSV로 남긴다. 재계산 없음 — new_strategies_trades.pkl
후처리.

**방법론 노트(중요)**: 최초 시도는 "거래당 평균 수익률을 (1+r)^(연간거래횟수)로
복리 계산"하는 단순 공식이었으나, S21-S24는 500개 종목에 동시분산 투자하는
포트폴리오 전략이라 연 800~1,600건의 트레이드 다수가 "같은 날 여러 종목에서
동시에" 발생한다 — 이 트레이드들은 순차적으로 전액 복리되는 게 아니라 각자 계좌의
일부(risk_pct)만 걸고 동시에 진행되므로, 단순 복리공식을 적용하면 터무니없는
값(S21 실측 시도치 연 +7,288%, S22는 연 +5,600억% — 명백히 틀림)이 나온다.
**따라서 "연 수익률"은 실제 포트폴리오 자본곡선(백테스트가 실제로 산출한 일별
equity, 동시보유·자본제약을 이미 반영)의 CAGR로 계산하고, "거래당 수익률"은
거래횟수/연 빈도와 나란히 별도 지표로만 제시한다** — 두 수치를 곱하거나 복리
합성하지 않는다(그 계산 자체가 이 전략 구조에서 성립하지 않기 때문). 실제 개별
매매 기록은 CSV로 전량 남긴다.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import engine as eng
from analyze_new_strategies import trade_return_pct, trades_df

BEST_SURVIVING_CONFIG = {
    # strategy -> (stop_pct, rr), picked as the highest-oos-E[R] "생존" cell from
    # new_strategies_walkforward_grid.csv (2026-08-04 batch)
    "S21": (0.075, 3.0),
    "S22": (0.075, 4.0),
    "S23": (0.075, 4.0),
    "S24": (0.050, 3.0),
}

STRATEGY_NAMES = {
    "S21": "RSI2+200SMA",
    "S22": "RSI+ADX+IBS",
    "S23": "12-1개월 모멘텀(횡단면)",
    "S24": "52주 신고가 근접도",
}


def annualize_from_trade_count(df: pd.DataFrame, equity: pd.Series, risk_pct: float) -> dict:
    n = len(df)
    first_entry = df["entry_date"].min()
    last_exit = df["exit_date"].max()
    years = (last_exit - first_entry).days / 365.25
    trades_per_year = n / years if years > 0 else np.nan
    avg_return_pct = float(df["return_pct"].mean())
    win_rate = float(df["win"].mean())
    expected_return_pct_per_trade = float(df["r_multiple"].mean()) * risk_pct

    eq_years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / eq_years) - 1 if eq_years > 0 else np.nan
    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    peak = equity.cummax()
    max_drawdown = float(((equity - peak) / peak).min())

    return {
        "n_trades": n,
        "first_entry": str(first_entry.date()),
        "last_exit": str(last_exit.date()),
        "years_span": round(years, 2),
        "trades_per_year": round(trades_per_year, 2),
        "avg_return_pct_per_trade": avg_return_pct,
        "expected_return_pct_per_trade_of_principal": expected_return_pct_per_trade,
        "win_rate": win_rate,
        "portfolio_cagr": cagr,
        "portfolio_total_return": total_return,
        "portfolio_max_drawdown": max_drawdown,
    }


def main():
    with open("new_strategies_trades.pkl", "rb") as f:
        grid = pickle.load(f)

    summary_rows = []
    trade_tables = {}

    for strategy, (stop_pct, rr) in BEST_SURVIVING_CONFIG.items():
        payload = grid[(strategy, stop_pct, rr)]
        trades = payload["trades"]
        equity = payload["equity"]
        risk_pct = eng.DEFAULT_RISK_PCT if strategy in ("S21", "S22") else 1.0
        df = trades_df(trades).sort_values("entry_date").reset_index(drop=True)
        stats = annualize_from_trade_count(df, equity, risk_pct)
        summary_rows.append({
            "strategy": strategy, "strategy_name": STRATEGY_NAMES[strategy],
            "stop_pct": stop_pct, "rr": rr, **stats,
        })

        out_path = f"new_strategies_real_trades_{strategy}.csv"
        df.to_csv(out_path, index=False)
        trade_tables[strategy] = df
        print(f"{strategy} ({STRATEGY_NAMES[strategy]}, stop={stop_pct:.1%}, RR=1:{rr:.0f}): "
              f"{stats['n_trades']}건, {stats['first_entry']}~{stats['last_exit']} "
              f"({stats['years_span']}년), 연 {stats['trades_per_year']}회, "
              f"거래당 평균 {stats['avg_return_pct_per_trade']:+.3%}, "
              f"승률 {stats['win_rate']:.1%} -> 실제 포트폴리오 CAGR {stats['portfolio_cagr']:+.2%} "
              f"(누적 {stats['portfolio_total_return']:+.1%}, MDD {stats['portfolio_max_drawdown']:.1%}) -> {out_path}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("new_strategies_trade_frequency_annualized.csv", index=False)
    print("\n=== summary ===")
    print(summary_df.to_string(index=False))

    # JSON export for artifact embedding: full trade rows, compact field names
    export = {}
    for strategy, df in trade_tables.items():
        rows = []
        for _, r in df.iterrows():
            rows.append([
                str(r["entry_date"].date()), str(r["exit_date"].date()), r["symbol"],
                round(float(r["return_pct"]), 5), round(float(r["r_multiple"]), 3),
                r["exit_reason"], bool(r["win"]),
            ])
        export[strategy] = rows
    with open("artifact_build/real_trades_export.json", "w") as f:
        json.dump({
            "columns": ["entry_date", "exit_date", "symbol", "return_pct", "r_multiple", "exit_reason", "win"],
            "config": {s: {"stop_pct": sp, "rr": rr, "name": STRATEGY_NAMES[s]}
                       for s, (sp, rr) in BEST_SURVIVING_CONFIG.items()},
            "summary": summary_rows,
            "trades": export,
        }, f)
    print("\nJSON export -> artifact_build/real_trades_export.json")


if __name__ == "__main__":
    main()
