"""
analyze_s25_s26_priority.py — 2026-08-08, 사용자 지시 "s25,s26이 이것만 하루에
1거래시 우선순위시도해줘": S25/S26 두 전략만 놓고, 같은 날 둘 다(또는 둘 중
하나) 신호를 낼 때 "하루 1거래" 슬롯을 누가 가져갈지 우선순위 규칙별로
비교한다. §11-1/§12의 `day_compound_cagr`(알파벳순 임의 타이브레이크) 방법론을
그대로 재사용하되, 이번엔 "전략 무관 알파벳순"뿐 아니라 "전략별 우선순위"도
추가해 비교한다.

canonical 셀(stop=7.5%, RR=2:1) 트레이드 사용 — S25/S26 개별 분석(ALPHA_LOG.md
§12)과 같은 기준점.

**우선순위 규칙 4가지**(전부 사전에 정할 수 있는 규칙, 결과를 보고 고르지 않음
— 룩어헤드 없음):
1. symbol_alpha    — 전략 구분 없이 그날 신호 낸 종목 전체를 알파벳순, 1등만
   (기존 §11-1/§12 방식을 S25+S26 합친 풀에 그대로 적용한 기준선)
2. s25_first       — 그날 S25가 신호를 냈으면 무조건 S25(복수면 알파벳순 1등),
   S25가 없을 때만 S26
3. s26_first       — 반대(S26 우선)
4. trailing_er_first — **정적이 아니라 동적** 우선순위: 그날짜 시점까지
   "이미 청산이 끝난"(exit_date < 그날, 룩어헤드 없음) 트레이드만으로 최근
   180일 트레일링 평균 R-multiple을 전략별로 계산, 더 높은 쪽을 그날의
   우선순위로 채택(둘 다 트레일링 표본이 없으면 알파벳순 폴백). "최근 실제로
   더 잘 되고 있는 전략에 슬롯을 준다"는 실전형 규칙 — s25_first/s26_first
   (계속 고정)와 달리 국면에 따라 우선순위가 뒤바뀔 수 있음.
"""
from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd

from analyze_new4_strategies import trade_return_pct, day_compound_cagr

warnings.filterwarnings("ignore")

CANONICAL = (0.075, 2.0)
RISK_PCT = 0.01


def load_pool() -> pd.DataFrame:
    with open("s25_s26_trades.pkl", "rb") as f:
        grid = pickle.load(f)
    rows = []
    for strat in ("S25", "S26"):
        trades = grid[(strat, *CANONICAL)]["trades"]
        for t in trades:
            rows.append({
                "strategy": strat, "symbol": t.symbol,
                "entry_date": pd.Timestamp(t.entry_date), "exit_date": pd.Timestamp(t.exit_date),
                "r_multiple": t.r_multiple, "return_pct": trade_return_pct(t), "win": t.pnl > 0,
            })
    return pd.DataFrame(rows).sort_values(["entry_date", "strategy", "symbol"]).reset_index(drop=True)


TRAILING_WINDOW_DAYS = 180


def _static_priority_pick(day_df: pd.DataFrame, first: str, second: str) -> pd.Series:
    primary = day_df[day_df.strategy == first]
    pool = primary if not primary.empty else day_df[day_df.strategy == second]
    return pool.sort_values("symbol").iloc[0]


def pick_one_per_day(pool: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule != "trailing_er_first":
        picks = []
        for date, day_df in pool.groupby("entry_date"):
            if rule == "symbol_alpha":
                chosen = day_df.sort_values("symbol").iloc[0]
            elif rule == "s25_first":
                chosen = _static_priority_pick(day_df, "S25", "S26")
            elif rule == "s26_first":
                chosen = _static_priority_pick(day_df, "S26", "S25")
            else:
                raise ValueError(rule)
            picks.append(chosen)
        return pd.DataFrame(picks).reset_index(drop=True)

    # trailing_er_first: causal, only uses trades already CLOSED as of `date`
    closed = pool.sort_values("exit_date")
    picks = []
    for date, day_df in pool.groupby("entry_date"):
        window_start = date - pd.Timedelta(days=TRAILING_WINDOW_DAYS)
        trailing = closed[(closed.exit_date < date) & (closed.exit_date >= window_start)]
        er_s25 = trailing.loc[trailing.strategy == "S25", "r_multiple"].mean()
        er_s26 = trailing.loc[trailing.strategy == "S26", "r_multiple"].mean()
        if pd.isna(er_s25) and pd.isna(er_s26):
            chosen = day_df.sort_values("symbol").iloc[0]
        elif pd.isna(er_s26) or (not pd.isna(er_s25) and er_s25 >= er_s26):
            chosen = _static_priority_pick(day_df, "S25", "S26")
        else:
            chosen = _static_priority_pick(day_df, "S26", "S25")
        picks.append(chosen)
    return pd.DataFrame(picks).reset_index(drop=True)


def summarize(label: str, sub: pd.DataFrame) -> dict:
    n = len(sub)
    years = (sub["exit_date"].max() - sub["entry_date"].min()).days / 365.25
    cagr_stats = day_compound_cagr(sub["entry_date"], sub["r_multiple"], RISK_PCT)
    strat_share = sub["strategy"].value_counts(normalize=True).to_dict()
    return {
        "rule": label, "n_trades": n, "years_span": round(years, 2),
        "trades_per_year": round(n / years, 1) if years > 0 else np.nan,
        "s25_share": round(strat_share.get("S25", 0.0), 3), "s26_share": round(strat_share.get("S26", 0.0), 3),
        "win_rate": round(float(sub["win"].mean()), 3),
        "avg_return_pct_per_trade": round(float(sub["return_pct"].mean()) * 100, 3),
        "expected_return_pct_of_principal_per_trade": round(float(sub["r_multiple"].mean()) * RISK_PCT * 100, 3),
        "cagr_day_compound": round(cagr_stats["cagr"] * 100, 2),
        "total_return_pct": round(cagr_stats["total_return"] * 100, 1),
        "mdd_pct": round(cagr_stats["mdd"] * 100, 1),
        "final_capital": round(cagr_stats["final_capital"], 0),
    }


def main():
    pool = load_pool()
    n_days_total = pool["entry_date"].nunique()
    n_days_both = pool.groupby("entry_date")["strategy"].nunique().eq(2).sum()
    print(f"S25+S26 합산 신호일: {n_days_total}일 (그중 둘 다 신호 낸 날: {n_days_both}일, "
         f"{n_days_both/n_days_total:.1%})")
    print(f"원 트레이드 수: S25={len(pool[pool.strategy=='S25'])}, S26={len(pool[pool.strategy=='S26'])}\n")

    rows = []
    for rule in ["symbol_alpha", "s25_first", "s26_first", "trailing_er_first"]:
        sub = pick_one_per_day(pool, rule)
        rows.append(summarize(rule, sub))
        sub.to_csv(f"s25_s26_priority_{rule}_trades.csv", index=False)

    result = pd.DataFrame(rows)
    result.to_csv("s25_s26_priority_comparison.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
