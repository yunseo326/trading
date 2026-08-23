"""
s25_s26_journal.py — 2026-08-08, 사용자 지시 "실제 매매일지도 만들어줘": 그리드
전체(108개 조합) 중 전략별 최고 CAGR 조합을 골라 실제 체결가/손익/보유기간이
다 보이는 매매일지를 만든다. `s25_s26_capacity_multi.simulate_multi_slot`을
그대로 재사용(로그에 entry_price/stop_level/pnl_dollars/risk_dollars 이미
포함하도록 2026-08-08에 확장됨)하고, 여기서는 파생 컬럼(청산가·보유일수·
수익률·누적자본)만 추가해 CSV로 저장한다.
"""
from __future__ import annotations

import pandas as pd

import data as dt
from s25_s26_capacity_multi import simulate_multi_slot, build_candidates, INITIAL_CAPITAL

BEST = {
    "S25": {"max_positions": 15, "selection": "mktcap", "rotation": "pnl",
           "selection_label": "시가총액proxy", "rotation_label": "손익비기준"},
    "S26": {"max_positions": 15, "selection": "alphabetical", "rotation": "none",
           "selection_label": "알파벳순", "rotation_label": "교체안함"},
}


def build_journal(strategy: str) -> pd.DataFrame:
    cfg = BEST[strategy]
    candidates_by_day, dfs = build_candidates(strategy)
    idx = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31")
    r = simulate_multi_slot(candidates_by_day, dfs, idx.index, cfg["selection"], cfg["rotation"],
                            cfg["max_positions"])
    log = r["log"].sort_values(["entry_date", "symbol"]).reset_index(drop=True)

    log["exit_price"] = log["entry_price"] + log["r_multiple"] * (log["entry_price"] - log["stop_level"])
    log["return_pct"] = log["exit_price"] / log["entry_price"] - 1
    log["holding_days"] = (pd.to_datetime(log["exit_date"]) - pd.to_datetime(log["entry_date"])).dt.days
    log["win"] = log["r_multiple"] > 0
    log["shares"] = log["risk_dollars"] / (log["entry_price"] - log["stop_level"]).abs()
    log["strategy"] = strategy

    # capital right AFTER each trade closes, in chronological exit order (matches sim's running capital)
    by_exit = log.sort_values("exit_date")
    capital = INITIAL_CAPITAL
    caps = []
    for pnl in by_exit["pnl_dollars"]:
        capital += pnl
        caps.append(capital)
    by_exit = by_exit.assign(capital_after=caps)
    log = log.merge(by_exit[["symbol", "entry_date", "exit_date", "capital_after"]],
                    on=["symbol", "entry_date", "exit_date"], how="left")

    cols = ["strategy", "symbol", "entry_date", "exit_date", "holding_days", "entry_price", "exit_price",
           "shares", "return_pct", "r_multiple", "pnl_dollars", "capital_after", "win", "exit_reason"]
    return log[cols].sort_values("entry_date").reset_index(drop=True)


def main():
    frames = []
    for strategy in ["S25", "S26"]:
        cfg = BEST[strategy]
        j = build_journal(strategy)
        j.to_csv(f"s25_s26_journal_{strategy}.csv", index=False)
        print(f"[{strategy}] 매매일지 {len(j)}건 저장 (slots={cfg['max_positions']}, "
             f"선택={cfg['selection_label']}, 교체={cfg['rotation_label']})")
        print(f"  최종자본 ${j['capital_after'].iloc[-1]:,.0f}, 승률 {j['win'].mean():.1%}, "
             f"평균보유 {j['holding_days'].mean():.1f}일")
        frames.append(j)
    combined = pd.concat(frames, ignore_index=True).sort_values(["strategy", "entry_date"])
    combined.to_csv("s25_s26_journal_combined.csv", index=False)
    print(f"\n합계 {len(combined)}건 -> s25_s26_journal_combined.csv")


if __name__ == "__main__":
    main()
