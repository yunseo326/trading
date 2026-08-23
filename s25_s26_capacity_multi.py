"""
s25_s26_capacity_multi.py — 2026-08-08, 사용자 지시: "하루 1거래를 풀고 총
5개,10,15개로 조건을 바꿔보자. 하루에 5,10,15개까지 매수할 수 있지만
보유하고 있는 종목이 5,10,15개를 넘어가면 안되는거야. 기존 종목을 바꾸는
조건을 지금처럼 시가총액, 손익비, 수익률, 시간, 변수의 극단값으로 진행."

`s25_s26_capacity.py`(단일슬롯, §12-2)의 후보 생성 로직을 그대로 재사용하고,
`regime_combo_s22_capacity.py`(4슬롯, §11-2/§11-3)의 "선택(빈 슬롯 채우기)+
교체(꽉 찼을 때 최악 보유종목 1개 축출)" 프레임을 max_positions=5/10/15로
일반화했다. 원본은 교체기준이 time/pnl 2개뿐이었는데, 이번엔 사용자가 5개를
전부 요청해 신규 2개(mktcap/extreme를 "축출" 방향으로, returnpct를 신규)를
추가 구현:

  선택(그날 빈 슬롯을 채울 후보 랭킹): alphabetical / extreme / mktcap
  교체(꽉 찼을 때 보유종목 중 "가장 약한" 1개를 골라 축출 — 하루 최대 1회,
       §11-2와 동일한 설계상 단순화):
    - none      : 축출 안 함(빈 슬롯 없으면 그날 후보는 스킵)
    - mktcap    : 보유종목 중 거래대금(시가총액 근사) 최소인 것 축출
    - pnl(손익비): 보유종목 중 현재 평가손익(R-multiple, mark-to-market) 최저인 것
    - returnpct(수익률): 보유종목 중 현재 평가수익률(%, R-정규화 안 한 순수
                 가격수익률) 최저인 것 — "손익비"(R-multiple, 스탑거리로 정규화)와
                 다른 축으로 사용자가 명시적으로 구분 요청
    - time      : 가장 오래 보유한 것
    - extreme   : 진입시점 극단값 점수가 가장 낮은 것
  (축출 후보로 뽑힌 종목보다 새로 담을 후보가 실제로 "더 나은지"는 별도로
  확인하지 않는다 — §11-2 원본과 동일하게 "슬롯이 찼는데 새 후보가 있으면
  가장 약한 보유종목을 내주고 담는다"는 단순 정책, 그날 최선의 후보 1개만).

캐피털/체결 관례: `regime_combo_s22_capacity.mark_to_market_r` 그대로 재사용,
신규 `mark_to_market_return_pct`(같은 비용모델, R-정규화 없는 순수 % 버전) 추가.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import data as dt
from regime_combo_s22_capacity import mark_to_market_r, RISK_PCT, INITIAL_CAPITAL, US_COSTS
from s25_s26_capacity import build_candidates, RANK_KEYS

pd.set_option("display.width", 160)


def mark_to_market_return_pct(entry_price: float, today_close: float) -> float:
    exit_fill = today_close * (1 - US_COSTS["slippage"])
    net_proceeds = exit_fill * (1 - US_COSTS["commission"] - US_COSTS["sell_tax"])
    cost_basis = entry_price * (1 + US_COSTS["commission"])
    return net_proceeds / cost_basis - 1


def pick_evict(open_positions: dict, rotation: str, date: pd.Timestamp, close_cache: dict) -> str | None:
    if rotation == "mktcap":
        return min(open_positions, key=lambda s: open_positions[s]["mktcap_proxy"])
    if rotation == "time":
        return min(open_positions, key=lambda s: open_positions[s]["entry_date"])
    if rotation == "extreme":
        return min(open_positions, key=lambda s: open_positions[s]["score"])
    if rotation == "pnl":
        def mtm_r(s):
            px = close_cache[s].get(date, np.nan)
            if pd.isna(px):
                return np.inf
            return mark_to_market_r(open_positions[s]["entry_price"], open_positions[s]["stop_level"], px)
        return min(open_positions, key=mtm_r)
    if rotation == "returnpct":
        def mtm_ret(s):
            px = close_cache[s].get(date, np.nan)
            if pd.isna(px):
                return np.inf
            return mark_to_market_return_pct(open_positions[s]["entry_price"], px)
        return min(open_positions, key=mtm_ret)
    raise ValueError(rotation)


def simulate_multi_slot(candidates_by_day: dict[pd.Timestamp, list[dict]], dfs: dict[str, pd.DataFrame],
                        master_dates: pd.DatetimeIndex, selection: str, rotation: str,
                        max_positions: int) -> dict:
    close_cache = {sym: df["close"] for sym, df in dfs.items()}
    capital = INITIAL_CAPITAL
    open_positions: dict[str, dict] = {}
    trade_log = []

    for date in master_dates:
        for sym in list(open_positions):
            pos = open_positions[sym]
            if pos["exit_date_natural"] == date:
                pnl = pos["risk_dollars"] * pos["r_multiple_natural"]
                capital += pnl
                trade_log.append({"symbol": sym, "entry_date": pos["entry_date"], "exit_date": date,
                                  "r_multiple": pos["r_multiple_natural"], "exit_reason": "natural",
                                  "entry_price": pos["entry_price"], "stop_level": pos["stop_level"],
                                  "pnl_dollars": pnl, "risk_dollars": pos["risk_dollars"]})
                del open_positions[sym]

        cands = candidates_by_day.get(date)
        if not cands:
            continue
        ranked = sorted(cands, key=RANK_KEYS[selection])
        rotated_today = False

        for c in ranked:
            if c["symbol"] in open_positions:
                continue
            free_slots = max_positions - len(open_positions)
            if free_slots > 0:
                risk_dollars = capital * RISK_PCT
                open_positions[c["symbol"]] = dict(
                    entry_date=date, entry_price=c["entry_price"], stop_level=c["stop_level"],
                    exit_date_natural=c["exit_date_natural"], r_multiple_natural=c["r_multiple_natural"],
                    score=c["score"], mktcap_proxy=c["mktcap_proxy"], risk_dollars=risk_dollars)
                continue
            if rotation == "none" or rotated_today or not open_positions:
                break
            evict_sym = pick_evict(open_positions, rotation, date, close_cache)
            if evict_sym is None:
                break
            epos = open_positions[evict_sym]
            px = close_cache[evict_sym].get(date, np.nan)
            if pd.isna(px):
                break
            r_mtm = mark_to_market_r(epos["entry_price"], epos["stop_level"], px)
            evict_pnl = epos["risk_dollars"] * r_mtm
            capital += evict_pnl
            trade_log.append({"symbol": evict_sym, "entry_date": epos["entry_date"], "exit_date": date,
                              "r_multiple": r_mtm, "exit_reason": f"rotated_out({rotation})",
                              "entry_price": epos["entry_price"], "stop_level": epos["stop_level"],
                              "pnl_dollars": evict_pnl, "risk_dollars": epos["risk_dollars"]})
            del open_positions[evict_sym]
            risk_dollars = capital * RISK_PCT
            open_positions[c["symbol"]] = dict(
                entry_date=date, entry_price=c["entry_price"], stop_level=c["stop_level"],
                exit_date_natural=c["exit_date_natural"], r_multiple_natural=c["r_multiple_natural"],
                score=c["score"], mktcap_proxy=c["mktcap_proxy"], risk_dollars=risk_dollars)
            rotated_today = True

    for sym, pos in open_positions.items():
        pnl = pos["risk_dollars"] * pos["r_multiple_natural"]
        capital += pnl
        trade_log.append({"symbol": sym, "entry_date": pos["entry_date"], "exit_date": pos["exit_date_natural"],
                          "r_multiple": pos["r_multiple_natural"], "exit_reason": "natural(end-of-sim)",
                          "entry_price": pos["entry_price"], "stop_level": pos["stop_level"],
                          "pnl_dollars": pnl, "risk_dollars": pos["risk_dollars"]})

    log_df = pd.DataFrame(trade_log).sort_values("entry_date")
    first, last = log_df["entry_date"].min(), log_df["exit_date"].max()
    years = (last - first).days / 365.25
    cagr = (capital / INITIAL_CAPITAL) ** (1 / years) - 1 if years > 0 else np.nan
    return {
        "n_trades": len(log_df), "years": years, "trades_per_year": len(log_df) / years,
        "avg_r": log_df["r_multiple"].mean(), "win_rate": (log_df["r_multiple"] > 0).mean(),
        "final_capital": capital, "cagr": cagr,
        "n_rotated_out": int(log_df["exit_reason"].str.startswith("rotated_out").sum()),
        "log": log_df,
    }


def main():
    idx = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31")
    master_dates = idx.index

    selections = [("alphabetical", "알파벳순"), ("extreme", "변수극단값"), ("mktcap", "시가총액proxy")]
    rotations = [("none", "교체안함"), ("mktcap", "시가총액기준"), ("pnl", "손익비기준"),
                ("returnpct", "수익률기준"), ("time", "시간기준"), ("extreme", "극단값기준")]
    capacities = [5, 10, 15]

    all_rows = []
    for strategy in ["S25", "S26"]:
        candidates_by_day, dfs = build_candidates(strategy)
        for cap in capacities:
            for sel_key, sel_label in selections:
                for rot_key, rot_label in rotations:
                    r = simulate_multi_slot(candidates_by_day, dfs, master_dates, sel_key, rot_key, cap)
                    print(f"[{strategy}] slots={cap} 선택={sel_label} x 교체={rot_label}: "
                         f"n={r['n_trades']}, 연{r['trades_per_year']:.1f}회, 승률{r['win_rate']:.1%}, "
                         f"평균R{r['avg_r']:+.3f}, CAGR{r['cagr']:+.2%}, 교체{r['n_rotated_out']}건", flush=True)
                    all_rows.append({
                        "strategy": strategy, "max_positions": cap, "selection": sel_label, "rotation": rot_label,
                        "n_trades": r["n_trades"], "trades_per_year": round(r["trades_per_year"], 1),
                        "win_rate": round(r["win_rate"], 3), "avg_r": round(r["avg_r"], 3),
                        "cagr": round(r["cagr"], 4), "final_capital": round(r["final_capital"], 0),
                        "n_rotated_out": r["n_rotated_out"],
                    })
                    r["log"].to_csv(f"s25_s26_capacity_multi_{strategy}_{cap}_{sel_key}_{rot_key}.csv", index=False)

    summary = pd.DataFrame(all_rows)
    summary.to_csv("s25_s26_capacity_multi_grid_summary.csv", index=False)
    print("\n=== 전략x슬롯수별 최고/최저 CAGR ===")
    for (strategy, cap), g in summary.groupby(["strategy", "max_positions"]):
        best = g.loc[g["cagr"].idxmax()]
        worst = g.loc[g["cagr"].idxmin()]
        print(f"{strategy} (slots={cap}): 최고 {best['selection']}x{best['rotation']} {best['cagr']:+.2%} | "
             f"최저 {worst['selection']}x{worst['rotation']} {worst['cagr']:+.2%}")
    print("\n완료.")


if __name__ == "__main__":
    main()
