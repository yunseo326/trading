"""
regime_combo_capacity_all.py — 2026-08-07, 사용자 지시: "s21,s23,s24도 이 백테스트를
돌려봐" (S22에 대해 실행한 regime_combo_s22_capacity.py의 3x3 선택기준x교체정책
격자를 나머지 3개 전략에도 적용).

`regime_combo_s22_capacity.py`의 시뮬레이션 엔진(simulate/RANK_KEYS/mark_to_market_r)
을 그대로 재사용하고, 전략마다 다른 부분만 이 파일에서 새로 만든다:
  1. 각 전략의 §11 헤드라인 레짐 조합(combo/강점판별기/레벨) — regime_combo_s21_s24_part_b.csv
     에서 그대로 가져옴(전략별 최고 E[R] 조합).
  2. "극단값" 점수의 정의 — 전략마다 진입조건 자체가 다르므로 그에 맞게:
       S21(RSI2+200SMA): RSI(2)가 오버솔드 문턱(5) 대비 얼마나 낮은가 (1개 지표)
       S22(RSI+ADX+IBS): §11-2/11-3과 동일(RSI/ADX/IBS 3개 지표 합산) — 재사용
       S23(12-1 모멘텀): 그 종목의 12-1 포뮬레이션 수익률 자체(높을수록 극단적 모멘텀)
       S24(52주고가근접): 52주 고가 대비 근접도(0에 가까울수록=고가에 더 가까울수록 극단적)
  3. 신호 타이밍 — S21/S22는 engine.backtest_single_name 컨벤션(시그널은 entry_date의
     "전날" 종가, 체결은 entry_date), S23/S24는 swing_screens.backtest_periodic_selection
     컨벤션(리밸런싱일 자체가 시그널이자 체결일 — entry_date 그 날의 지표값을 그대로 씀).

**중요한 구조적 차이(정직하게 명시)**: S23/S24는 RSI형 개별 진입이 아니라 월간
리밸런싱 상위 20%/근접밴드 바스켓 전략이라, 하루(리밸런싱일) 평균 동시후보가
50~70종목(S21/S22는 8~9종목)이나 된다 — 4슬롯 상한을 걸면 매달 후보의 극히
일부만 담게 되므로, "이 3x3 격자"는 S23/S24에 대해서는 "원래 브리프의 상위20%
바스켓을 그대로 산다" 전략과는 다른, "그중 4종목만 골라서 집중투자하면 어떻게
되는가"라는 별도 질문에 대한 답이라는 점을 결과 해석 시 유의해야 한다.
"""
from __future__ import annotations

import pickle
from collections import Counter

import numpy as np
import pandas as pd

import data as dt
import indicators as ind
from regime_combo_s22_capacity import RANK_KEYS, simulate, INITIAL_CAPITAL, RISK_PCT, US_COSTS

pd.set_option("display.width", 160)

MIN_SAMPLE = 30
LABEL_COLS = {"orig": "orig_sma200_adx_c5", "drawdown": "drawdown_20_20_c5",
              "dual_sma": "dual_sma50_200_c5", "hmm": "hmm3_c5", "breadth": "breadth_sp500_c5"}

# ALPHA_LOG.md §11 / regime_combo_s21_s24_part_b.csv 헤드라인 조합 그대로
STRATEGY_CONFIG = {
    "S21": dict(stop_pct=0.10, rr=1.0, combo=["orig", "drawdown", "hmm"], primary="hmm", level="bear",
                signal_lag=1, score_mode="rsi2"),
    "S23": dict(stop_pct=0.075, rr=4.0, combo=["orig", "drawdown", "dual_sma"], primary="orig", level="sideways",
                signal_lag=0, score_mode="momentum"),
    "S24": dict(stop_pct=0.05, rr=3.0, combo=["orig", "drawdown", "dual_sma", "hmm"], primary="hmm", level="sideways",
                signal_lag=0, score_mode="proximity"),
}


def row_majority(vals: list[str]) -> str | None:
    vals = [v for v in vals if isinstance(v, str) and pd.notna(v)]
    if not vals:
        return None
    counts = Counter(vals)
    label, n = counts.most_common(1)[0]
    return label if n > len(vals) / 2 else None


def build_candidates(strategy: str) -> tuple[dict[pd.Timestamp, list[dict]], dict[str, pd.DataFrame]]:
    cfg = STRATEGY_CONFIG[strategy]
    labels = pd.read_csv("regime_alt_labels_US.csv", index_col=0, parse_dates=True)
    combo = cfg["combo"]
    labels = labels[[LABEL_COLS[c] for c in combo]].rename(columns={LABEL_COLS[c]: c for c in combo})
    labels["majority"] = labels[combo].apply(lambda r: row_majority(list(r)), axis=1)
    tie_mask = labels["majority"].isna()
    labels.loc[tie_mask, "majority"] = labels.loc[tie_mask, cfg["primary"]]
    qualifying_dates = set(labels.index[labels["majority"] == cfg["level"]])
    print(f"[{strategy}] 레짐 조건({'+'.join(combo)}, {cfg['level']}) 충족일: {len(qualifying_dates)}일")

    print(f"[{strategy}] new_strategies_trades.pkl에서 ({strategy}, {cfg['stop_pct']}, {cfg['rr']}) 로딩...")
    with open("new_strategies_trades.pkl", "rb") as f:
        by_key = pickle.load(f)
    trades = by_key[(strategy, cfg["stop_pct"], cfg["rr"])]["trades"]

    raw = []
    for t in trades:
        ed = pd.Timestamp(t.entry_date)
        if ed not in labels.index:
            prior = labels.index[labels.index <= ed]
            if len(prior) == 0:
                continue
            ed = prior[-1]
        if ed in qualifying_dates:
            raw.append(t)
    print(f"[{strategy}] 후보 트레이드(레짐 필터 통과): {len(raw)}건")

    symbols = sorted({t.symbol for t in raw})
    print(f"[{strategy}] 관련 종목 {len(symbols)}개 — 캐시된 OHLCV + 지표 계산...")
    dfs: dict[str, pd.DataFrame] = {}
    scores: dict[str, pd.Series] = {}
    advs: dict[str, pd.Series] = {}
    for sym in symbols:
        df = dt.fetch_ohlcv(sym, start="2006-09-01", end="2024-12-31")
        dfs[sym] = df
        advs[sym] = ind.dollar_volume_ma(df, period=20)
        if cfg["score_mode"] == "rsi2":
            rsi2 = ind.rsi(df, 2)
            scores[sym] = ((5 - rsi2) / 5).clip(lower=0)
        elif cfg["score_mode"] == "momentum":
            close = df["close"]
            scores[sym] = close.shift(21) / close.shift(252) - 1
        elif cfg["score_mode"] == "proximity":
            close = df["close"]
            high252 = df["high"].rolling(252).max()
            scores[sym] = close / high252 - 1  # <=0, closer to 0 = closer to the high

    candidates_by_day: dict[pd.Timestamp, list[dict]] = {}
    skipped = 0
    for t in raw:
        sym, ed = t.symbol, pd.Timestamp(t.entry_date)
        df = dfs[sym]
        if ed not in df.index:
            skipped += 1
            continue
        loc = df.index.get_loc(ed)
        sig_i = loc - cfg["signal_lag"]
        if sig_i < 0:
            skipped += 1
            continue
        sc = scores[sym].iloc[sig_i]
        adv = advs[sym].iloc[sig_i]
        if pd.isna(sc):
            skipped += 1
            continue
        rec = {
            "symbol": sym, "entry_date": ed, "score": float(sc),
            "mktcap_proxy": 0.0 if pd.isna(adv) else float(adv),
            "entry_price": t.entry_price, "stop_level": t.stop_level,
            "exit_date_natural": pd.Timestamp(t.exit_date),
            "r_multiple_natural": t.r_multiple,
        }
        candidates_by_day.setdefault(ed, []).append(rec)
    print(f"[{strategy}] 점수 계산 완료 (스킵 {skipped}건, 사용 {sum(len(v) for v in candidates_by_day.values())}건)")
    return candidates_by_day, dfs


def main():
    idx = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31")
    master_dates = idx.index

    selections = [("alphabetical", "알파벳순"), ("extreme", "극단값(상위N)"), ("mktcap", "시가총액proxy(상위N)")]
    rotations = [(None, "없음"), ("time", "시간기반"), ("pnl", "손익비기반")]

    all_rows = []
    for strategy in ["S21", "S23", "S24"]:
        candidates_by_day, dfs = build_candidates(strategy)
        for sel_key, sel_label in selections:
            for rot_key, rot_label in rotations:
                r = simulate(candidates_by_day, dfs, master_dates, sel_key, rot_key, max_positions=4)
                print(f"[{strategy}] {sel_label} x {rot_label}: n={r['n_trades']}, "
                      f"연{r['trades_per_year']:.2f}회, 승률{r['win_rate']:.1%}, "
                      f"평균R{r['avg_r']:+.3f}, CAGR{r['cagr']:+.2%}, 교체{r['n_rotated_out']}건")
                all_rows.append({
                    "strategy": strategy, "selection": sel_label, "rotation": rot_label,
                    "n_trades": r["n_trades"], "trades_per_year": r["trades_per_year"],
                    "win_rate": r["win_rate"], "avg_r": r["avg_r"], "cagr": r["cagr"],
                    "final_capital": r["final_capital"], "n_rotated_out": r["n_rotated_out"],
                })

    summary = pd.DataFrame(all_rows)
    summary.to_csv("regime_combo_capacity_all_grid_summary.csv", index=False)
    print("\n=== 전체 요약 ===")
    print(summary.to_string(index=False))

    print("\n=== 전략별 최고/최저 CAGR ===")
    for strategy, g in summary.groupby("strategy"):
        best = g.loc[g["cagr"].idxmax()]
        worst = g.loc[g["cagr"].idxmin()]
        print(f"{strategy}: 최고 {best['selection']}x{best['rotation']} {best['cagr']:+.2%} | "
              f"최저 {worst['selection']}x{worst['rotation']} {worst['cagr']:+.2%}")

    print("\n완료.")


if __name__ == "__main__":
    main()
