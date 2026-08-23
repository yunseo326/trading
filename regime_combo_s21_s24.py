"""
regime_combo_s21_s24.py — 2026-08-06, 사용자 지시:
  "1. S21~S24전략을 이 6개 판별기와 같이 적용했을때 결과를 아티팩트에 표시해줘.
   2. 6개 전략을 한번에 섞지말고 2~4개 사이로 섞어서 국면판단을 시도하되 두개다
      강세장일때 강세장을 판단하는게 아니라 과반수거나 1개의 전략의 장점을 활용하는
      방법으로 백테스트 해볼래?"

대상 4개 전략은 §8/§9와 동일하게 `new_strategies_trades.pkl`의 전략별 최고 E[R]
그리드 설정 1개씩만 사용(새 백테스트 없음). "6개 판별기"는 아티팩트 01절 기준
원본(SMA200+ADX)/드로다운(20/20)/듀얼SMA(50/200)/시장폭(breadth)/HMM(3상태)/
합의 앙상블(원본+드로다운+듀얼SMA+시장폭 4개 중 과반) — `regime_alt_labels_US.csv`
(confirm_days=5 확정 라벨, §4-12 산출물)를 재사용.

Part A: 6개 판별기 각각 단독으로 S21-S24 트레이드를 태깅 → 전략×판별기×레짐(3단계)
  E[R]/승률/표본수 매트릭스.
Part B: 5개 "기본" 판별기(HMM 포함, 앙상블 자체는 조합 재료에서 제외 — 이미 4개
  합성물이라 다시 섞으면 이중가중) 중 2/3/4개를 뽑는 모든 조합(C(5,2)+C(5,3)+C(5,4)
  = 10+10+5 = 25개)에 대해 "과반수" 라벨을 만들고(짝수 조합은 동률이면 무판정),
  전략별로 표본(n>=30) 통과 레짐 중 최고 E[R] 레짐을 찾아 조합을 랭킹.
"""
from __future__ import annotations

import itertools
import pickle
from collections import Counter

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

MIN_SAMPLE = 30
LEVELS = ["bear", "sideways", "bull"]

BASE_COLS = {
    "orig": "orig_sma200_adx_c5",
    "drawdown": "drawdown_20_20_c5",
    "dual_sma": "dual_sma50_200_c5",
    "hmm": "hmm3_c5",
    "breadth": "breadth_sp500_c5",
}

BEST_CONFIG = {
    "S21": (0.10, 1.0),
    "S22": (0.075, 4.0),
    "S23": (0.075, 4.0),
    "S24": (0.05, 3.0),
}


def _row_majority(vals: list[str]) -> str | None:
    vals = [v for v in vals if isinstance(v, str) and pd.notna(v)]
    if not vals:
        return None
    counts = Counter(vals)
    label, n = counts.most_common(1)[0]
    if n > len(vals) / 2:
        return label
    return None


def build_joined_trades() -> pd.DataFrame:
    labels = pd.read_csv("regime_alt_labels_US.csv", index_col=0, parse_dates=True)
    labels = labels[list(BASE_COLS.values())].rename(columns={v: k for k, v in BASE_COLS.items()})

    # 4-way consensus ensemble (orig+drawdown+dual_sma+breadth, HMM excluded — §4-12/06절 근거)
    ens_cols = ["orig", "drawdown", "dual_sma", "breadth"]
    labels["ensemble4"] = labels[ens_cols].apply(lambda r: _row_majority(list(r)), axis=1)

    print("new_strategies_trades.pkl 로딩 중 (197MB, 시간 걸림)...")
    with open("new_strategies_trades.pkl", "rb") as f:
        by_key = pickle.load(f)

    rows = []
    for strategy, (stop_pct, rr) in BEST_CONFIG.items():
        entry = by_key.get((strategy, stop_pct, rr))
        if entry is None:
            print(f"WARNING: {strategy} stop={stop_pct} rr={rr} 키 없음")
            continue
        trades = entry["trades"] if isinstance(entry, dict) else entry
        for t in trades:
            entry_date = pd.Timestamp(t.entry_date)
            if entry_date not in labels.index:
                prior = labels.index[labels.index <= entry_date]
                if len(prior) == 0:
                    continue
                entry_date = prior[-1]
            row = labels.loc[entry_date]
            rec = {"strategy": strategy, "entry_date": entry_date, "r_multiple": t.r_multiple}
            rec.update(row.to_dict())
            rows.append(rec)
    joined = pd.DataFrame(rows)
    joined.to_csv("regime_combo_s21_s24_joined.csv", index=False)
    print(f"태깅된 트레이드: {len(joined)}건")
    return joined


def part_a(joined: pd.DataFrame) -> pd.DataFrame:
    classifiers = list(BASE_COLS.keys()) + ["ensemble4"]
    rows = []
    for clf in classifiers:
        for strategy, g in joined.groupby("strategy"):
            for lvl in LEVELS:
                sub = g[g[clf] == lvl]
                n = len(sub)
                rows.append({
                    "classifier": clf, "strategy": strategy, "level": lvl,
                    "n": n,
                    "win_rate": round((sub["r_multiple"] > 0).mean(), 4) if n else None,
                    "E[R]": round(sub["r_multiple"].mean(), 4) if n else None,
                    "min_sample_ok": n >= MIN_SAMPLE,
                })
    out = pd.DataFrame(rows)
    out.to_csv("regime_combo_s21_s24_part_a.csv", index=False)
    print("\n=== Part A: 전략 x 판별기(6개) x 레짐(3단계) ===")
    piv = out.pivot_table(index=["classifier", "strategy"], columns="level", values="E[R]")
    print(piv.reindex(columns=LEVELS).to_string())
    return out


def part_b(joined: pd.DataFrame, part_a: pd.DataFrame) -> pd.DataFrame:
    """2~4개 판별기 조합. 사용자 지시: "두개다 강세장일때 강세장을 판단하는게 아니라
    과반수거나 1개의 전략의 장점을 활용하는 방법으로" — 즉 짝수 조합(2/4개)에서 전원
    일치를 요구하지 말고, (a) 홀수/짝수 불문 엄밀한 과반수(>k/2)가 있으면 그걸 쓰고,
    (b) 과반수가 없는 날(동률)은 버리지 않고 그 조합 안에서 "이 전략에 대해 단독
    성적이 가장 좋은 판별기"(Part A 결과 기반, 데이터로 정한 대표)의 그날 라벨로
    타이브레이크 — "1개의 강점을 활용"을 문자 그대로 구현.
    """
    base = list(BASE_COLS.keys())  # orig, drawdown, dual_sma, hmm, breadth
    baseline_er = joined.groupby("strategy")["r_multiple"].mean()

    # 판별기별 "단독 최고 E[R]"(Part A에서, 그 전략에 대해 최고 레짐값) — 강점 랭킹용
    solo_best = part_a.groupby(["classifier", "strategy"])["E[R]"].max().unstack("strategy")

    combo_rows = []
    for k in (2, 3, 4):
        for combo in itertools.combinations(base, k):
            combo_name = "+".join(combo)
            maj = joined[list(combo)].apply(lambda r: _row_majority(list(r)), axis=1)
            for strategy, g_idx in joined.groupby("strategy").groups.items():
                primary = max(combo, key=lambda c: solo_best.loc[c, strategy])
                sub_maj = maj.loc[g_idx].copy()
                tie_mask = sub_maj.isna()
                sub_maj[tie_mask] = joined.loc[g_idx, primary][tie_mask]
                tie_break_frac = tie_mask.mean()

                sub_r = joined.loc[g_idx, "r_multiple"]
                best_level, best_n, best_er = None, 0, None
                for lvl in LEVELS:
                    m = sub_maj == lvl
                    n = int(m.sum())
                    if n < MIN_SAMPLE:
                        continue
                    er = sub_r[m].mean()
                    if best_er is None or er > best_er:
                        best_level, best_n, best_er = lvl, n, er
                combo_rows.append({
                    "k": k, "combo": combo_name, "strategy": strategy,
                    "primary": primary,
                    "best_level": best_level,
                    "best_n": best_n,
                    "best_E[R]": round(best_er, 4) if best_er is not None else None,
                    "baseline_E[R]": round(baseline_er[strategy], 4),
                    "uplift": round(best_er - baseline_er[strategy], 4) if best_er is not None else None,
                    "tie_break_day_frac": round(tie_break_frac, 3),
                })
    out = pd.DataFrame(combo_rows)
    out.to_csv("regime_combo_s21_s24_part_b.csv", index=False)

    print("\n=== Part B: 전략별 상위 조합 (2~4개 판별기, 과반수+강점 타이브레이크, n>=30 통과 최고 레짐 기준) ===")
    for strategy, g in out.groupby("strategy"):
        g_ok = g.dropna(subset=["best_E[R]"]).sort_values("best_E[R]", ascending=False)
        print(f"\n-- {strategy} (baseline E[R]={baseline_er[strategy]:.4f}) top 8 --")
        print(g_ok.head(8)[["combo", "k", "primary", "best_level", "best_n", "best_E[R]", "uplift", "tie_break_day_frac"]].to_string(index=False))
    return out


def main():
    joined = build_joined_trades()
    pa = part_a(joined)
    part_b(joined, pa)
    print("\n완료.")


if __name__ == "__main__":
    main()
