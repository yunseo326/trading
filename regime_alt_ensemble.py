"""
regime_alt_ensemble.py — 2026-08-04, 사용자 지시("보류한 부분과 일치시 실험을 해줄래?",
ALPHA_LOG.md §4-11 결론 후속: "세 방식(원본/드로다운/듀얼SMA)이 서로 다른 실패 모드를
가지니, 하나로 대체하기보다 일치/불일치를 확신도 신호로 쓰는 앙상블을 시도해보자").

`regime_alt_diagnostic.py`(§4-12)가 저장한 `regime_alt_labels_US.csv`의 confirm_days=5
라벨 4종(원본 SMA200+ADX, 드로다운20/20, 듀얼SMA50/200, 시장폭 breadth)으로 매일
"몇 개가 같은 라벨에 동의하는가"(합의도)를 계산하고, `survivor_trades.pkl`(US 생존
11개 전략, §4-5와 동일 원자료)의 트레이드를 진입일 합의도로 태깅해 **"레짐 판정이
전원일치인 날 진입한 트레이드가, 판정이 갈리는 날 진입한 트레이드보다 E[R]이 실제로
더 좋은가"**를 검정.

HMM(`hmm3_c5`)은 의도적으로 앙상블에서 제외 — §4-12 진단에서 원본과의 일치율이 US
80.4%/KR 47.2%(사실상 무작위 수준)로 나타나 확신도 신호에 잡음만 보탤 뿐이라고 판단
(ALPHA_LOG.md §4-12에 근거 기록).

새 백테스트 없음 — 기존 CSV/pickle 재사용.
"""
from __future__ import annotations

import pickle
from collections import Counter

import numpy as np
import pandas as pd

MIN_SAMPLE = 30  # engine.MIN_SAMPLE_OOS와 동일 (ALPHA_LOG.md §1)

LABEL_COLS = ["orig_sma200_adx_c5", "drawdown_20_20_c5", "dual_sma50_200_c5", "breadth_sp500_c5"]


def build_consensus(labels_path: str = "regime_alt_labels_US.csv") -> pd.DataFrame:
    df = pd.read_csv(labels_path, index_col=0, parse_dates=True)
    df = df[LABEL_COLS]

    def _row_consensus(row):
        vals = [v for v in row if isinstance(v, str) and v not in ("nan",) and pd.notna(v)]
        if not vals:
            return pd.Series({"n_defined": 0, "majority_label": None, "n_agree": 0, "unanimous": False})
        counts = Counter(vals)
        majority_label, n_agree = counts.most_common(1)[0]
        return pd.Series({
            "n_defined": len(vals),
            "majority_label": majority_label,
            "n_agree": n_agree,
            "unanimous": n_agree == len(vals),
        })

    consensus = df.apply(_row_consensus, axis=1)
    consensus["agree_frac"] = consensus["n_agree"] / consensus["n_defined"].replace(0, np.nan)
    return consensus


def tag_and_summarize(consensus: pd.DataFrame, trades_path: str = "survivor_trades.pkl") -> pd.DataFrame:
    with open(trades_path, "rb") as f:
        by_strategy = pickle.load(f)

    rows = []
    for strategy, trades in by_strategy.items():
        for t in trades:
            entry_date = pd.Timestamp(t.entry_date)
            if entry_date not in consensus.index:
                # nearest prior trading day the consensus table actually has
                prior = consensus.index[consensus.index <= entry_date]
                if len(prior) == 0:
                    continue
                entry_date = prior[-1]
            row = consensus.loc[entry_date]
            if row["n_defined"] == 0:
                continue
            rows.append({
                "strategy": strategy,
                "entry_date": entry_date,
                "r_multiple": t.r_multiple,
                "majority_label": row["majority_label"],
                "unanimous": bool(row["unanimous"]),
                "agree_frac": row["agree_frac"],
                "n_defined": row["n_defined"],
            })
    tagged = pd.DataFrame(rows)
    return tagged


def summarize(tagged: pd.DataFrame) -> pd.DataFrame:
    out = []
    for bucket_name, mask in [
        ("all_trades", pd.Series(True, index=tagged.index)),
        ("unanimous", tagged["unanimous"]),
        ("not_unanimous", ~tagged["unanimous"]),
        ("majority_bull", tagged["majority_label"] == "bull"),
        ("majority_bear", tagged["majority_label"] == "bear"),
        ("majority_sideways", tagged["majority_label"] == "sideways"),
    ]:
        sub = tagged[mask]
        n = len(sub)
        er = sub["r_multiple"].mean() if n else float("nan")
        out.append({
            "bucket": bucket_name,
            "n_trades": n,
            "E[R]": round(er, 4) if n else None,
            "min_sample_ok(n>=30)": n >= MIN_SAMPLE,
        })
    return pd.DataFrame(out)


def per_strategy_unanimous_vs_not(tagged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy, g in tagged.groupby("strategy"):
        for bucket_name, mask in [("unanimous", g["unanimous"]), ("not_unanimous", ~g["unanimous"])]:
            sub = g[mask]
            n = len(sub)
            rows.append({
                "strategy": strategy,
                "bucket": bucket_name,
                "n_trades": n,
                "E[R]": round(sub["r_multiple"].mean(), 4) if n else None,
                "min_sample_ok(n>=30)": n >= MIN_SAMPLE,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    consensus = build_consensus()
    print("합의도 분포 (전체 기간, 일수 기준):")
    print(consensus["n_agree"].astype("Int64").value_counts(dropna=False).sort_index())
    print(f"\n유니크 majority_label 값: {consensus['majority_label'].unique()}")
    print(f"unanimous 비율: {100 * consensus['unanimous'].mean():.1f}%")
    consensus.to_csv("regime_alt_consensus_US.csv")

    tagged = tag_and_summarize(consensus)
    tagged.to_csv("regime_alt_tagged_trades_US.csv", index=False)
    print(f"\n태깅된 트레이드 수: {len(tagged)} (전략 {tagged['strategy'].nunique()}개)")

    summary = summarize(tagged)
    print("\n-- 합의도별 E[R] (전체 전략 풀링) --")
    print(summary.to_string(index=False))
    summary.to_csv("regime_alt_ensemble_summary_US.csv", index=False)

    per_strat = per_strategy_unanimous_vs_not(tagged)
    print("\n-- 전략별 unanimous vs not_unanimous E[R] --")
    print(per_strat.to_string(index=False))
    per_strat.to_csv("regime_alt_ensemble_per_strategy_US.csv", index=False)
