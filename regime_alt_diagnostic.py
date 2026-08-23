"""
regime_alt_diagnostic.py — 2026-08-04, 사용자 지시("다른 기준이 있나 찾아보라는 거였어" →
"보류한 부분과 일치시 실험을 해줄래?", CLAUDE.md §8 "더 나은 판별 규칙이 있는지 조사"의 계속).

기존 `data.classify_regime`(SMA200 방향 + ADX chop 필터, confirm_days=5로 확정방지)
대비, 조사한 4개 대안을 §4-4와 같은 방법론(세그먼트 안정성 + 원본과의 일치율 + 알려진
위기구간 라벨 육안검증)으로 비교:
  - `classify_regime_drawdown` (20%/20% 사이클 데이팅)
  - `classify_regime_dual_sma` (골든/데드크로스를 진입 트리거가 아니라 레짐 필터로)
  - `classify_regime_breadth` (시장폭 — S&P500 구성종목의 % above 200SMA, US만 — KR은
    KOSPI+KOSDAQ 전량 히스토리 신규 fetch 비용이 커서 이번 라운드는 US만)
  - `classify_regime_hmm` (Gaussian HMM, walk-forward-safe 주기적 재학습)

breadth 유니버스는 `scratch_fetch_breadth_universe.py`가 미리 받아둔
`breadth_universe_close_panel.parquet`(S&P500 497종목, 2007-2024)를 재사용.

라벨 시리즈 자체를 `regime_alt_labels_{market}.csv`로도 저장 — 후속 앙상블/일치도
실험(`regime_alt_ensemble.py`)이 재계산 없이 그대로 재사용.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import data as dt

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def segment_stats(label: pd.Series) -> dict:
    label = label.dropna()
    if label.empty:
        return {"n_segments": 0}
    change = label.ne(label.shift(1))
    seg_id = change.cumsum()
    lengths = label.groupby(seg_id).size()
    short = lengths <= 7
    return {
        "n_segments": len(lengths),
        "median_days": lengths.median(),
        "mean_days": round(lengths.mean(), 1),
        "min_days": lengths.min(),
        "max_days": lengths.max(),
        "pct_segments_le7d": round(100 * short.mean(), 1),
        "pct_days_in_le7d_seg": round(100 * lengths[short].sum() / lengths.sum(), 1),
    }


def agreement(a: pd.Series, b: pd.Series) -> float:
    """% of days where both are defined AND both say bull, both say bear, or
    one says sideways/other's-not-directly-comparable label is excluded —
    here we only compare the bull/bear axis (dual_sma has no sideways)."""
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    joined = joined[joined["a"].isin(["bull", "bear"]) & joined["b"].isin(["bull", "bear"])]
    if joined.empty:
        return float("nan")
    return round(100 * (joined["a"] == joined["b"]).mean(), 1)


EVENT_DATES = {
    "2008-10-15 (GFC 패닉)": "2008-10-15",
    "2009-03-09 (GFC 바닥)": "2009-03-09",
    "2020-03-23 (COVID 바닥)": "2020-03-23",
    "2022-06-16 (2022 약세장 1차 저점)": "2022-06-16",
    "2022-10-13 (2022 약세장 최종 저점)": "2022-10-13",
    "2023-07-31 (2023 강세장)": "2023-07-31",
    "2024-03-01 (2024 강세장)": "2024-03-01",
}


BREADTH_PANEL_PATH = Path("breadth_universe_close_panel.parquet")


def run(market: str, symbol: str, start: str, end: str, include_breadth: bool = False):
    print(f"\n{'=' * 70}\n{market} ({symbol}, {start}~{end})\n{'=' * 70}")
    index_df = dt.fetch_ohlcv(symbol, start=start, end=end)

    orig = dt.classify_regime(index_df, confirm_days=5)["trend_label"]
    dd = dt.classify_regime_drawdown(index_df, confirm_days=0)["trend_label"]
    dd5 = dt.classify_regime_drawdown(index_df, confirm_days=5)["trend_label"]
    dsma = dt.classify_regime_dual_sma(index_df, confirm_days=0)["trend_label"]
    dsma5 = dt.classify_regime_dual_sma(index_df, confirm_days=5)["trend_label"]
    print("  fitting HMM (periodic refit, causal decode)...")
    hmm = dt.classify_regime_hmm(index_df, confirm_days=0)["trend_label"]
    hmm5 = dt.classify_regime_hmm(index_df, confirm_days=5)["trend_label"]

    rows = {
        "orig_sma200_adx_c5": orig,
        "drawdown_20_20_c0": dd,
        "drawdown_20_20_c5": dd5,
        "dual_sma50_200_c0": dsma,
        "dual_sma50_200_c5": dsma5,
        "hmm3_c0": hmm,
        "hmm3_c5": hmm5,
    }

    if include_breadth and BREADTH_PANEL_PATH.exists():
        panel = pd.read_parquet(BREADTH_PANEL_PATH)
        universe = {sym: panel[[sym]].rename(columns={sym: "close"}).assign(
            open=panel[sym], high=panel[sym], low=panel[sym], volume=1.0).dropna()
            for sym in panel.columns}
        breadth = dt.classify_regime_breadth(universe, index_df, confirm_days=0)
        breadth5 = dt.classify_regime_breadth(universe, index_df, confirm_days=5)
        rows["breadth_sp500_c0"] = breadth["trend_label"]
        rows["breadth_sp500_c5"] = breadth5["trend_label"]
        print(f"  breadth: {breadth['n_valid'].iloc[-1]:.0f} names valid on last day")

    stats = pd.DataFrame({k: segment_stats(v) for k, v in rows.items()}).T
    stats.index.name = "method"
    print("\n-- 세그먼트 안정성 --")
    print(stats)

    agree_rows = []
    print("\n-- 원본(orig) 대비 bull/bear 축 일치율(%) --")
    for k, v in rows.items():
        if k == "orig_sma200_adx_c5":
            continue
        pct = agreement(orig, v)
        print(f"  {k:22s} {pct}")
        agree_rows.append({"method": k, "agreement_vs_orig_pct": pct})
    agree_df = pd.DataFrame(agree_rows)

    print("\n-- 알려진 위기/강세 구간 라벨 (당일 확정 라벨, NaN=워밍업/미확정) --")
    ev = pd.DataFrame(index=list(EVENT_DATES.keys()), columns=list(rows.keys()))
    for name, date in EVENT_DATES.items():
        ts = pd.Timestamp(date)
        for k, v in rows.items():
            asof = v.loc[:ts]
            ev.loc[name, k] = asof.iloc[-1] if not asof.empty else None
    print(ev)

    stats.to_csv(f"regime_alt_stability_{market}.csv")
    agree_df.to_csv(f"regime_alt_agreement_{market}.csv", index=False)
    ev.to_csv(f"regime_alt_eventcheck_{market}.csv")
    labels_df = pd.DataFrame(rows)
    labels_df.to_csv(f"regime_alt_labels_{market}.csv")
    return stats, ev, labels_df


if __name__ == "__main__":
    run("US", "US500", "2007-01-01", "2024-12-31", include_breadth=True)
    run("KR", "KS11", "2010-01-01", "2024-12-31", include_breadth=False)
