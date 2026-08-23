"""
regime_combo_s22_dedup.py — 2026-08-06, 사용자 지시 후속:
  "S22 x (드로다운+듀얼SMA+HMM 3개 조합, sideways) 전략에서 같은 날짜는 표본을 1개로
   해줄 수 있어? 그리고 연 수익률과 거래당 예상 수익률을 모든 거래를 했을때랑 하루에
   1개만거래했을때를 추가로 업데이트 해줘."

ALPHA_LOG.md §11의 헤드라인 셀(S22, 판별기 조합=드로다운+듀얼SMA+HMM 과반수+강점
타이브레이크(강점=드로다운), 레짐=sideways, n=1,218, E[R]=0.832)을 재현하되:
  (1) 진입일 기준 유니크 날짜 수(중복 종목/동일날짜 트레이드를 1건으로 셀 때 표본)
  (2) "모든 거래"(하루에 여러 종목 동시진입 허용) vs "하루 1거래만"(같은 날 여러 종목이
      신호를 냈어도 그중 1개만, 알파벳순 첫 종목 — 결과를 보고 고르는 게 아니라 사전에
      정할 수 있는 임의 규칙, 룩어헤드 없음) 두 시나리오의 연 수익률/거래당 예상수익률

새 백테스트 없음 — `new_strategies_trades.pkl`의 S22(stop=7.5%, RR=4:1) 트레이드 +
`regime_alt_labels_US.csv`(§4-12) 재사용.

**연 수익률 방법론 caveat**: `new_strategies_trades.pkl`에 저장된 실제 포트폴리오
equity curve는 S22의 "모든" 트레이드(레짐 필터 없음) 기준이라, 이 레짐필터링된
부분집합만의 실제 동시보유·자본제약 반영 equity curve는 없다. 대신 "그 날짜의
시작자본 대비 risk_pct(1%)를 그 날 진입한 각 트레이드에 동일하게 배분해 동시
적용"하는 일별 복리 근사를 쓴다 — `trade_frequency_analysis.py`가 이미 폐기한
"트레이드 단위 순차 복리"(다른 트레이드 보유기간과 무관하게 트레이드 개수만큼
곱하는 것)보다는 현실적이지만, 보유기간 중 자본이 실제로 묶여있는 효과까지는
반영 못하는 근사치임을 명시.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import engine as eng
from analyze_new_strategies import trade_return_pct

pd.set_option("display.width", 160)

RISK_PCT = eng.DEFAULT_RISK_PCT  # 0.01, 프로젝트 기본값(CLAUDE.md §3-7 sweep 변수, 여기선 기준값)
COMBO = ["drawdown", "dual_sma", "hmm"]
PRIMARY = "drawdown"  # ALPHA_LOG.md §11 Part B에서 S22에 대해 단독성적 최고였던 판별기
TARGET_LEVEL = "sideways"


def row_majority(vals: list[str]) -> str | None:
    from collections import Counter
    vals = [v for v in vals if isinstance(v, str) and pd.notna(v)]
    if not vals:
        return None
    counts = Counter(vals)
    label, n = counts.most_common(1)[0]
    return label if n > len(vals) / 2 else None


def day_compound_cagr(dates: pd.Series, r_multiples: pd.Series, risk_pct: float) -> dict:
    """dates에 중복(같은 날 여러 트레이드) 있어도 됨 — 같은 날은 그 날 시작자본 기준으로
    risk_pct씩 동시배분해 하루치 수익을 합산 후 그 날 한 번만 복리."""
    df = pd.DataFrame({"date": pd.to_datetime(dates), "r": r_multiples}).sort_values("date")
    daily = df.groupby("date")["r"].sum() * risk_pct  # 그 날 자본 대비 수익률
    capital = 100_000.0
    curve = []
    for d, ret in daily.items():
        capital *= (1 + ret)
        curve.append((d, capital))
    eq = pd.Series([c for _, c in curve], index=[d for d, _ in curve])
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else float("nan")
    peak = eq.cummax()
    mdd = float(((eq - peak) / peak).min())
    return {
        "years_span": round(years, 2), "cagr": cagr,
        "total_return": eq.iloc[-1] / eq.iloc[0] - 1, "mdd": mdd,
        "final_capital": eq.iloc[-1],
    }


def main():
    labels = pd.read_csv("regime_alt_labels_US.csv", index_col=0, parse_dates=True)
    label_cols = {"orig": "orig_sma200_adx_c5", "drawdown": "drawdown_20_20_c5",
                  "dual_sma": "dual_sma50_200_c5", "hmm": "hmm3_c5", "breadth": "breadth_sp500_c5"}
    labels = labels[[label_cols[c] for c in COMBO]].rename(columns={label_cols[c]: c for c in COMBO})
    labels["majority"] = labels[COMBO].apply(lambda r: row_majority(list(r)), axis=1)
    tie_mask = labels["majority"].isna()
    labels.loc[tie_mask, "majority"] = labels.loc[tie_mask, PRIMARY]

    print("new_strategies_trades.pkl 로딩 중 (197MB)...")
    with open("new_strategies_trades.pkl", "rb") as f:
        by_key = pickle.load(f)
    entry = by_key[("S22", 0.075, 4.0)]
    trades = entry["trades"]

    rows = []
    for t in trades:
        entry_date = pd.Timestamp(t.entry_date)
        if entry_date not in labels.index:
            prior = labels.index[labels.index <= entry_date]
            if len(prior) == 0:
                continue
            entry_date = prior[-1]
        lvl = labels.loc[entry_date, "majority"]
        if lvl != TARGET_LEVEL:
            continue
        rows.append({
            "symbol": t.symbol, "entry_date": pd.Timestamp(t.entry_date),
            "exit_date": pd.Timestamp(t.exit_date), "r_multiple": t.r_multiple,
            "return_pct": trade_return_pct(t), "win": t.pnl > 0,
        })
    df = pd.DataFrame(rows).sort_values(["entry_date", "symbol"]).reset_index(drop=True)
    print(f"\n필터된 트레이드(모든 거래): {len(df)}건")

    n_unique_days = df["entry_date"].nunique()
    print(f"유니크 진입일수: {n_unique_days}건  (같은 날 평균 {len(df)/n_unique_days:.2f}종목 동시진입)")

    # 하루 1거래만: 같은 날짜 그룹에서 알파벳순 첫 종목만 채택(결과 보고 고르는 게 아님)
    df_one = df.sort_values(["entry_date", "symbol"]).groupby("entry_date", as_index=False).first()
    print(f"하루 1거래만 채택 시 트레이드: {len(df_one)}건 (=유니크 진입일수와 항상 동일)")

    for label, sub in [("모든 거래", df), ("하루 1거래만", df_one)]:
        years = (sub["exit_date"].max() - sub["entry_date"].min()).days / 365.25
        n = len(sub)
        trades_per_year = n / years
        avg_return_pct = sub["return_pct"].mean()
        exp_return_pct_of_principal = sub["r_multiple"].mean() * RISK_PCT
        win_rate = sub["win"].mean()
        cagr_stats = day_compound_cagr(sub["entry_date"], sub["r_multiple"], RISK_PCT)
        print(f"\n--- {label} ---")
        print(f"  n={n}, 기간 {sub['entry_date'].min().date()}~{sub['exit_date'].max().date()} "
              f"({years:.2f}년), 연 {trades_per_year:.2f}회")
        print(f"  거래당 실제수익률(가격기준) {avg_return_pct:+.3%}, 승률 {win_rate:.1%}")
        print(f"  거래당 예상수익률(원금 대비, r_multiple x risk_pct{RISK_PCT:.0%}) {exp_return_pct_of_principal:+.3%}")
        print(f"  일별복리 근사 CAGR {cagr_stats['cagr']:+.2%} (누적 {cagr_stats['total_return']:+.1%}, "
              f"MDD {cagr_stats['mdd']:.1%}, 최종자본 ${cagr_stats['final_capital']:,.0f})")

    df.to_csv("regime_combo_s22_sideways_all_trades.csv", index=False)
    df_one.to_csv("regime_combo_s22_sideways_one_per_day.csv", index=False)
    print("\n완료.")


if __name__ == "__main__":
    main()
