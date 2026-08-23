"""
dca_ninesig_run.py — 사용자 요청(2026-07-27): "매달 10만원씩 들어오는 상황에서 TQQQ/QLD/
QQQ 적립식 투자와 9Sig 기법 투자를 다중검증으로 평가해줘".

핵심 설계 결정(QUESTIONS.md에도 기록):
  - 원화 명목값(10만원)은 쓰지 않는다. 모든 결과는 "월 적립금 1단위" 기준 배수/자금가중
    수익률로 낸다 — KRW->USD 환전 시점·환율 변동은 이 분석의 범위 밖(별도 통화리스크
    차원, 미모델링). 사용자는 실제 월 적립액(예: 10만원)을 곱해 명목 결과로 환산하면
    된다(원화 결과가 필요하면 그건 환율 가정을 추가하는 별도 요청).
  - 성과지표는 CAGR이 아니라 XIRR(자금가중수익률, letf_metrics.xirr)과 MOIC(원금 대비
    배수) — 매달 신규 현금흐름이 있는 적립식 전략엔 "시작값->끝값 1회 비교"인 CAGR이
    안 맞는다(letf_metrics.py 상단 주석 참고).
  - "다중검증"은 이 배치(ALPHA_LOG.md §7)의 기존 관례인 "롤링 윈도우 스캔"(5년 CAGR
    최선/최악)을 적립식에 맞게 확장한 것 — 적립식은 구간을 잘라 쓸 수 없으므로(그 시점
    까지 쌓인 자본 이력 자체가 시작일에 의존) 매 윈도우 시작일마다 처음부터 다시
    시뮬레이션한다(letf_metrics.rolling_window_xirr). 5년/10년 두 호라이즌으로 스캔.
  - 4개 전략(TQQQ/QLD/QQQ 적립식, 9Sig)을 "TQQQ 상장일(공통기간)"이라는 동일한 시작일
    집합에 맞춰 페어링해서 비교 가능하게 만든다(같은 롤링 윈도우 시작일마다 승률 계산).
  - 9Sig는 canonical(TQQQ60/AGG40, 분기 9%)에 더해 자율적으로 QLD 버전(저배율 대안)도
    추가(CLAUDE.md §2, "가능성 보이면 자율 시도").

출력:
  dca_ninesig_full_history_summary.csv   : 각 전략 own-inception 및 공통기간 XIRR/MOIC/MDD
  dca_ninesig_rolling_{5,10}y.csv        : 롤링 윈도우별 XIRR/MOIC (전략×시작일)
  dca_ninesig_paired_winrate.csv         : 같은 시작일 페어 기준 9Sig vs 각 DCA 승률/평균차
"""

from __future__ import annotations

import time

import pandas as pd

import letf_data as ld
import letf_engine as eng
import letf_metrics as met
import letf_strategies as st

COST = eng.DEFAULT_ROUNDTRIP_COST
CONTRIBUTION = 1.0          # 월 적립 1단위 (실제 KRW 금액은 사용자가 곱해서 환산)
CONTRIB_FREQ = "MS"         # 매달 1일 이후 첫 거래일

SYMBOLS = ["TQQQ", "QLD", "QQQ", "AGG"]


def full_history_summary(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # own-inception 기준 (S1 관례와 동일)
    for sym in ["TQQQ", "QLD", "QQQ"]:
        nav, extra = st.strategy14_recurring_dca(panel[sym], contribution=CONTRIBUTION,
                                                  contribution_freq=CONTRIB_FREQ,
                                                  cost_pct_roundtrip=COST)
        row = met.summarize_contribution_strategy(nav, extra["cashflows"], f"DCA_{sym}_since_inception")
        rows.append(row)

    for stock_col in ["TQQQ", "QLD"]:
        for scale in [False, True]:
            nav, extra = st.strategy5c_nine_sig_recurring(
                panel, stock_col=stock_col, bond_col="AGG",
                contribution=CONTRIBUTION, contribution_freq=CONTRIB_FREQ,
                cost_pct_roundtrip=COST, scale_signal_with_contributions=scale)
            tag = "scaled" if scale else "bookliteral"
            rows.append(met.summarize_contribution_strategy(
                nav, extra["cashflows"], f"9Sig_{stock_col}60_AGG40_{tag}"))

    # 공통기간(TQQQ 상장일부터) — TQQQ/9Sig와 직접 비교 가능하도록 QLD/QQQ도 같은 시작일로
    common_start = panel["TQQQ"].dropna().index[0]
    for sym in ["QLD", "QQQ"]:
        px = panel[sym].loc[common_start:]
        nav, extra = st.strategy14_recurring_dca(px, contribution=CONTRIBUTION,
                                                  contribution_freq=CONTRIB_FREQ,
                                                  cost_pct_roundtrip=COST)
        rows.append(met.summarize_contribution_strategy(nav, extra["cashflows"], f"DCA_{sym}_common_period"))

    return pd.DataFrame(rows)


def rolling_multi_validation(panel: pd.DataFrame, horizon_years: float, step_months: int) -> pd.DataFrame:
    """
    공통 시작일 집합(TQQQ 상장일부터 지금까지)에서 매 step_months마다 새 시작일을 잡아
    horizon_years년짜리 신규 적립을 처음부터 시뮬레이션 — 5개 전략 모두 같은 시작일에
    맞춰 페어링(paired comparison)이 가능하다.
    """
    common_idx = panel["TQQQ"].dropna().index

    def dca_fn(sym):
        def fn(start, end):
            px = panel[sym].loc[start:end]
            nav, extra = st.strategy14_recurring_dca(px, contribution=CONTRIBUTION,
                                                      contribution_freq=CONTRIB_FREQ,
                                                      cost_pct_roundtrip=COST)
            return nav, extra["cashflows"]
        return fn

    def ninesig_fn(stock_col, scale):
        def fn(start, end):
            sub = panel[[stock_col, "AGG"]].loc[start:end]
            nav, extra = st.strategy5c_nine_sig_recurring(sub, stock_col=stock_col, bond_col="AGG",
                                                           contribution=CONTRIBUTION,
                                                           contribution_freq=CONTRIB_FREQ,
                                                           cost_pct_roundtrip=COST,
                                                           scale_signal_with_contributions=scale)
            return nav, extra["cashflows"]
        return fn

    strategies = {
        "DCA_TQQQ": dca_fn("TQQQ"),
        "DCA_QLD": dca_fn("QLD"),
        "DCA_QQQ": dca_fn("QQQ"),
        "9Sig_TQQQ60_AGG40_bookliteral": ninesig_fn("TQQQ", False),
        "9Sig_TQQQ60_AGG40_scaled": ninesig_fn("TQQQ", True),
        "9Sig_QLD60_AGG40_bookliteral": ninesig_fn("QLD", False),
        "9Sig_QLD60_AGG40_scaled": ninesig_fn("QLD", True),
    }

    frames = []
    for label, fn in strategies.items():
        t0 = time.time()
        df = met.rolling_window_xirr(fn, common_idx, horizon_years=horizon_years, step_months=step_months)
        df["strategy"] = label
        frames.append(df)
        print(f"    {label}: {len(df)}개 윈도우, {time.time()-t0:.1f}초")

    return pd.concat(frames, ignore_index=True)


def paired_winrate(rolling_df: pd.DataFrame, horizon_label: str) -> pd.DataFrame:
    """같은 시작일(start)끼리 페어링해 9Sig가 각 순수 DCA를 이긴 윈도우 비율/평균 XIRR차."""
    pivot = rolling_df.pivot(index="start", columns="strategy", values="xirr")
    rows = []
    ninesig_cols = ["9Sig_TQQQ60_AGG40_bookliteral", "9Sig_TQQQ60_AGG40_scaled",
                    "9Sig_QLD60_AGG40_bookliteral", "9Sig_QLD60_AGG40_scaled"]
    for ninesig_col in ninesig_cols:
        for dca_col in ["DCA_TQQQ", "DCA_QLD", "DCA_QQQ"]:
            paired = pivot[[ninesig_col, dca_col]].dropna()
            if paired.empty:
                continue
            diff = paired[ninesig_col] - paired[dca_col]
            win_rate = (diff > 0).mean()
            rows.append(dict(
                horizon=horizon_label, ninesig=ninesig_col, dca=dca_col,
                n_windows=len(paired), ninesig_win_rate=win_rate,
                mean_xirr_diff=diff.mean(), median_xirr_diff=diff.median(),
                ninesig_median_xirr=paired[ninesig_col].median(),
                dca_median_xirr=paired[dca_col].median(),
            ))
    return pd.DataFrame(rows)


def main():
    print("[1/3] 데이터 다운로드...")
    panel = ld.build_panel(SYMBOLS)
    for sym in SYMBOLS:
        s = panel[sym].dropna()
        print(f"  {sym}: {s.index[0].date()} ~ {s.index[-1].date()} ({len(s)}일)")

    print("[2/3] 전체기간 요약(XIRR/MOIC)...")
    summary = full_history_summary(panel)
    summary.to_csv("dca_ninesig_full_history_summary.csv", index=False)
    print(summary[["strategy", "start", "end", "xirr", "moic", "mdd_pct"]].to_string(index=False))

    print("[3/3] 롤링 윈도우 다중검증(5년/10년 호라이즌)...")
    all_winrates = []
    for years, step in [(5, 3), (10, 6)]:
        print(f"  {years}년 호라이즌 (step={step}개월):")
        rdf = rolling_multi_validation(panel, horizon_years=years, step_months=step)
        rdf.to_csv(f"dca_ninesig_rolling_{years}y.csv", index=False)
        all_winrates.append(paired_winrate(rdf, f"{years}y"))

    pd.concat(all_winrates, ignore_index=True).to_csv("dca_ninesig_paired_winrate.csv", index=False)
    print("완료: dca_ninesig_full_history_summary.csv / dca_ninesig_rolling_{5,10}y.csv / "
          "dca_ninesig_paired_winrate.csv")


if __name__ == "__main__":
    main()
