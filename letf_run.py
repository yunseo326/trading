"""
letf_run.py — 레버리지 ETF 자산배분/로테이션 전략 배치 실행 (ALPHA_LOG.md §5).

전략 1,2,4,5,6,7,8,9를 전부 돌려서:
  - letf_equity_curves.csv     : 모든 전략의 일별 NAV(1.0 시작 지수)
  - letf_summary.csv           : 통합 요약표(전략명/기간/CAGR/누적수익률/MDD/변동성/롤링5년 등)
  - letf_s2_rotation_stats.csv / letf_s6_switch_log.csv / letf_s5_rebalance_log.csv /
    letf_s8_cycle_log.csv / letf_s9_signal_log.csv : 전략별 부가 로그
  - letf_cumulative_returns.png / letf_underwater.png : 차트

실행: python3 letf_run.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import letf_data as ld
import letf_engine as eng
import letf_metrics as met
import letf_strategies as st

COST = eng.DEFAULT_ROUNDTRIP_COST  # 왕복 0.05%

ALL_SYMBOLS = ["TQQQ", "QLD", "QQQ", "SHY", "SGOV", "UPRO", "TMF", "AGG", "VEU", "BIL"]


def run_all():
    print("[1/4] 데이터 다운로드...")
    panel = ld.build_panel(ALL_SYMBOLS)
    vix = ld.fetch_total_return("VIX", start="1990-01-01")
    cape_series = ld.fetch_shiller_cape()  # None이면 strategy9가 고정값으로 자동 폴백
    print(f"  Shiller CAPE: {'실데이터 ' + str(len(cape_series)) + '개월(마지막 ' + str(cape_series.index[-1].date()) + ')' if cape_series is not None else '가져오기 실패 -> 고정값 폴백'}")
    qqq_ohlc = ld.fetch_adjusted_ohlc("QQQ")  # 전략13(일목균형표) 전용 — 조정 고가/저가

    navs: dict[str, pd.Series] = {}
    summaries = []
    extras = {}

    def add(label, nav, extra=None):
        navs[label] = nav
        summaries.append(met.summarize(nav, label))
        if extra is not None:
            extras[label] = extra

    print("[2/4] 전략 실행...")

    # --- 전략 1: 단순 매수-보유 (자기 상장일부터 + TQQQ 상장일 공통기간) ---
    for sym in ["TQQQ", "QLD", "QQQ"]:
        nav, _ = st.strategy1_buy_hold(panel, sym)
        add(f"S1_buyhold_{sym}_since_inception", nav)

    common_start = panel["TQQQ"].dropna().index[0]  # 셋 중 가장 늦은 상장일 = TQQQ
    for sym in ["TQQQ", "QLD", "QQQ"]:
        nav, _ = st.strategy1_buy_hold(panel, sym, start=common_start)
        add(f"S1_buyhold_{sym}_common_period", nav)

    # --- 전략 2: 200일선 필터 (버퍼 없음 / +4.5%-3% 버퍼) ---
    s2_rows = []
    for lev in ["TQQQ", "QLD"]:
        for buf_label, be, bx in [("no_buffer", 0.0, 0.0), ("buffer_4.5_3", 0.045, 0.03)]:
            nav, stats = st.strategy2_ma_filter(panel, lev, buffer_enter=be, buffer_exit=bx)
            label = f"S2_ma200_{lev}_{buf_label}"
            add(label, nav)
            s2_rows.append(dict(label=label, **{k: v for k, v in stats.items()}))
    pd.DataFrame(s2_rows).to_csv("letf_s2_rotation_stats.csv", index=False)

    # --- 전략 7: 200일선 + 고정버퍼(+4%/-3%) + 배율가변 (TQQQ vs QLD 직접비교) ---
    s7_rows = []
    for lev in ["TQQQ", "QLD"]:
        nav, stats = st.strategy2_ma_filter(panel, lev, buffer_enter=0.04, buffer_exit=0.03)
        label = f"S7_ma200_buffer4_3_{lev}"
        add(label, nav)
        row = met.summarize(nav, label)
        row.update(n_rotations=stats["n_rotations"], n_whipsaws=stats["n_whipsaws"])
        s7_rows.append(row)
    pd.DataFrame(s7_rows).to_csv("letf_s7_tqqq_vs_qld_comparison.csv", index=False)

    # --- 전략 4: HFEA ---
    nav4, extra4 = st.strategy4_hfea(panel)
    add("S4_HFEA_UPRO55_TMF45", nav4, extra4)
    extra4["rolling_corr_60d"].to_csv("letf_s4_upro_tmf_rolling_corr60d.csv")
    dd4_2022 = met.max_drawdown(extra4["nav_2022"])
    pd.Series(dd4_2022).to_csv("letf_s4_2022_drawdown.csv")

    # --- 전략 5: 9Sig ---
    nav5, extra5 = st.strategy5_nine_sig(panel)
    add("S5_9Sig_TQQQ60_AGG40", nav5, extra5)
    extra5["rebalance_log"].to_csv("letf_s5_rebalance_log.csv", index=False)

    # --- 전략 6: 듀얼 모멘텀 GEM ---
    nav6, extra6 = st.strategy6_dual_momentum(panel)
    add("S6_dual_momentum_GEM", nav6, extra6)
    extra6["asset_switch_log"].to_csv("letf_s6_switch_log.csv")

    # --- 전략 8: 무한매수법 (TQQQ, +10% / +15%) ---
    tqqq_px = panel["TQQQ"].dropna()
    for target in [0.10, 0.15]:
        nav8, extra8 = st.strategy8_infinite_buying(tqqq_px, n_units=40, target_pct=target)
        label = f"S8_infinite_buying_TQQQ_target{int(target*100)}pct"
        add(label, nav8)
        row = met.summarize(nav8, label)
        for k in ["n_cycles_completed", "n_cycles_needed_exhaustion_rescue",
                  "n_exhaustion_events_total", "avg_cycle_days", "cycle_clean_success_rate"]:
            row[k] = extra8[k]
        summaries[-1] = row  # summarize row를 사이클 통계 포함 버전으로 교체
        extra8["cycle_log"].to_csv(f"letf_s8_cycle_log_target{int(target*100)}pct.csv", index=False)

    # --- 전략 9: 밸류에이션+낙폭+VIX 3-신호 (실제 Shiller CAPE 사용, TASKS.md P5-2) ---
    nav9, extra9 = st.strategy9_valuation_drawdown_vix(panel, vix, cape_series=cape_series)
    add("S9_valuation_drawdown_vix", nav9, extra9)
    extra9["signal_log"].to_csv("letf_s9_signal_log.csv", index=False)

    # --- 전략 10: Faber 10개월 SMA (월간 신호, 자율 추가) ---
    s10_rows = []
    for lev in ["TQQQ", "QLD"]:
        nav10, extra10 = st.strategy10_faber_monthly_sma(panel, lev)
        label = f"S10_faber_10m_sma_{lev}"
        add(label, nav10)
        row = met.summarize(nav10, label)
        row["n_rotations"] = extra10["n_rotations"]
        summaries[-1] = row
        s10_rows.append(row)
    pd.DataFrame(s10_rows).to_csv("letf_s10_faber_comparison.csv", index=False)

    # --- 전략 11: 변동성 타겟팅 익스포저 (자율 추가) ---
    s11_rows = []
    for lev in ["TQQQ", "QLD"]:
        nav11, extra11 = st.strategy11_vol_targeted(panel, lev, target_vol=0.30, lookback=20)
        label = f"S11_vol_targeted_{lev}_30pct"
        add(label, nav11)
        row = met.summarize(nav11, label)
        row["avg_exposure"] = extra11["avg_exposure"]
        summaries[-1] = row
        s11_rows.append(row)
    pd.DataFrame(s11_rows).to_csv("letf_s11_vol_targeted_comparison.csv", index=False)

    # --- 전략 12: DCA(12개월 분할매수) vs 일시불 매수 (자율 추가) ---
    shy_px = panel["SHY"].dropna()
    nav12, extra12 = st.strategy12_dca(tqqq_px, shy_px, months=12)
    add("S12_DCA_TQQQ_12m", nav12)
    extra12["purchase_log"].to_csv("letf_s12_dca_purchase_log.csv", index=False)
    # 같은 시작일 일시불 매수와 나란히 비교
    dca_start = extra12["purchase_log"].iloc[0]["date"]
    nav12_lump, _ = st.strategy1_buy_hold(panel, "TQQQ", start=dca_start)
    add("S12_lumpsum_TQQQ_same_start", nav12_lump)
    pd.DataFrame([met.summarize(nav12, "S12_DCA_TQQQ_12m"),
                  met.summarize(nav12_lump, "S12_lumpsum_TQQQ_same_start")]
                 ).to_csv("letf_s12_dca_vs_lumpsum.csv", index=False)

    # --- 전략 13: 일목균형표(Ichimoku) 로테이션 (자율 추가) ---
    s13_rows = []
    for lev in ["TQQQ", "QLD"]:
        nav13, extra13 = st.strategy13_ichimoku(panel, lev, qqq_ohlc=qqq_ohlc)
        label = f"S13_ichimoku_{lev}"
        add(label, nav13)
        row = met.summarize(nav13, label)
        row["n_rotations"] = extra13["n_rotations"]
        row["n_whipsaws"] = extra13["n_whipsaws"]
        summaries[-1] = row
        s13_rows.append(row)
    pd.DataFrame(s13_rows).to_csv("letf_s13_ichimoku_comparison.csv", index=False)

    print("[3/4] CSV/요약표 저장...")
    curves = pd.DataFrame(navs)
    curves.to_csv("letf_equity_curves.csv")

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("letf_summary.csv", index=False)

    # 사용자 요청 최종 통합요약표: 전략명/기간/CAGR/누적수익률/MDD
    final_table = summary_df.copy()
    final_table["period"] = (
        final_table["start"].dt.strftime("%Y-%m-%d") + " ~ " +
        final_table["end"].dt.strftime("%Y-%m-%d")
    )
    final_table = final_table[["strategy", "period", "cagr", "cumulative_return", "mdd_pct"]]
    final_table.to_csv("letf_final_summary_table.csv", index=False)

    print("[4/4] 차트 생성...")
    _plot_cumulative(curves, "letf_cumulative_returns.png")
    _plot_underwater(curves, "letf_underwater.png")

    print("완료. 총", len(navs), "개 전략 변형 실행.")
    return summary_df, curves


def _plot_cumulative(curves: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(14, 8))
    for col in curves.columns:
        s = curves[col].dropna()
        ax.plot(s.index, s.values, label=col, linewidth=1)
    ax.set_yscale("log")
    ax.set_title("Leveraged ETF Strategies — Cumulative Return (log scale, 0.05% round-trip cost)")
    ax.set_ylabel("NAV (log)")
    ax.legend(fontsize=6, ncol=3, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_underwater(curves: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(14, 8))
    for col in curves.columns:
        s = curves[col].dropna()
        dd = s / s.cummax() - 1
        ax.plot(dd.index, dd.values * 100, label=col, linewidth=1)
    ax.set_title("Underwater (drawdown from prior peak, %)")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(fontsize=6, ncol=3, loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    run_all()
