"""
dca_regime_strategies_run.py — 사용자 요청(2026-07-27): "매달 10만원씩 들어온다는 동일한
전제하에 200일선 국면필터(버퍼밴드 포함), 듀얼 모멘텀, 라오어의 무한매수법, 이격도 기반
밴드매수, 일목균형표 전략을 실험해서 비교해줘. + 주식이 매수되는 경우/안되는 경우를
고려한 수익률(주식평가금액+대기현금)/총적립액, 매수·매도 횟수도."

5개 전략 모두 "신호는 QQQ로 판단, 포지션은 TQQQ, 현금은 SHY"로 통일(§7 기존 관례
S2/S7/S10/S13과 동일 — QQQ 신호로 레버리지ETF<->현금 로테이션). 무한매수법만 예외
(자기 자신의 매수/매도 규칙이라 신호 자산이 따로 없음, TQQQ 자체에 직접 적용).

신호는 전체 히스토리에서 한 번만 계산(200일선/일목균형표/이격도 모두 lookback이 필요해
윈도우를 잘라서 다시 계산하면 매 윈도우 시작마다 "콜드스타트" 문제가 생김 — 실제로
그 시점에 투자를 시작하는 사람도 이미 존재하는 과거 지표값을 그대로 쓰지 처음부터
지표를 다시 쌓지 않으므로, 이게 더 현실적이다). 롤링 다중검증은 신호 슬라이스 + 영구
적립 엔진(strategy_recurring_binary_regime)을 각 윈도우 시작마다 0원부터 재실행한다.

출력: regime_full_history.csv, regime_rolling_5y.csv
"""

from __future__ import annotations

import time

import pandas as pd

import letf_data as ld
import letf_engine as eng
import letf_metrics as met
import letf_strategies as st

COST = eng.DEFAULT_ROUNDTRIP_COST
CONTRIBUTION = 1.0
CONTRIB_FREQ = "MS"

# 200일선 필터: §7 기존 버퍼 기본값(+4.5%/-3%) 재사용
MA_WINDOW, BUF_ENTER, BUF_EXIT = 200, 0.045, 0.03
# 이격도 밴드매수: 신규 파라미터 선택(QUESTIONS.md 기록) — 60일 이평 기준 92%/105%
DISPARITY_MA_WINDOW, LOWER_BAND, UPPER_BAND = 60, 92.0, 105.0
# 일목균형표: 전략13 기본값 재사용
TENKAN, KIJUN, SENKOU_B = 9, 26, 52
# 듀얼모멘텀: 전략6 기본값 재사용
LOOKBACK_MONTHS = 12
# 무한매수법: 전략8/17 기본값 재사용
TARGET_PCT = 0.10

SYMBOLS = ["TQQQ", "QQQ", "SHY", "VEU", "AGG", "BIL"]


def build_signals(panel: pd.DataFrame, qqq_ohlc: pd.DataFrame) -> dict:
    """신호는 전체 히스토리에서 한 번만 계산(미shift — strategy_recurring_binary_regime이
    내부에서 shift(1)함)."""
    qqq_close = panel["QQQ"].dropna()

    sig_ma200 = st._ma_filter_signal(qqq_close, sma_window=MA_WINDOW,
                                      buffer_enter=BUF_ENTER, buffer_exit=BUF_EXIT)
    sig_disparity = st._disparity_band_signal(qqq_close, ma_window=DISPARITY_MA_WINDOW,
                                               lower_band=LOWER_BAND, upper_band=UPPER_BAND)
    sig_ichimoku = st._ichimoku_bullish_signal(qqq_ohlc, TENKAN, KIJUN, SENKOU_B)

    dm_sub = panel[["QQQ", "VEU", "AGG", "BIL"]].dropna(how="any")
    choice = st._dual_momentum_choice(dm_sub, "QQQ", "VEU", "AGG", "BIL", LOOKBACK_MONTHS)
    choice_daily = choice.reindex(dm_sub.index, method="ffill").dropna()
    sig_dual_mom = (choice_daily == "QQQ").astype(int)

    return dict(ma200=sig_ma200, disparity=sig_disparity, ichimoku=sig_ichimoku,
                dual_momentum=sig_dual_mom)


def full_history(panel: pd.DataFrame, signals: dict) -> pd.DataFrame:
    rows = []
    for label, signal in signals.items():
        nav, extra = st.strategy_recurring_binary_regime(
            panel["TQQQ"], panel["SHY"], signal, contribution=CONTRIBUTION,
            contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST)
        r = met.summarize_contribution_strategy(nav, extra["cashflows"], label)
        r.update(n_buys=extra["n_buys"], n_sells=extra["n_sells"],
                  final_stock_value=extra["final_stock_value"],
                  final_cash_value=extra["final_cash_value"])
        rows.append(r)

    nav, extra = st.strategy17_recurring_infinite_buying(
        panel["TQQQ"], contribution=CONTRIBUTION, contribution_freq=CONTRIB_FREQ,
        target_pct=TARGET_PCT, cost_pct_roundtrip=COST)
    r = met.summarize_contribution_strategy(nav, extra["cashflows"], "infinite_buying")
    r.update(n_buys=extra["n_buys"], n_sells=extra["n_sells"],
              final_stock_value=extra["final_stock_value"],
              final_cash_value=extra["final_cash_value"],
              n_cycles_completed=extra["n_cycles_completed"])
    rows.append(r)

    # 비교 기준선(순수 적립식, 시그널 없음) — 이미 §7-4에서 계산됐지만 이 배치 표에도 다시
    # 포함해 나란히 비교할 수 있게 한다.
    nav, extra = st.strategy14_recurring_dca(panel["TQQQ"], contribution=CONTRIBUTION,
                                              contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST)
    r = met.summarize_contribution_strategy(nav, extra["cashflows"], "plain_dca_baseline")
    r.update(n_buys=extra["n_contributions"], n_sells=0,
              final_stock_value=float(nav.iloc[-1]), final_cash_value=0.0)
    rows.append(r)

    return pd.DataFrame(rows)


def rolling_5y(panel: pd.DataFrame, signals: dict) -> pd.DataFrame:
    full_index = panel["TQQQ"].dropna().index
    frames = []

    def make_signal_fn(signal):
        def fn(start, end):
            sig_slice = signal.loc[start:end]
            px_slice = panel["TQQQ"].loc[start:end]
            cash_slice = panel["SHY"].loc[start:end]
            nav, extra = st.strategy_recurring_binary_regime(
                px_slice, cash_slice, sig_slice, contribution=CONTRIBUTION,
                contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST)
            return nav, extra["cashflows"]
        return fn

    for label, signal in signals.items():
        t0 = time.time()
        df = met.rolling_window_xirr(make_signal_fn(signal), full_index, horizon_years=5, step_months=3)
        df["strategy"] = label
        frames.append(df)
        print(f"  {label}: {len(df)}윈도우, {time.time()-t0:.1f}초")

    def infinite_fn(start, end):
        px_slice = panel["TQQQ"].loc[start:end]
        nav, extra = st.strategy17_recurring_infinite_buying(
            px_slice, contribution=CONTRIBUTION, contribution_freq=CONTRIB_FREQ,
            target_pct=TARGET_PCT, cost_pct_roundtrip=COST)
        return nav, extra["cashflows"]

    t0 = time.time()
    df = met.rolling_window_xirr(infinite_fn, full_index, horizon_years=5, step_months=3)
    df["strategy"] = "infinite_buying"
    frames.append(df)
    print(f"  infinite_buying: {len(df)}윈도우, {time.time()-t0:.1f}초")

    def dca_fn(start, end):
        px_slice = panel["TQQQ"].loc[start:end]
        nav, extra = st.strategy14_recurring_dca(px_slice, contribution=CONTRIBUTION,
                                                  contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST)
        return nav, extra["cashflows"]

    t0 = time.time()
    df = met.rolling_window_xirr(dca_fn, full_index, horizon_years=5, step_months=3)
    df["strategy"] = "plain_dca_baseline"
    frames.append(df)
    print(f"  plain_dca_baseline: {len(df)}윈도우, {time.time()-t0:.1f}초")

    return pd.concat(frames, ignore_index=True)


def paired_winrate(roll_df: pd.DataFrame) -> pd.DataFrame:
    pivot = roll_df.pivot(index="start", columns="strategy", values="xirr")
    rows = []
    for strat in ["ma200", "disparity", "ichimoku", "dual_momentum", "infinite_buying"]:
        paired = pivot[[strat, "plain_dca_baseline"]].dropna()
        if paired.empty:
            continue
        diff = paired[strat] - paired["plain_dca_baseline"]
        rows.append(dict(strategy=strat, n_windows=len(paired),
                          win_rate_vs_dca=(diff > 0).mean(), mean_diff=diff.mean(),
                          median_diff=diff.median()))
    return pd.DataFrame(rows)


def main():
    print("[1/4] 데이터 다운로드...")
    panel = ld.build_panel(SYMBOLS)
    qqq_ohlc = ld.fetch_adjusted_ohlc("QQQ")
    for sym in SYMBOLS:
        s = panel[sym].dropna()
        print(f"  {sym}: {s.index[0].date()} ~ {s.index[-1].date()} ({len(s)}일)")

    print("[2/4] 신호 계산...")
    signals = build_signals(panel, qqq_ohlc)
    for label, sig in signals.items():
        print(f"  {label}: {sig.index[0].date()} ~ {sig.index[-1].date()}, on-비율 {sig.mean():.1%}")

    print("[3/4] 전체기간 요약...")
    full_df = full_history(panel, signals)
    full_df.to_csv("regime_full_history.csv", index=False)
    print(full_df[["strategy", "start", "xirr", "moic", "mdd_pct", "n_buys", "n_sells"]]
          .to_string(index=False))

    print("[4/4] 5년 롤링 다중검증...")
    roll_df = rolling_5y(panel, signals)
    roll_df.to_csv("regime_rolling_5y.csv", index=False)
    wr = paired_winrate(roll_df)
    wr.to_csv("regime_paired_winrate.csv", index=False)
    print(wr.to_string(index=False))

    print("완료: regime_full_history.csv / regime_rolling_5y.csv / regime_paired_winrate.csv")


if __name__ == "__main__":
    main()
