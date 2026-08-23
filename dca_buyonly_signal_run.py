"""
dca_buyonly_signal_run.py — 사용자 후속 지시(2026-07-27): "매수매도 전략도 좋지만
똑같은 방식에서 신호가 오면 매수하는 걸로 테스트해줄래? 예를 들어 200일 국면 필터라면
200일 이평선 위라면 매달 10만원 들어올때 매수, 200일 이평선 아래라면 매달 10만원씩
모으고 나중에 200일 이평선위로가면 매수. 반대도 좋아 ... 매수하지 않는다면 자본을
계속 모으다가 신호가 올때 사면 돼."

`dca_regime_strategies_run.py`(§7-6)의 "신호 꺼지면 매도까지 하는 로테이션" 전략과
정반대 성격 — 이번엔 **한번 산 물량은 절대 팔지 않는다**. 신호가 "사라"고 할 때만
그동안 쌓인 대기현금을 한번에 매수(그동안 못 산 여러 달치가 한꺼번에 들어갈 수 있음).
신규 엔진 `letf_strategies.strategy_recurring_buy_on_signal` 사용. 4개 신호(200일선/
이격도/일목균형표/듀얼모멘텀) × 2방향(정방향=신호 원래 정의 그대로, 역방향=반대) = 8개
변형. 무한매수법은 이미 그 자체가 "매수/매도 사이클" 구조라 이 프레임(매수전용, 청산
없음)에 안 맞아 제외(QUESTIONS.md 기록). 신호는 `dca_regime_strategies_run.build_signals`
를 그대로 재사용(중복 계산·잠재적 불일치 방지).

출력: buyonly_full_history.csv, buyonly_rolling_5y.csv, buyonly_paired_winrate.csv
"""

from __future__ import annotations

import time

import pandas as pd

import dca_regime_strategies_run as regime_run
import letf_data as ld
import letf_engine as eng
import letf_metrics as met
import letf_strategies as st

COST = eng.DEFAULT_ROUNDTRIP_COST
CONTRIBUTION = 1.0
CONTRIB_FREQ = "MS"

VARIANT_LABELS = {
    ("ma200", False): "200일선(위에서 매수)", ("ma200", True): "200일선(아래서 매수)",
    ("disparity", False): "이격도(과매도서 매수·원래방향)", ("disparity", True): "이격도(정상/과매수서 매수·역방향)",
    ("ichimoku", False): "일목균형표(구름위에서 매수)", ("ichimoku", True): "일목균형표(구름아래서 매수)",
    ("dual_momentum", False): "듀얼모멘텀(QQQ선택시 매수)", ("dual_momentum", True): "듀얼모멘텀(QQQ비선택시 매수)",
}


def full_history(panel: pd.DataFrame, signals: dict) -> pd.DataFrame:
    rows = []
    for sig_label, signal in signals.items():
        for invert in [False, True]:
            nav, extra = st.strategy_recurring_buy_on_signal(
                panel["TQQQ"], panel["SHY"], signal, contribution=CONTRIBUTION,
                contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST, invert=invert)
            key = f"{sig_label}_{'inv' if invert else 'norm'}"
            r = met.summarize_contribution_strategy(nav, extra["cashflows"], key)
            r.update(n_buys=extra["n_buys"], n_sells=0,
                      final_stock_value=extra["final_stock_value"],
                      final_cash_value=extra["final_cash_value"])
            rows.append(r)
    return pd.DataFrame(rows)


def rolling_5y(panel: pd.DataFrame, signals: dict) -> pd.DataFrame:
    full_index = panel["TQQQ"].dropna().index
    frames = []

    def make_fn(signal, invert):
        def fn(start, end):
            sig_slice = signal.loc[start:end]
            px_slice = panel["TQQQ"].loc[start:end]
            cash_slice = panel["SHY"].loc[start:end]
            nav, extra = st.strategy_recurring_buy_on_signal(
                px_slice, cash_slice, sig_slice, contribution=CONTRIBUTION,
                contribution_freq=CONTRIB_FREQ, cost_pct_roundtrip=COST, invert=invert)
            return nav, extra["cashflows"]
        return fn

    for sig_label, signal in signals.items():
        for invert in [False, True]:
            key = f"{sig_label}_{'inv' if invert else 'norm'}"
            t0 = time.time()
            df = met.rolling_window_xirr(make_fn(signal, invert), full_index,
                                          horizon_years=5, step_months=3)
            df["strategy"] = key
            frames.append(df)
            print(f"  {key}: {len(df)}윈도우, {time.time()-t0:.1f}초")

    return pd.concat(frames, ignore_index=True)


def paired_winrate(roll_df: pd.DataFrame, baseline_roll: pd.DataFrame) -> pd.DataFrame:
    baseline_roll = baseline_roll.copy()
    baseline_roll["start"] = pd.to_datetime(baseline_roll["start"])
    roll_df = roll_df.copy()
    roll_df["start"] = pd.to_datetime(roll_df["start"])
    base = baseline_roll[baseline_roll["strategy"] == "plain_dca_baseline"][["start", "xirr"]] \
        .rename(columns={"xirr": "dca"})
    rows = []
    for key in roll_df["strategy"].unique():
        s = roll_df[roll_df["strategy"] == key][["start", "xirr"]].rename(columns={"xirr": "strat"})
        m = s.merge(base, on="start", how="inner")
        if m.empty:
            continue
        diff = m["strat"] - m["dca"]
        rows.append(dict(strategy=key, n_windows=len(m), win_rate_vs_dca=(diff > 0).mean(),
                          mean_diff=diff.mean(), median_diff=diff.median()))
    return pd.DataFrame(rows)


def main():
    print("[1/4] 데이터 다운로드...")
    panel = ld.build_panel(regime_run.SYMBOLS)
    qqq_ohlc = ld.fetch_adjusted_ohlc("QQQ")

    print("[2/4] 신호 계산(dca_regime_strategies_run과 동일 신호 재사용)...")
    signals = regime_run.build_signals(panel, qqq_ohlc)

    print("[3/4] 전체기간 요약(8개 변형)...")
    full_df = full_history(panel, signals)
    full_df.to_csv("buyonly_full_history.csv", index=False)
    print(full_df[["strategy", "start", "xirr", "moic", "mdd_pct", "n_buys"]].to_string(index=False))

    print("[4/4] 5년 롤링 다중검증...")
    roll_df = rolling_5y(panel, signals)
    roll_df.to_csv("buyonly_rolling_5y.csv", index=False)

    baseline_roll = pd.read_csv("regime_rolling_5y.csv")
    wr = paired_winrate(roll_df, baseline_roll)
    wr.to_csv("buyonly_paired_winrate.csv", index=False)
    print(wr.to_string(index=False))

    print("완료: buyonly_full_history.csv / buyonly_rolling_5y.csv / buyonly_paired_winrate.csv")


if __name__ == "__main__":
    main()
