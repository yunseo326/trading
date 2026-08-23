"""
live_regime_screen.py — 2026-08-06, 사용자 지시: "지금 시장을 기점으로 국면판단과
주식 스크리닝을 해볼래?"

이 프로젝트 전체가 지금까지 2006-2024 과거 데이터로만 백테스트/레짐연구를 해왔던
것과 달리, 이번엔 실제 오늘(스크립트 실행일) 기준 최신 데이터로 (1) 6개 판별기 중
신뢰 가능한 5개(원본/드로다운/듀얼SMA/시장폭/HMM)의 오늘자 라벨 + §11에서 확립한
"강점 활용" 조합(S22용: 드로다운+듀얼SMA+HMM, 강점=드로다운 / S23·S24용: 4개 합의
앙상블)을 계산하고, (2) S21-S24 4개 전략을 오늘 시점 유니버스에 실제로 스캔해
지금 진입 가능한 종목을 뽑는다.

**중요한 스코프 축소**: 판별기 워밍업(HMM min_history=500거래일, breadth
sma_period=200, S23 12-1모멘텀 lookback~270거래일)만 채우면 되므로, 지금까지의
연구처럼 2007년부터 전체를 다시 받지 않고 지수는 2015-01-01~, 유니버스는
2024-01-01~로 짧게 받는다(네트워크 비용 축소, 오늘자 판정에는 영향 없음 — 워밍업
구간만 더 길든 짧든 "오늘"의 값 자체는 동일 로직).

**새 백테스트 아님, 실시간 시그널 스캔** — 여기서 나온 종목은 바로 이 스크립트 실행
시점의 최신 종가 기준 판정이라 하루만 지나도 달라질 수 있음(연구용 아티팩트와 달리
이 산출물 자체는 시점이 지나면 스테일해짐 — 그래서 히스토리 아티팩트에 넣지 않고
CSV+콘솔 출력으로만 남긴다).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

import data as dt
import strategies as strat
import swing_screens as ss

pd.set_option("display.width", 160)

TODAY = pd.Timestamp.today().strftime("%Y-%m-%d")
INDEX_START = "2015-01-01"
UNIV_START = "2024-01-01"


def row_majority(vals: list[str]) -> str | None:
    vals = [v for v in vals if isinstance(v, str) and pd.notna(v)]
    if not vals:
        return None
    counts = Counter(vals)
    label, n = counts.most_common(1)[0]
    return label if n > len(vals) / 2 else None


def main():
    print(f"=== 실행일: {TODAY} ===\n")

    print(f"지수(US500) {INDEX_START}~{TODAY} 로딩...")
    idx = dt.fetch_ohlcv("US500", start=INDEX_START, end=TODAY)
    print(f"  마지막 거래일: {idx.index[-1].date()}, 종가 {idx['close'].iloc[-1]:.2f}")

    print(f"\nS&P500 구성종목 목록 로딩...")
    symbols = dt.get_index_constituents("S&P500")
    print(f"  {len(symbols)}종목, {UNIV_START}~{TODAY} 로딩 (네트워크, 시간 걸림)...")
    universe = dt.fetch_universe(symbols, start=UNIV_START, end=TODAY)
    print(f"  성공적으로 받은 종목: {len(universe)}개")

    # ---------------------------------------------------------------- Part 1: regime labels
    print("\n=== Part 1: 오늘자 레짐 판정 (confirm_days=5, 즉시반영 c0도 병기) ===")
    orig5 = dt.classify_regime(idx, confirm_days=5)
    orig0 = dt.classify_regime(idx, confirm_days=0)
    draw5 = dt.classify_regime_drawdown(idx, confirm_days=5)
    draw0 = dt.classify_regime_drawdown(idx, confirm_days=0)
    dsma5 = dt.classify_regime_dual_sma(idx, confirm_days=5)
    dsma0 = dt.classify_regime_dual_sma(idx, confirm_days=0)
    breadth5 = dt.classify_regime_breadth(universe, idx, confirm_days=5)
    breadth0 = dt.classify_regime_breadth(universe, idx, confirm_days=0)
    hmm5 = dt.classify_regime_hmm(idx, confirm_days=5)
    hmm0 = dt.classify_regime_hmm(idx, confirm_days=0)

    latest = {
        "orig": (orig0["trend_label"].iloc[-1], orig5["trend_label"].iloc[-1]),
        "drawdown": (draw0["trend_label"].iloc[-1], draw5["trend_label"].iloc[-1]),
        "dual_sma": (dsma0["trend_label"].iloc[-1], dsma5["trend_label"].iloc[-1]),
        "breadth": (breadth0["trend_label"].iloc[-1], breadth5["trend_label"].iloc[-1]),
        "hmm": (hmm0["trend_label"].iloc[-1], hmm5["trend_label"].iloc[-1]),
    }
    for name, (raw, c5) in latest.items():
        print(f"  {name:10s}  즉시반영={raw!s:10s}  확정(c5)={c5!s}")
    print(f"  시장폭 breadth_pct = {breadth5['breadth_pct'].iloc[-1]:.1%}")
    print(f"  드로다운 from peak = {draw5['drawdown_from_peak_pct'].iloc[-1]:.1%}")
    print(f"  ADX = {orig5['adx'].iloc[-1]:.1f}")

    ens4_labels = [latest["orig"][1], latest["drawdown"][1], latest["dual_sma"][1], latest["breadth"][1]]
    ens4 = row_majority(ens4_labels)
    print(f"\n  4개 합의 앙상블(원본+드로다운+듀얼SMA+시장폭) 오늘 과반수 = {ens4}  (표: {ens4_labels})")

    combo_s22_labels = [latest["drawdown"][1], latest["dual_sma"][1], latest["hmm"][1]]
    combo_s22 = row_majority(combo_s22_labels)
    if combo_s22 is None:
        combo_s22 = latest["drawdown"][1]  # §11 강점 타이브레이크 = 드로다운
        print(f"  S22 조합(드로다운+듀얼SMA+HMM) 동률 -> 강점(드로다운) 타이브레이크 = {combo_s22}")
    else:
        print(f"  S22 조합(드로다운+듀얼SMA+HMM) 과반수 = {combo_s22}  (표: {combo_s22_labels})")

    print(f"\n  >> §11 기준 해석: S22는 이 조합이 'sideways'일 때 최고 성과(E[R] 0.832) —"
          f" 오늘은 '{combo_s22}' {'(그 구간 맞음)' if combo_s22 == 'sideways' else '(다른 구간)'}")
    print(f"  >> §10 기준 해석: S23/S24는 4개 앙상블이 'bull'일 때 최고 성과 — "
          f"오늘은 '{ens4}' {'(그 구간 맞음)' if ens4 == 'bull' else '(다른 구간)'}")

    # ---------------------------------------------------------------- Part 2: screening
    print("\n=== Part 2: 오늘 시점 종목 스크리닝 ===")

    print("\n-- S21 RSI(2)+200SMA: 오늘 진입 시그널 스캔 --")
    s21_hits = []
    for sym, df in universe.items():
        if len(df) < 210:
            continue
        sig = strat.rsi2_sma200_connors_exit(df)
        if sig["entry"].iloc[-1] == 1:
            s21_hits.append(sym)
    print(f"  {len(s21_hits)}종목: {sorted(s21_hits)}")

    print("\n-- S22 RSI+ADX+IBS: 오늘 진입 시그널 스캔 --")
    s22_hits = []
    for sym, df in universe.items():
        if len(df) < 30:
            continue
        sig = strat.rsi_adx_ibs(df)
        if sig["entry"].iloc[-1] == 1:
            s22_hits.append(sym)
    print(f"  {len(s22_hits)}종목: {sorted(s22_hits)}")

    print("\n-- S23 12-1 모멘텀: 최근 월간 리밸런싱일 상위 20% --")
    panel = dt.close_panel(universe)
    mom_sel = ss.momentum_12_1_selections(panel)
    if mom_sel:
        last_d = max(mom_sel.keys())
        picks = sorted(mom_sel[last_d])
        print(f"  리밸런싱일 {last_d.date()}, {len(picks)}종목: {picks}")
    else:
        print("  리밸런싱 데이터 없음(유니버스 히스토리 부족)")

    print("\n-- S24 52주 고가 근접도(-5%~-10%): 최근 월간 리밸런싱일 --")
    w52_sel = ss.week52_high_proximity_selections(universe)
    if w52_sel:
        last_d2 = max(w52_sel.keys())
        picks2 = sorted(w52_sel[last_d2])
        print(f"  리밸런싱일 {last_d2.date()}, {len(picks2)}종목: {picks2}")
    else:
        print("  리밸런싱 데이터 없음")

    # ---------------------------------------------------------------- save
    pd.DataFrame([
        {"classifier": k, "raw": v[0], "confirmed_c5": v[1]} for k, v in latest.items()
    ] + [
        {"classifier": "ensemble4", "raw": None, "confirmed_c5": ens4},
        {"classifier": "s22_combo(drawdown+dual_sma+hmm)", "raw": None, "confirmed_c5": combo_s22},
    ]).to_csv("live_regime_today.csv", index=False)

    pd.DataFrame({
        "S21_hits": pd.Series(sorted(s21_hits)),
        "S22_hits": pd.Series(sorted(s22_hits)),
    }).to_csv("live_screen_s21_s22_today.csv", index=False)

    if mom_sel:
        pd.Series(sorted(mom_sel[last_d]), name="symbol").to_csv("live_screen_s23_today.csv", index=False)
    if w52_sel:
        pd.Series(sorted(w52_sel[last_d2]), name="symbol").to_csv("live_screen_s24_today.csv", index=False)

    print("\n완료 — live_regime_today.csv / live_screen_s21_s22_today.csv / "
          "live_screen_s23_today.csv / live_screen_s24_today.csv 저장.")


if __name__ == "__main__":
    main()
