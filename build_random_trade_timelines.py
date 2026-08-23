"""
build_random_trade_timelines.py — 2026-08-11, 사용자 지시 "각 전략당 무작위로
10개의 종목을 골라서 매매 시점을 그래프로 보여줘. 날짜와 매수,매도시점 종목,
매수,매도사유만 알려줘도 좋아".

이미 완료된 백테스트(honest_walkforward_trades.csv, §43 — point-in-time
재스크리닝 기준 2010-2026 전체기간, 상위 6개 전략 12,515건)에서 전략당 무작위
10종목을 뽑아(seed 고정, 재현 가능) 그 종목들의 전체 매매(진입/청산일, 손익%,
청산사유) 타임라인을 뽑는다. 매수사유는 전략 규칙 자체(고정, 전략당 1개),
매도사유는 트레이드별 exit_reason을 사람이 읽을 수 있게 변환한다.

산출물: artifact_build_all/random_trade_timelines.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

BUY_RULE = {
    "A1_volatility_breakout": "20일 돈치안 채널 상단(20일 신고가) 종가 돌파",
    "S8_lw_volatility_breakout": "Larry Williams 변동성 돌파 — 오늘 시가 + 전일 레인지x0.5 목표가를 종가가 돌파",
    "S13_nr7_breakout": "NR7(최근 7일 중 가장 좁은 레인지) 다음날, 그 저변동일 고가를 종가가 돌파",
    "S3_darvas_box": "20일 박스(다바스 박스) 상단을 종가가 돌파",
    "S17_fibonacci_retracement_bounce": "50일 스윙의 38.2~61.8% 되돌림대(골든포켓)에서 양봉 반등",
    "S14_adx_trend_breakout": "ADX>25(추세 확인) 상태에서 +DI가 -DI를 상향 돌파",
}


def exit_label(row) -> str:
    reason = row.exit_reason
    if reason == "natural":
        return "목표가 도달(익절)" if row.pnl_pct >= 0 else "손절(스탑 도달)"
    if reason == "rotated_out(mktcap_desc)":
        return "포지션 교체 청산 — 시가총액 큰 종목부터 방출 기준"
    if reason == "rotated_out(return)":
        return "포지션 교체 청산 — 수익률 최약 종목 방출 기준"
    return reason


def main():
    df = pd.read_csv("honest_walkforward_trades.csv", parse_dates=["entry_date", "exit_date"])
    rng = random.Random(20260811)  # 고정 시드 -> 재현 가능

    out = {}
    for strategy, g in df.groupby("strategy"):
        symbols = sorted(g["symbol"].unique())
        picked = sorted(rng.sample(symbols, min(10, len(symbols))))
        sub = g[g["symbol"].isin(picked)].sort_values(["symbol", "entry_date"])
        trades = [{
            "symbol": r.symbol,
            "entry_date": r.entry_date.strftime("%Y-%m-%d"),
            "exit_date": r.exit_date.strftime("%Y-%m-%d"),
            "pnl_pct": float(r.pnl_pct),
            "exit_reason": exit_label(r),
        } for r in sub.itertuples()]
        out[strategy] = {"buy_rule": BUY_RULE.get(strategy, ""), "symbols": picked, "trades": trades}
        print(f"{strategy}: {len(picked)}종목, {len(trades)}건", flush=True)

    Path("artifact_build_all/random_trade_timelines.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
