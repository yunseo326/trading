"""
predict.py — "내 투자 방식 예측기" CLI (2026-07-22, 사용자 지시 §3).

입력값: 시작 자본, risk_pct(베팅비율), 전략(들), 투자 기간(개월). 출력값: 부트스트랩
시뮬레이션 기반 예상 CAGR/N개월 후 자산/MaxDD/실질적 파산확률.

전략을 1개만 고르면 `engine.predict_investment_outcome`(단일 트레이드 스트림 부트스트랩)을
쓰고, 2개 이상 고르면 `engine.bootstrap_multi_strategy_paths_capital_constrained`(자본
균등분할 + 전략별 실제 빈도 유지 + 자금제약)를 쓴다. 여러 전략의 R-multiple을 그냥
하나로 풀링하면 시뮬레이션 빈도가 전략 수만큼 부풀려져 비현실적으로 폭발하는 버그가
있었고(ALPHA_LOG.md §3-13), 그걸 고친 뒤에도 "포지션 가치가 서브계좌 자본 전체를
넘을 수 있다"는 걸 반영 안 해 여전히 과장돼 있었다(§3-17) — 지금은 둘 다 고쳐진
`bootstrap_multi_strategy_paths_capital_constrained`를 쓴다.

사용 예:
    python predict.py --list-strategies
    python predict.py --capital 10000000 --risk-pct 0.05 --months 12 \
        --strategies S10_turtle_soup_reversal S8_lw_volatility_breakout
    python predict.py --capital 10000000 --risk-pct 0.05 --months 24 --all

survivor_trades.pkl이 없으면 먼저 아래로 생성(각 전략 1회 full-history backtest, 수 분 소요):
    python -c "import tournament as tour, pickle; pickle.dump(tour.get_survivor_trades(), open('survivor_trades.pkl','wb'))"
"""

from __future__ import annotations

import argparse
import pickle
import sys

import engine as eng


def main():
    p = argparse.ArgumentParser(description="내 투자 방식 예측기 — 부트스트랩 기반 CAGR/자산/MaxDD/파산확률 예측")
    p.add_argument("--capital", type=float, default=100_000.0, help="시작 자본 (기본 100,000)")
    p.add_argument("--risk-pct", type=float, default=0.01, help="베팅비율, 예: 0.05 = 5%% (기본 0.01)")
    p.add_argument("--months", type=float, default=12.0, help="투자 기간(개월, 기본 12)")
    p.add_argument("--strategies", nargs="*", default=None, help="병행할 전략명(복수 가능)")
    p.add_argument("--all", action="store_true", help="US 생존 11개 전략 전부 병행")
    p.add_argument("--n-sims", type=int, default=2000)
    p.add_argument("--list-strategies", action="store_true")
    p.add_argument("--trades-pkl", default="survivor_trades.pkl")
    args = p.parse_args()

    with open(args.trades_pkl, "rb") as f:
        trades_by_strategy = pickle.load(f)

    if args.list_strategies:
        for name in trades_by_strategy:
            print(name)
        return

    if args.all:
        selected = list(trades_by_strategy.keys())
    elif args.strategies:
        selected = args.strategies
    else:
        print("--strategies 또는 --all 중 하나를 지정하세요 (--list-strategies로 이름 확인)", file=sys.stderr)
        sys.exit(1)

    for name in selected:
        if name not in trades_by_strategy:
            print(f"알 수 없는 전략: {name}", file=sys.stderr)
            sys.exit(1)

    print(f"전략: {', '.join(selected)}")
    print(f"시작자본: {args.capital:,.0f}  베팅비율: {args.risk_pct:.1%}  기간: {args.months:.0f}개월")

    if len(selected) == 1:
        out = eng.predict_investment_outcome(trades_by_strategy[selected[0]], initial_equity=args.capital,
                                             risk_pct=args.risk_pct, months=args.months, n_sims=args.n_sims)
        if "error" in out:
            print(f"오류: {out['error']}", file=sys.stderr)
            sys.exit(1)
        print(f"시뮬레이션 트레이드 수: {out['n_trades_simulated']} (실현 이력 {out['n_trades_realized_history']}건, "
              f"트레이드당 평균 {out['days_per_trade_realized']:.1f}일 가정)")
        print(f"--- 예상 CAGR/자산 ({args.n_sims}회 부트스트랩) ---")
        print(f"  중앙값 CAGR: {out['median_cagr']*100:+.1f}%")
        print(f"  최종자산 중앙값: {out['median_final_equity']:,.0f}  평균: {out['mean_final_equity']:,.0f}")
        print(f"  수익률 분포(원금대비): p5={out['return_pct_p5']:+.0f}%  p25={out['return_pct_p25']:+.0f}%  "
              f"p50={out['return_pct_p50']:+.0f}%  p75={out['return_pct_p75']:+.0f}%  p95={out['return_pct_p95']:+.0f}%")
        print(f"  최대낙폭(MaxDD) 중앙값: {out['median_max_drawdown']*100:.1f}%")
        print(f"  실질적 파산확률(MaxDD>90%): {out['practical_risk_of_ruin']*100:.1f}%  "
              f"(형식적 파산확률: {out['risk_of_ruin']*100:.1f}%)")
        print(f"  이익 확률: {out['prob_profit']*100:.0f}%  50%+ 손실 확률: {out['prob_loss_50pct_or_worse']*100:.0f}%")
    else:
        strategies = {name: trades_by_strategy[name] for name in selected}
        # capital_constrained: 자본제약 없는 버전은 포지션 "가치"(주수x가격)를 아예
        # 계산 안 해서, 스탑이 타이트한 트레이드가 서브계좌 전체보다 큰 매수금액을
        # 요구할 수 있다는 걸 놓친다 — 500만원 시나리오 워크스루에서 실제로 발견된
        # 문제(ALPHA_LOG.md §3-17), 결과가 훨씬 보수적이지만 더 현실적이다.
        n_sims = min(args.n_sims, 500)
        out = eng.bootstrap_multi_strategy_paths_capital_constrained(
            strategies, initial_equity=args.capital, risk_pct=args.risk_pct,
            years=args.months / 12, n_sims=n_sims)
        if "error" in out:
            print(f"오류: {out['error']}", file=sys.stderr)
            sys.exit(1)
        freq = ", ".join(f"{name}({n}회)" for name, n in out["trades_per_strategy"].items())
        print(f"시뮬레이션 구성: 자본 {out['n_strategies']}분할, 전략별 실제 빈도로 병행, 자금제약 반영 — {freq}")
        print(f"--- 예상 자산 ({n_sims}회 부트스트랩) ---")
        print(f"  최종자산 중앙값: {out['median_final_equity']:,.0f}  평균: {out['mean_final_equity']:,.0f}")
        p = out["percentiles"]
        print(f"  수익률 분포(원금대비): p5={p['p5']*100:+.0f}%  p25={p['p25']*100:+.0f}%  "
              f"p50={p['p50']*100:+.0f}%  p75={p['p75']*100:+.0f}%  p95={p['p95']*100:+.0f}%")
        print(f"  최대낙폭(MaxDD) 중앙값: {out['median_max_drawdown']*100:.1f}%")
        print(f"  실질적 파산확률(MaxDD>90%): {out['practical_risk_of_ruin']*100:.1f}%")
        print(f"  이익 확률: {out['prob_profit']*100:.0f}%")

    print("\n※ 이것은 확정 예측이 아니라 과거 R분포를 리샘플링한 확률분포다 — 미래 수익을 보장하지 않는다.")
    print("※ 무제한 자본 수용력을 가정한다 — 계좌가 커져도 슬리피지·유동성 제약 없이 같은 R분포가")
    print("  반복된다고 본다(장기·고베팅비율일수록 낙관적일 수 있음, QUESTIONS.md §15-b).")


if __name__ == "__main__":
    main()
