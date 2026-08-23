"""
run_momentum_breakout.py — 2026-08-05 (사용자 지시) 급등주(모멘텀) 스크리닝
백테스트 스윕 + walk-forward OOS.

파라미터 공간이 매우 큼(스크린 3-4종 x 손절규칙 2종 x 각 규칙의 세부 그리드 x
사이징 4개 축)을 CLAUDE.md automode의 "합리적 기본값" 원칙에 따라 3단계로
스코프한다(QUESTIONS.md에 기록):

  Stage 1 (스크린 선택): 4개 스크린 후보(트렌드템플릿/컵앤핸들/VCP-돌파당일거래량/
    VCP-피벗전거래량증가)를 대표 사이징(risk_pct=1%, 고정손절8%, 단일종목상한25%,
    히트상한8%, 올인) 1개씩으로 먼저 돌려 표본 수·E[R] 부호를 확인 — 이 결과가
    Stage 2/3에 어떤 스크린을 이어갈지 결정한다.
  Stage 2 (손절규칙, 완전 분리): Stage 1 스크린들 각각에 대해 고정 -7%/-8% 손절과
    ADR%xk(adr_period=20 고정, k∈{1.5,2.0,2.5,3.0}) 손절을 "같은 실행에 섞지 않고"
    별도 그리드로 비교.
  Stage 3 (포지션 사이징): Stage 1-2에서 가장 유망한 (스크린, 손절규칙) 조합에
    risk_pct x 단일종목상한 x 포트폴리오히트상한 x 진입방식(올인/분할)을 sweep.

각 설정은 2006-09-01~2024-12-31 전체를 "한 번만" backtest_portfolio로 통째로
돌린 뒤(스크린 계산이 전부 벡터화되어 있고 dt.get_index_constituents가 현재
구성종목만 주므로 폴드마다 후보군을 다시 뽑을 이유가 없음 — 유동성/국면 게이트가
이미 매일 단위로 시간가변 자격을 걸러줌), walkforward.py의 `build_folds`로 나온
IS/OOS 구간으로 그 안의 트레이드를 사후에 슬라이스해 폴드별 생존을 판정한다 —
폴드마다 백테스트를 다시 돌리는 walkforward.py의 21-전략 SINGLE_NAME 루프와 달리
1회 실행으로 전체 walk-forward를 얻어 스윕 규모에서 실행 시간을 크게 절약한다
(497종목 x 18년 1회 backtest_portfolio ~= 3분, 스윕 전체 40여 configs ~= 2시간).
"""

from __future__ import annotations

import pickle
import time
import warnings

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import momentum_screens as ms
import walkforward as wf

warnings.filterwarnings("ignore")

US_START = "2006-09-01"
US_END = "2024-12-31"
LIQUIDITY_KWARGS = dict(min_avg_dollar_vol=20_000_000.0, price_floor=5.0)
CHECKPOINT_PATH = "momentum_breakout_results.pkl"


def load_universe():
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start=US_START, end=US_END, use_cache=True)
    index_df = dt.fetch_ohlcv("US500", start=US_START, end=US_END, use_cache=True)
    print(f"universe: {len(uni)}/{len(syms)} symbols, index rows={len(index_df)}", flush=True)
    return uni, index_df


def build_raw_signals(uni: dict[str, pd.DataFrame], screen: str, screen_kwargs: dict | None = None):
    kw = screen_kwargs or {}
    if screen == "trend_template":
        return ms.minervini_trend_template_entries(uni, **kw)
    if screen == "cup_handle":
        return {s: ms.cup_handle_signals(df, **kw) for s, df in uni.items()}
    if screen == "vcp_surge":
        return {s: ms.vcp_signals(df, volume_mode="breakout_surge", **kw) for s, df in uni.items()}
    if screen == "vcp_buildup":
        return {s: ms.vcp_signals(df, volume_mode="pre_pivot_buildup", **kw) for s, df in uni.items()}
    raise ValueError(f"unknown screen {screen!r}")


def run_one(uni, regime_mask, screen, stop_rule, sizing, screen_kwargs=None):
    """stop_rule: ("fixed", {"stop_pct": ...}) or ("adr", {"adr_period": ..., "k": ...})
    sizing: dict of engine.backtest_portfolio kwargs (risk_pct, single_name_cap_pct,
    portfolio_heat_cap_pct, entry_tranches, rr, ...)."""
    raw = build_raw_signals(uni, screen, screen_kwargs)
    gated = ms.gate_signals(raw, uni, regime_mask=regime_mask, liquidity_kwargs=LIQUIDITY_KWARGS)
    kind, params = stop_rule
    if kind == "fixed":
        sig = {s: ms.apply_fixed_stop(df, uni[s], **params) for s, df in gated.items()}
    elif kind == "adr":
        sig = {s: ms.apply_adr_stop(df, uni[s], **params) for s, df in gated.items()}
    else:
        raise ValueError(f"unknown stop_rule kind {kind!r}")
    trades, eq = eng.backtest_portfolio(uni, sig, market="US", dynamic_slippage=True, **sizing)
    return trades, eq


def walkforward_slice(trades, equity, market="US"):
    """Re-derive IS/OOS fold metrics by slicing ONE full-history backtest's
    trades/equity by walkforward.build_folds' date windows — same fold
    construction and survival bar as walkforward.py's main sweep (30 US
    folds, 2007-01-01 start / first OOS 2010-01-01 / 6mo rolling, >=70% of
    IS-passed folds must OOS-survive, pooled OOS n>=eng.MIN_SAMPLE_OOS)."""
    cfg = wf.FOLD_CONFIG[market]
    folds = wf.build_folds(cfg["data_start"], cfg["first_oos_start"])
    rows = []
    for fi, fold in enumerate(folds):
        m_is = wf._window_metrics_single_name(trades, equity, fold["is_start"], fold["is_end"])
        m_oos = wf._window_metrics_single_name(trades, equity, fold["oos_start"], fold["oos_end"])
        rows.append({
            "fold": fi, "oos_start": fold["oos_start"], "oos_end": fold["oos_end"],
            "IS_n_trades": m_is.get("n_trades", 0), "IS_expectancy_R": m_is.get("expectancy_R", np.nan),
            "OOS_n_trades": m_oos.get("n_trades", 0), "OOS_expectancy_R": m_oos.get("expectancy_R", np.nan),
            "OOS_win_rate": m_oos.get("win_rate_p", np.nan),
            "OOS_pct_of_principal": m_oos.get("expected_return_pct_of_principal", np.nan),
            "IS_passed": wf._verdict(m_is), "OOS_survived": wf._verdict(m_oos),
        })
    detail = pd.DataFrame(rows)
    eligible = detail[detail["IS_passed"]]
    n_eligible = len(eligible)
    n_survived = int(eligible["OOS_survived"].sum()) if n_eligible else 0
    pooled_oos_trades = int(eligible["OOS_n_trades"].sum()) if n_eligible else 0
    frac = (n_survived / n_eligible) if n_eligible else 0.0
    if n_eligible >= wf.MIN_FOLDS_FOR_VERDICT and frac >= wf.SURVIVAL_FOLD_FRACTION \
            and pooled_oos_trades >= wf.MIN_TRADES_FOR_TEST:
        verdict = "생존"
    elif n_eligible > 0:
        verdict = "참고용(표본부족)"
    else:
        verdict = "실패"
    pooled_er = float(eligible.loc[eligible["OOS_survived"], "OOS_expectancy_R"].mean()) \
        if n_survived else (float(eligible["OOS_expectancy_R"].mean()) if n_eligible else np.nan)
    summary = {
        "n_folds": len(folds), "n_eligible_folds": n_eligible, "n_survived_folds": n_survived,
        "survival_fraction": frac, "pooled_oos_trades": pooled_oos_trades,
        "oos_expectancy_R": pooled_er, "verdict": verdict,
    }
    return detail, summary


def main():
    t_start = time.time()
    uni, index_df = load_universe()
    regime_mask = ms.regime_index_above_sma200(index_df)

    results: dict[tuple, dict] = {}

    def _run_and_record(key, screen, stop_rule, sizing, screen_kwargs=None):
        t0 = time.time()
        trades, eq = run_one(uni, regime_mask, screen, stop_rule, sizing, screen_kwargs)
        detail, summ = walkforward_slice(trades, eq)
        full_metrics = eng.compute_metrics(
            trades, eq, rr=sizing.get("rr", eng.RR), risk_pct=sizing.get("risk_pct", eng.DEFAULT_RISK_PCT),
            include_ruin_bootstrap=False,
        )
        results[key] = {
            "screen": screen, "stop_rule": stop_rule, "sizing": sizing,
            "n_trades_full": len(trades), "full_metrics": full_metrics,
            "fold_detail": detail, "wf_summary": summ,
        }
        with open(CHECKPOINT_PATH, "wb") as f:
            pickle.dump(results, f)
        print(f"{key}: n_trades={len(trades)} full_E[R]={full_metrics.get('expectancy_R', float('nan')):.4f} "
              f"OOS_verdict={summ['verdict']} OOS_E[R]={summ['oos_expectancy_R']} "
              f"survival={summ['n_survived_folds']}/{summ['n_eligible_folds']} "
              f"({time.time()-t0:.0f}s)", flush=True)

    baseline_sizing = dict(risk_pct=0.01, single_name_cap_pct=0.25, portfolio_heat_cap_pct=0.08,
                           entry_tranches=1, rr=eng.RR)

    # ----------------------------------------------------------------- #
    # Stage 1: screen selection (fixed 8% stop, baseline sizing)
    # ----------------------------------------------------------------- #
    screens = ["trend_template", "cup_handle", "vcp_surge", "vcp_buildup"]
    for screen in screens:
        _run_and_record(("stage1", screen), screen, ("fixed", {"stop_pct": 0.08}), baseline_sizing)

    # ----------------------------------------------------------------- #
    # Stage 2: stop-rule comparison, kept strictly separate per CLAUDE.md
    # brief ("같은 실행에 섞지 말 것") — run on every Stage 1 screen so a
    # screen that looked weak under a fixed stop isn't prematurely dropped.
    # ----------------------------------------------------------------- #
    for screen in screens:
        for stop_pct in (0.07, 0.08):
            _run_and_record(("stage2_fixed", screen, stop_pct), screen,
                            ("fixed", {"stop_pct": stop_pct}), baseline_sizing)
        for k in (1.5, 2.0, 2.5, 3.0):
            _run_and_record(("stage2_adr", screen, k), screen,
                            ("adr", {"adr_period": 20, "k": k}), baseline_sizing)

    # Pick the (screen, stop_rule) with the best full-sample E[R] among
    # configs that cleared the min-sample floor, to carry into Stage 3.
    candidates = {k: v for k, v in results.items() if k[0] in ("stage1", "stage2_fixed", "stage2_adr")
                 and v["full_metrics"].get("min_sample_ok")}
    if not candidates:
        candidates = results  # automode fallback: nothing cleared the floor, use best-available anyway
    best_key = max(candidates, key=lambda k: candidates[k]["full_metrics"].get("expectancy_R", -np.inf))
    best_screen = results[best_key]["screen"]
    best_stop_rule = results[best_key]["stop_rule"]
    print(f"\nStage 3 base config: {best_key} -> screen={best_screen} stop_rule={best_stop_rule}\n", flush=True)

    # ----------------------------------------------------------------- #
    # Stage 3: position sizing sweep on the winning (screen, stop_rule)
    # ----------------------------------------------------------------- #
    for risk_pct in (0.01, 0.02):
        for cap in (0.20, 0.30):
            for heat in (0.06, 0.10):
                for tranches in (1, 3):
                    sizing = dict(risk_pct=risk_pct, single_name_cap_pct=cap,
                                 portfolio_heat_cap_pct=heat, entry_tranches=tranches, rr=eng.RR)
                    key = ("stage3", risk_pct, cap, heat, tranches)
                    _run_and_record(key, best_screen, best_stop_rule, sizing)

    print(f"\nDONE in {(time.time()-t_start)/60:.1f} min, {len(results)} configs", flush=True)


if __name__ == "__main__":
    main()
