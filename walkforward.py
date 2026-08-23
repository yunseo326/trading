"""
walkforward.py — P6/P1-1: multi-fold ROLLING walk-forward OOS re-validation,
on extended, PER-MARKET history (2026-07-20, CLAUDE.md §9 데이터 범위 확장).

Supersedes the original P6 single IS/OOS split (QUESTIONS.md #7's complaint:
"폴드가 하나뿐이라 OOS 생존이 통계적으로 강한 증거라기보다는 1차 필터 수준").
Design (FOLD_CONFIG, per market):

  Expanding-window IS, 6-month OOS, stepping every 6 months, e.g. for US
  (data_start=2007-01-01, first_oos_start=2010-01-01):
    Fold 1: IS=2007-01-01..2009-12-31  OOS=2010-01-01..2010-06-30
    Fold 2: IS=2007-01-01..2010-06-30  OOS=2010-07-01..2010-12-31
    ... through OOS=2024-07-01..2024-12-31  (~30 folds)
  A live system re-screens its universe on every rebalance; this harness
  mirrors that by rescreening (data.screen_surge_universe, point-in-time —
  see tournament.py) as of each fold's OOS start, using ONLY data through the
  day before — no fold's universe or trades leak into a later fold's IS.

  2026-07-20 데이터 범위 확장 근거 (QUESTIONS.md #29 참고): US는 FDR로 최소
  1980년(AAPL)/1969년(KO, JNJ)까지 결측 없이 안정적으로 받아졌으나, 후보풀
  구성(S&P500 현재 구성종목 기준, 생존편향 한계는 QUESTIONS.md #1 기존 논의
  그대로)과 원 후보 히스토리 fetch 소요시간을 고려해 2007-01-01(첫 OOS
  2010-01-01)로 "가능한 만큼 멀리"를 실용적으로 타협 — 2008 금융위기 회복,
  2011 조정, 2015-16 둔화, 2018 급락, 2020 코로나 폭락, 2022 약세장까지
  레짐 다양성이 크게 늘어난다. KR은 직접 프로브 결과 FDR가 대형주
  (005930/000660/035420/051910/005380/005490/000270/012330/068270/017670
  10종목 전수 테스트) 전부 예외 없이 2014-04-24 이전 데이터를 반환하지
  않았다 — 종목별 상장/이력 문제가 아니라 FDR의 KRX 소스 자체가 그 시점부터
  시작하는 것으로 판단, 확장하지 않고 기존 범위(데이터 시작 2014-09-01,
  첫 OOS 2018-01-01) 유지.

  Per fold, per (strategy, market): compute IS and OOS metrics via
  engine.compute_metrics (single-name) or the CrossSectionalTrade-based
  equivalent (A3/C3). engine.binomial_edge_pvalue is still computed and
  reported per fold as a DIAGNOSTIC field only (2026-07-20 방향전환,
  QUESTIONS.md #11) — it no longer gates the verdict.

  2026-07-20 판정 기준 전환 (CLAUDE.md §1/§3): a fold "survives" if
  OOS n>=MIN_TRADES_FOR_TEST (이제 "이항검정 검정력 하한"이 아니라 ALPHA_LOG.md
  §1의 최소표본 방어선) AND expectancy_R (E[R]) > 0 — 승률-vs-p*/이항검정
  게이트는 폐기. A strategy/market's FINAL verdict is "생존" only if it
  survives in >= SURVIVAL_FOLD_FRACTION (70%, TASKS.md P1-1's own bar) of the
  folds where it passed IS, with a minimum fold count (MIN_FOLDS_FOR_VERDICT)
  so 70% isn't computed on a 1-2 fold denominator, AND the total OOS trade
  count pooled across the OOS-survived folds clears the same min-sample floor
  again at the aggregate level (min_sample_ok) — a strategy that barely
  survives on a handful of OOS-survived folds with very few trades each is
  labelled "참고용(표본부족)" rather than "생존" even if the 70%-of-folds bar
  is technically met.

Candidate pool and screening reuse tournament.py's machinery (build_candidate_pool,
SCREEN_LOOKBACK, TOP_N, MIN_DOLLAR_VOL) but fetch OHLCV over THIS module's own
longer date range — tournament.py's P4 3-regime snapshot (2022-2024, using the
hand-curated REGIMES bull/bear/recovery labels) is left as-is; redefining
REGIMES all the way back to 2015 was judged out of scope for this pass (see
QUESTIONS.md) so the two scripts intentionally use independent date windows.

2026-07-21 (사용자 지시, QUESTIONS.md §16-3/§17): single-name 폴드 백테스트를
`engine.backtest_single_name`(종목별 독립, 트레이드 사후 풀링, 각 종목이 무제한 별도
자본을 가진 것처럼 가정)에서 `engine.backtest_portfolio`(그 폴드의 유니버스 전 종목이
하나의 공유 현금 계좌를 두고 경쟁, risk_pct가 그 시점 가용 현금 기준)로 교체 — 이미
물려있는 포지션들의 자본점유가 신규 포지션 사이징에 반영된다. `tour._blend_equity_curves`
(종목별 독립 곡선을 사후에 평균내던 근사)는 이제 single-name 경로에서 안 쓰임 —
backtest_portfolio가 이미 하나의 진짜 포트폴리오 자산곡선을 만들어주기 때문.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import strategies as strat
import tournament as tour

warnings.filterwarnings("ignore")

END = "2024-12-31"

# 2026-07-20: 시장별 데이터 시작/첫 OOS 시작 (docstring 상단 "데이터 범위 확장 근거"
# 참고). CANDIDATE_START는 각 시장 data_start보다 ~4개월 앞서 60일 스크리닝
# lookback 버퍼를 확보한다.
FOLD_CONFIG = {
    "US": {"data_start": "2007-01-01", "first_oos_start": "2010-01-01", "candidate_start": "2006-09-01"},
    "KR": {"data_start": "2014-09-01", "first_oos_start": "2018-01-01", "candidate_start": "2014-09-01"},
}
CANDIDATE_START = {mkt: cfg["candidate_start"] for mkt, cfg in FOLD_CONFIG.items()}  # dashboard/back-compat

MIN_TRADES_FOR_TEST = eng.MIN_SAMPLE_OOS  # 2026-07-20: 최소표본 방어선 (ALPHA_LOG.md §1), 이항검정 하한 아님
MIN_FOLDS_FOR_VERDICT = 5  # don't compute a 70%-of-folds verdict on a tiny fold count
SURVIVAL_FOLD_FRACTION = 0.70


def build_folds(data_start: str, first_oos_start: str, end: str = END) -> list[dict]:
    folds = []
    oos_start = pd.Timestamp(first_oos_start)
    data_start_ts = pd.Timestamp(data_start)
    end_ts = pd.Timestamp(end)
    while oos_start <= end_ts:
        oos_end = oos_start + pd.DateOffset(months=6) - pd.Timedelta(days=1)
        oos_end = min(oos_end, end_ts)
        folds.append({
            "is_start": data_start_ts, "is_end": oos_start - pd.Timedelta(days=1),
            "oos_start": oos_start, "oos_end": oos_end,
        })
        if oos_end >= end_ts:
            break
        oos_start = oos_start + pd.DateOffset(months=6)
    return folds


def _fold_universe(candidate_data: dict[str, pd.DataFrame], market: str, oos_start: pd.Timestamp) -> dict:
    screen_end = (oos_start - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ranked = dt.screen_surge_universe(
        None, market, start=FOLD_CONFIG[market]["candidate_start"], end=screen_end,
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N[market],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL[market], universe=candidate_data,
    )
    return {s: candidate_data[s] for s in ranked.index}


def _window_metrics_single_name(trades: list[eng.Trade], equity: pd.Series,
                                start: pd.Timestamp, end: pd.Timestamp) -> dict:
    eq_slice = equity.loc[start:end]
    win_trades = [t for t in trades if start <= t.entry_date <= end]
    if len(eq_slice) < 2 or not win_trades:
        return {"n_trades": 0}
    # Ruin bootstraps aren't used by _verdict() and dominate runtime at this
    # scale (16 strategies x 28 fold-markets) — skip them here (P1-1 perf fix).
    return eng.compute_metrics(win_trades, eq_slice, initial_equity=float(eq_slice.iloc[0]),
                               include_ruin_bootstrap=False)


def _window_metrics_cross_sectional(equity: pd.Series, trades: list[eng.CrossSectionalTrade],
                                    start: pd.Timestamp, end: pd.Timestamp) -> dict:
    eq_slice = equity.loc[start:end]
    win_trades = [t for t in trades if start <= t.exit_date <= end]
    if len(eq_slice) < 2 or not win_trades:
        return {"n_trades": 0}
    pnls = np.array([t.pnl for t in win_trades])
    r_likes = np.array([t.r_like for t in win_trades if not np.isnan(t.r_like)])
    n = len(win_trades)
    n_wins = int((pnls > 0).sum())
    win_rate = n_wins / n
    p_star = 0.5
    return {
        "n_trades": n, "cagr": eng._cagr(eq_slice),
        "expectancy_R": float(r_likes.mean()) if len(r_likes) else np.nan,
        "win_rate_p": win_rate, "p_star_nominal": p_star,
        "margin_over_p_star": win_rate - p_star,
        "binomial_pvalue_vs_p_star": eng.binomial_edge_pvalue(n_wins, n, p_star),
    }


def _verdict(m: dict) -> bool:
    """E[R] 기준 폴드 생존 판정 (2026-07-20 방향전환): 승률-vs-p*/이항검정
    게이트를 버리고 최소표본 방어선 + E[R]>0만 확인한다. 이항검정 p-value는
    m['binomial_pvalue_vs_p_star']에 계속 참고용으로 report됨(QUESTIONS.md #11)."""
    return (m.get("n_trades", 0) >= MIN_TRADES_FOR_TEST
            and m.get("expectancy_R", -1) > 0)


def run_rolling_walkforward(candidate_data: dict[str, dict[str, pd.DataFrame]],
                            checkpoint_path: str | None = "walkforward_rolling_detail.csv") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (fold_detail_df, summary_df). fold_detail has one row per
    (strategy, market, fold); summary aggregates to one row per
    (strategy, market) with the final survival verdict.

    21 strategies x 2 markets x (per-market fold count — US now ~30, KR ~14,
    see FOLD_CONFIG) is a long run (bar-by-bar Python backtest loop per
    symbol per strategy per fold) — `checkpoint_path` writes the detail rows
    accumulated so far after every fold, so a kill/timeout partway through
    still leaves usable partial results instead of losing the whole run
    (results were previously only written at the very end)."""
    detail_rows = []

    for market, pool in candidate_data.items():
        cfg = FOLD_CONFIG[market]
        folds = build_folds(cfg["data_start"], cfg["first_oos_start"])
        print(f"{market}: {len(folds)} rolling folds: "
              f"{folds[0]['oos_start'].date()} .. {folds[-1]['oos_end'].date()} (OOS span)")
        for fi, fold in enumerate(folds):
            t0 = time.monotonic()
            universe = _fold_universe(pool, market, fold["oos_start"])
            print(f"  {market} fold {fi+1}/{len(folds)} "
                  f"(OOS {fold['oos_start'].date()}..{fold['oos_end'].date()}): "
                  f"universe={len(universe)} symbols", flush=True)

            for name, fn in strat.SINGLE_NAME.items():
                if universe:
                    signals = {sym: fn(df) for sym, df in universe.items()}
                    all_trades, equity = eng.backtest_portfolio(universe, signals, market=market,
                                                                dynamic_slippage=True)
                    m_is = _window_metrics_single_name(all_trades, equity, fold["is_start"], fold["is_end"])
                    m_oos = _window_metrics_single_name(all_trades, equity, fold["oos_start"], fold["oos_end"])
                else:
                    m_is = m_oos = {"n_trades": 0}
                detail_rows.append({
                    "strategy": name, "market": market, "type": "single_name", "fold": fi,
                    "oos_start": fold["oos_start"], "oos_end": fold["oos_end"],
                    **{f"IS_{k}": v for k, v in m_is.items()},
                    **{f"OOS_{k}": v for k, v in m_oos.items()},
                    "IS_passed": _verdict(m_is), "OOS_survived": _verdict(m_oos),
                })

            for name, fn in strat.CROSS_SECTIONAL.items():
                if universe:
                    panel = dt.close_panel(universe)
                    weights = fn(panel)
                    equity, trades = eng.backtest_cross_sectional(universe, weights, market=market)
                    m_is = _window_metrics_cross_sectional(equity, trades, fold["is_start"], fold["is_end"])
                    m_oos = _window_metrics_cross_sectional(equity, trades, fold["oos_start"], fold["oos_end"])
                else:
                    m_is = m_oos = {"n_trades": 0}
                detail_rows.append({
                    "strategy": name, "market": market, "type": "cross_sectional", "fold": fi,
                    "oos_start": fold["oos_start"], "oos_end": fold["oos_end"],
                    **{f"IS_{k}": v for k, v in m_is.items()},
                    **{f"OOS_{k}": v for k, v in m_oos.items()},
                    "IS_passed": _verdict(m_is), "OOS_survived": _verdict(m_oos),
                })

            if checkpoint_path:
                pd.DataFrame(detail_rows).to_csv(checkpoint_path, index=False)
            print(f"    fold done in {time.monotonic() - t0:.1f}s", flush=True)

    detail = pd.DataFrame(detail_rows)

    summary_rows = []
    for (name, market), grp in detail.groupby(["strategy", "market"]):
        is_pass = grp[grp["IS_passed"]]
        n_is_pass = len(is_pass)
        n_survive = int(is_pass["OOS_survived"].sum())
        frac = n_survive / n_is_pass if n_is_pass else np.nan
        fold_bar_met = (n_is_pass >= MIN_FOLDS_FOR_VERDICT and not np.isnan(frac)
                        and frac >= SURVIVAL_FOLD_FRACTION)

        # Pool E[R] and trade count across the OOS-survived folds only (the
        # folds this strategy actually cleared) — this is both the headline
        # ranking number (ALPHA_LOG.md §0 expected_return_R) and the
        # aggregate min-sample check (§0 min_sample_ok / ALPHA_LOG.md §1).
        oos_survived = is_pass[is_pass["OOS_survived"]]
        n_oos_trades = int(oos_survived["OOS_n_trades"].sum()) if len(oos_survived) else 0
        if len(oos_survived) and n_oos_trades > 0:
            expected_return_R = float(np.average(oos_survived["OOS_expectancy_R"],
                                                  weights=oos_survived["OOS_n_trades"]))
        else:
            expected_return_R = np.nan
        min_sample_ok = n_oos_trades >= MIN_TRADES_FOR_TEST

        if not fold_bar_met:
            final_verdict = "실패"
        elif min_sample_ok:
            final_verdict = "생존"
        else:
            final_verdict = "참고용(표본부족)"

        summary_rows.append({
            "strategy": name, "market": market, "n_folds_total": len(grp),
            "n_folds_is_passed": n_is_pass, "n_folds_oos_survived": n_survive,
            "survival_fraction": frac,
            "n_oos_trades_pooled": n_oos_trades,
            "expected_return_R": expected_return_R,
            "expected_return_pct_of_principal": expected_return_R * eng.DEFAULT_RISK_PCT
                                                if not np.isnan(expected_return_R) else np.nan,
            "min_sample_ok": min_sample_ok,
            "final_verdict": final_verdict,
            "final_verdict_survived": fold_bar_met and min_sample_ok,  # backward-compat bool for dashboard.py
        })
    summary = pd.DataFrame(summary_rows).sort_values(
        ["market", "expected_return_R"], ascending=[True, False])

    return detail, summary


if __name__ == "__main__":
    print("Building candidate pools (S&P500 for US, KOSPI+KOSDAQ for KR)...")
    pools = tour.build_candidate_pool()
    for mkt, syms in pools.items():
        print(f"  {mkt}: {len(syms)} candidates")

    print("Fetching full candidate history per-market (cached after first run)...")
    candidate_data = {}
    for mkt, syms in pools.items():
        cand_start = FOLD_CONFIG[mkt]["candidate_start"]
        print(f"  {mkt}: {cand_start}..{END}")
        candidate_data[mkt] = dt.fetch_universe(syms, cand_start, END)
    for mkt, u in candidate_data.items():
        print(f"  {mkt}: {len(u)}/{len(pools[mkt])} candidates fetched")

    detail, summary = run_rolling_walkforward(candidate_data)
    detail.to_csv("walkforward_rolling_detail.csv", index=False)
    summary.to_csv("walkforward_rolling_summary.csv", index=False)

    print("\n=== Summary (survival across rolling folds) ===")
    print(summary.to_string(index=False))
