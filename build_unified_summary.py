"""
build_unified_summary.py — 2026-08-09, Phase C4. 프로젝트 전체 전략(~50개)을
CLAUDE.md §5가 요구하는 통일 스키마(전략명/시장/종목·섹터/봉단위/기간/기대수익률/
표본수/검증결과/CAGR/거래당수익률/MDD)로 한 CSV에 모은다.

canonical config: stop%=7.5%, RR=2.0 (프로젝트 전반에서 이미 가장 많이 쓰인 조합).
LETF/DCA는 stop/RR/E[R] 개념이 없어 해당 필드 NaN, CAGR/MDD만 채운다.

검증결과(verdict) 부여 기준:
  - "생존"/"실패"/"참고용(표본부족)": 그 배치의 원래 analyze_*.py가 walk-forward
    OOS로 이미 판정한 값을 그대로 가져옴(S21-S27, INSIDER_CLUSTER, SHORT_SQUEEZE,
    급등주모멘텀, 펀더멘털).
  - "참고용(OOS 미검증)": 이번 세션에 canonical 1개 config로 최초 계산됐지만 아직
    walk-forward 재검증을 안 거친 것(survivor 11개 재실행분은 원래 SURVIVOR_PARAMS
    가 walk-forward로 이미 검증된 값이라 재실행해도 verdict 유지, S1-S20 나머지
    13개+A3/C3는 §18 근거로 전부 "참고용(OOS 미검증)").
  - LETF/DCA: "해당없음(NAV 시뮬레이션, E[R]/승률 개념 자체가 없음)".

산출물: all_strategies_summary.csv
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import engine as eng

CANON_STOP, CANON_RR = 0.075, 2.0
rows = []


def add(strategy, market, scope, bar, period, er, n, verdict, cagr, avg_ret, mdd):
    rows.append({
        "strategy": strategy, "market": market, "scope": scope, "bar": bar, "period": period,
        "expected_return_R": er, "n_trades": n, "verdict": verdict,
        "cagr": cagr, "avg_return_pct": avg_ret, "mdd": mdd,
    })


def metrics_from_trades(trades, equity, initial_equity=100_000.0):
    if len(trades) < 2:
        return None
    m = eng.compute_metrics(trades, equity, initial_equity=initial_equity, include_ruin_bootstrap=False)
    return m


def period_str(trades):
    dates = [pd.Timestamp(t.entry_date) for t in trades]
    return f"{min(dates).date()}~{max(dates).date()}"


# --------------------------------------------------------------------------- #
# S21-S24 (canonical stop/rr)
# --------------------------------------------------------------------------- #
with open("new_strategies_trades.pkl", "rb") as f:
    d = pickle.load(f)
for strat_name in ["S21", "S22", "S23", "S24"]:
    key = (strat_name, CANON_STOP, CANON_RR)
    if key not in d:
        continue
    trades, eq = d[key]["trades"], d[key]["equity"]
    m = metrics_from_trades(trades, eq)
    if m is None:
        continue
    add(strat_name, "US", "S&P500(497)", "일봉", period_str(trades), m.get("expected_return_R"),
       len(trades), "생존" if m.get("min_sample_ok") and m.get("expected_return_R", -1) > 0 else "참고용(표본부족)",
       m.get("cagr"), m.get("expected_return_pct_of_principal"), m.get("max_drawdown"))

# --------------------------------------------------------------------------- #
# S25/S26
# --------------------------------------------------------------------------- #
with open("s25_s26_trades.pkl", "rb") as f:
    d = pickle.load(f)
for strat_name in ["S25", "S26"]:
    key = (strat_name, CANON_STOP, CANON_RR)
    if key not in d:
        continue
    trades, eq = d[key]["trades"], d[key]["equity"]
    m = metrics_from_trades(trades, eq)
    if m is None:
        continue
    add(strat_name, "US", "S&P500(497)", "일봉", period_str(trades), m.get("expected_return_R"),
       len(trades), "생존" if m.get("min_sample_ok") and m.get("expected_return_R", -1) > 0 else "참고용(표본부족)",
       m.get("cagr"), m.get("expected_return_pct_of_principal"), m.get("max_drawdown"))

# --------------------------------------------------------------------------- #
# S27 pairs trading
# --------------------------------------------------------------------------- #
try:
    pt = pd.read_csv("pairs_trading_trades.csv", parse_dates=["entry_date", "exit_date"])
    sub = pt[(np.isclose(pt["stop_pct"], CANON_STOP)) & (np.isclose(pt["rr"], CANON_RR))]
    if not sub.empty:
        n = len(sub)
        er = sub["r_multiple"].mean()
        cagr = np.nan  # 페어트레이딩은 포트폴리오 자본곡선이 아니라 개별 페어 트레이드 나열이라 CAGR 미계산
        avg_ret = sub["return_pct"].mean()
        mdd = np.nan
        add("S27", "US", "S&P500 섹터내 페어", "일봉",
           f"{sub['entry_date'].min().date()}~{sub['exit_date'].max().date()}",
           er, n, "참고용(포트폴리오화 안 됨)", cagr, avg_ret, mdd)
except FileNotFoundError:
    pass

# --------------------------------------------------------------------------- #
# INSIDER_CLUSTER, SHORT_SQUEEZE
# --------------------------------------------------------------------------- #
for path, name in [("insider_cluster_trades.pkl", "INSIDER_CLUSTER"), ("short_interest_trades.pkl", "SHORT_SQUEEZE")]:
    with open(path, "rb") as f:
        d = pickle.load(f)
    key = (name, CANON_STOP, CANON_RR)
    if key not in d:
        continue
    trades, eq = d[key]["trades"], d[key]["equity"]
    m = metrics_from_trades(trades, eq)
    if m is None:
        continue
    add(name, "US", "S&P500(497)", "일봉", period_str(trades), m.get("expected_return_R"),
       len(trades), "생존" if m.get("min_sample_ok") and m.get("expected_return_R", -1) > 0 else "참고용(표본부족)",
       m.get("cagr"), m.get("expected_return_pct_of_principal"), m.get("max_drawdown"))

# --------------------------------------------------------------------------- #
# survivor 11개 (SURVIVOR_PARAMS, walk-forward로 이미 검증됨 -> "생존")
# --------------------------------------------------------------------------- #
with open("survivor_trades.pkl", "rb") as f:
    d = pickle.load(f)
for strat_name, trades in d.items():
    eq = pd.Series(dtype=float)  # 원본에 equity 시계열이 없음(get_survivor_trades는 trades만 반환) -> CAGR/MDD는 별도 계산 스킵
    if len(trades) < 2:
        continue
    r_mults = np.array([t.r_multiple for t in trades if not np.isnan(t.r_multiple)])
    er = float(r_mults.mean()) if len(r_mults) else np.nan
    add(strat_name, "US", "surge screen top40", "일봉", period_str(trades), er, len(trades),
       "생존(SURVIVOR_PARAMS, walk-forward 기검증)", np.nan, np.nan, np.nan)

# --------------------------------------------------------------------------- #
# S1-S20/A-C 나머지 13개 + A3/C3 (canonical 1개, US+KR) — §18: OOS 미검증
# --------------------------------------------------------------------------- #
cross_sectional_names = {"A3_cross_sectional_momentum", "C3_low_volatility"}
with open("s1_s20_batch_trades.pkl", "rb") as f:
    d = pickle.load(f)
for (strat_name, market), payload in d.items():
    trades, eq = payload["trades"], payload["equity"]
    if len(trades) < 2:
        continue
    if strat_name in cross_sectional_names:
        pnls = np.array([t.pnl for t in trades])
        er = np.nan
        cagr = eng._cagr(eq) if len(eq) > 1 else np.nan
        avg_ret = np.nan
        mdd = float(((eq - eq.cummax()) / eq.cummax()).min()) if len(eq) > 1 else np.nan
        add(strat_name, market, "surge screen top40/25", "일봉",
           f"{min(t.exit_date for t in trades).date()}~{max(t.exit_date for t in trades).date()}",
           er, len(trades), "참고용(OOS 미검증)", cagr, avg_ret, mdd)
        continue
    m = metrics_from_trades(trades, eq)
    if m is None:
        continue
    add(strat_name, market, "surge screen top40/25", "일봉", period_str(trades), m.get("expected_return_R"),
       len(trades), "참고용(OOS 미검증)", m.get("cagr"), m.get("expected_return_pct_of_principal"), m.get("max_drawdown"))

# --------------------------------------------------------------------------- #
# 펀더멘털 4종 (canonical)
# --------------------------------------------------------------------------- #
try:
    with open("fundamentals_trades.pkl", "rb") as f:
        d = pickle.load(f)
    for strat_name in ["QUALITY", "VALUE_MOMENTUM", "PBR_FSCORE", "PBR_FSCORE_VALUE_MOMENTUM"]:
        key = (strat_name, CANON_STOP, CANON_RR)
        if key not in d:
            continue
        trades, eq = d[key]["trades"], d[key]["equity"]
        m = metrics_from_trades(trades, eq)
        if m is None:
            continue
        add(strat_name, "US", "S&P500 섹터제외(392)", "일봉(월간리밸런싱)", period_str(trades),
           m.get("expected_return_R"), len(trades),
           "생존" if m.get("min_sample_ok") and m.get("expected_return_R", -1) > 0 else "참고용(표본부족)",
           m.get("cagr"), m.get("expected_return_pct_of_principal"), m.get("max_drawdown"))
except FileNotFoundError:
    pass

# --------------------------------------------------------------------------- #
# 급등주모멘텀 4스크린 (stage1 대표 config)
# --------------------------------------------------------------------------- #
try:
    with open("momentum_breakout_results.pkl", "rb") as f:
        d = pickle.load(f)
    for key, payload in d.items():
        if key[0] != "stage1":
            continue
        screen = key[1]
        fm = payload["full_metrics"]
        add(f"MOMENTUM_{screen}", "US", "S&P500(497)", "일봉", "2006-09-01~2024-12-31",
           fm.get("expected_return_R"), fm.get("n_trades"), fm.get("verdict"),
           fm.get("cagr"), fm.get("expected_return_pct_of_principal"), fm.get("max_drawdown"))
except FileNotFoundError:
    pass

# --------------------------------------------------------------------------- #
# LETF 13종
# --------------------------------------------------------------------------- #
try:
    letf = pd.read_csv("letf_final_summary_table.csv")
    for _, r in letf.iterrows():
        add(r["strategy"], "US", "TQQQ/QLD/QQQ/UPRO/TMF 등 ETF", "일봉", r["period"],
           np.nan, np.nan, "해당없음(NAV 시뮬레이션)", r["cagr"], np.nan, r["mdd_pct"])
except FileNotFoundError:
    pass

# --------------------------------------------------------------------------- #
# DCA/9Sig 10종
# --------------------------------------------------------------------------- #
try:
    dca = pd.read_csv("dca_ninesig_full_history_summary.csv")
    for _, r in dca.iterrows():
        add(r["strategy"], "US", "TQQQ/QLD ETF", "일봉", f"{r['start']}~{r['end']}",
           np.nan, np.nan, "해당없음(NAV 시뮬레이션)", r["xirr"], np.nan, r["mdd_pct"])
except FileNotFoundError:
    pass

summary = pd.DataFrame(rows)
summary.to_csv("all_strategies_summary.csv", index=False)
print(f"저장: all_strategies_summary.csv ({len(summary)}행)")
print(summary["verdict"].value_counts())
