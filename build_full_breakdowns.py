"""
build_full_breakdowns.py — 2026-08-09, 사용자 지시 "강세장,약세장,횡보장 기준으로는
구별 안한건가? 시가총액순, 연도별도" — Phase C의 연도별/레짐/시가총액 breakdown이
S21-S24/펀더멘털/SHORT_SQUEEZE에만 있고 신규 확장 배치(survivor 11개, S1-S20
나머지13개, S25/S26, INSIDER_CLUSTER)에는 빠져있던 걸 보완한다. 새 백테스트 없이
기존 canonical trades 위에서 순수 후처리만(재계산 없음) — `analyze_new_strategies.
yearly_regime_breakdown`/`analyze_market_cap_tercile.market_cap_tercile_breakdown`을
그대로 재사용(두 함수 다 특정 전략에 하드코딩된 로직 없음, 이미 범용).

**시총 tercile 방법론 통일**: 기존 SHORT_SQUEEZE/펀더멘털은 "거래대금 3분위"
근사만 갖고 있었는데, 이번에 real 시가총액 패널(497종목 패널이 두 배치 유니버스를
전부 커버 — Phase B에서 이미 확인됨)로 업그레이드해 S21-S24와 같은 실제 시가총액
기준으로 통일한다.

산출물: all_strategies_yearly_regime.csv, all_strategies_mktcap_tercile.csv
(기존 S21-S24용 파일은 그대로 두고 새 통합 파일만 추가 — 회귀 위험 없음)
"""
from __future__ import annotations

import pickle

import pandas as pd

import data as dt
import engine as eng
from analyze_market_cap_tercile import market_cap_tercile_breakdown
from analyze_new_strategies import yearly_regime_breakdown

RISK_PCT = eng.DEFAULT_RISK_PCT
RR_PLACEHOLDER = 2.0  # summarize()가 rr을 안 씀(레거시 인자) — 아무 값이나 무해
MC_PANEL_497 = pd.read_pickle("new_strategies_market_cap_panel.pkl")
MC_PANEL_KR = pd.read_pickle("s1_s20_kr_market_cap_panel.pkl")

yearly_tables = []
tercile_tables = []


def add(strategy_label, trades, regime_df, mc_panel):
    if len(trades) < 2:
        return
    yearly_tables.append(yearly_regime_breakdown(strategy_label, trades, regime_df, RR_PLACEHOLDER, RISK_PCT))
    tercile_tables.append(market_cap_tercile_breakdown(strategy_label, trades, mc_panel, RR_PLACEHOLDER, RISK_PCT))


# --------------------------------------------------------------------------- #
# S25/S26, INSIDER_CLUSTER: 이미 있는 regime.csv 재사용, 497패널로 tercile 신규
# --------------------------------------------------------------------------- #
with open("s25_s26_trades.pkl", "rb") as f:
    d = pickle.load(f)
regime_s25s26 = pd.read_csv("s25_s26_regime.csv", index_col=0, parse_dates=True)
for name in ["S25", "S26"]:
    key = (name, 0.075, 2.0)
    if key in d:
        add(name, d[key]["trades"], regime_s25s26, MC_PANEL_497)

with open("insider_cluster_trades.pkl", "rb") as f:
    d = pickle.load(f)
regime_ins = pd.read_csv("insider_cluster_regime.csv", index_col=0, parse_dates=True)
key = ("INSIDER_CLUSTER", 0.075, 2.0)
if key in d:
    add("INSIDER_CLUSTER", d[key]["trades"], regime_ins, MC_PANEL_497)

# --------------------------------------------------------------------------- #
# SHORT_SQUEEZE: yearly_regime은 이미 있지만(short_interest_yearly_regime.csv)
# 통일 파일에 넣기 위해 재사용, tercile은 real mktcap으로 업그레이드
# --------------------------------------------------------------------------- #
with open("short_interest_trades.pkl", "rb") as f:
    d = pickle.load(f)
regime_short = pd.read_csv("short_interest_regime.csv", index_col=0, parse_dates=True)
key = ("SHORT_SQUEEZE", 0.075, 2.0)
if key in d:
    add("SHORT_SQUEEZE", d[key]["trades"], regime_short, MC_PANEL_497)

# --------------------------------------------------------------------------- #
# 펀더멘털 4종: yearly_regime 재사용 위해 동일 패턴, tercile을 real mktcap으로 업그레이드
# --------------------------------------------------------------------------- #
try:
    with open("fundamentals_trades.pkl", "rb") as f:
        d = pickle.load(f)
    regime_fund = pd.read_csv("fundamentals_regime.csv", index_col=0, parse_dates=True)
    for name in ["QUALITY", "VALUE_MOMENTUM", "PBR_FSCORE", "PBR_FSCORE_VALUE_MOMENTUM"]:
        key = (name, 0.075, 2.0)
        if key in d:
            add(name, d[key]["trades"], regime_fund, MC_PANEL_497)
except FileNotFoundError:
    pass

# --------------------------------------------------------------------------- #
# survivor 11개: 신규 — US500 레짐 재사용(build_unified_regime.py가 이미 fetch)
# --------------------------------------------------------------------------- #
us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True)
regime_us500 = dt.classify_regime(us500, confirm_days=5)
with open("survivor_trades.pkl", "rb") as f:
    d = pickle.load(f)
for strat_name, trades in d.items():
    add(strat_name, trades, regime_us500, MC_PANEL_497)

# --------------------------------------------------------------------------- #
# S1-S20 나머지 13개(US+KR): 신규
# --------------------------------------------------------------------------- #
ks11 = dt.fetch_ohlcv("KS11", start="2014-09-01", end="2024-12-31", use_cache=True)
regime_kr = dt.classify_regime(ks11, confirm_days=5)
cross_sectional = {"A3_cross_sectional_momentum", "C3_low_volatility"}
with open("s1_s20_batch_trades.pkl", "rb") as f:
    d = pickle.load(f)
for (strat_name, market), payload in d.items():
    if strat_name in cross_sectional:
        continue  # r_multiple 없음 -> summarize 그대로는 안 맞음, 스킵(로드맵 항목)
    if market == "US":
        add(f"{strat_name}_US", payload["trades"], regime_us500, MC_PANEL_497)
    else:
        add(f"{strat_name}_KR", payload["trades"], regime_kr, MC_PANEL_KR)

yearly_out = pd.concat(yearly_tables, ignore_index=True)
tercile_out = pd.concat(tercile_tables, ignore_index=True)
yearly_out.to_csv("all_strategies_yearly_regime.csv", index=False)
tercile_out.to_csv("all_strategies_mktcap_tercile.csv", index=False)
print(f"저장: all_strategies_yearly_regime.csv ({len(yearly_out)}행), "
     f"all_strategies_mktcap_tercile.csv ({len(tercile_out)}행)")
print(f"커버된 전략: {yearly_out['strategy'].nunique()}개")
