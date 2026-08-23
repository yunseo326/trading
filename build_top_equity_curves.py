"""
build_top_equity_curves.py — 2026-08-09, Phase D. CAGR 상위 전략들의 canonical
자본곡선(이미 각 배치의 trades pkl에 저장된 equity Series — 재백테스트 불필요)을
S22 MDD차트/KRW5M뷰어와 동일한 JSON 스키마([date,value,drawdown] 월간 포인트 +
peak/trough/recovery)로 추출한다. "전략마다 그래프" 요구를 ~93개 전체가 아니라
**CAGR 상위 12개**로 스코프(QUESTIONS.md 기록) — 나머지는 랭킹 테이블의 수치로만
비교 가능, 그래프가 필요하면 추가 확장.

산출물: artifact_build_all/top_equity_curves.json
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

CURVES = {}


def extract(name: str, equity: pd.Series, initial_capital: float = 100_000.0):
    if equity is None or len(equity) < 10:
        return
    eq = equity.dropna()
    monthly = eq.resample("ME").last().dropna()
    peak_ser = monthly.cummax()
    dd_ser = (monthly - peak_ser) / peak_ser
    mdd = float(dd_ser.min())
    trough_date = dd_ser.idxmin()
    peak_date = monthly.loc[:trough_date].idxmax()
    post_trough = monthly.loc[trough_date:]
    recovered = post_trough[post_trough >= peak_ser.loc[trough_date]]
    recovery_date = recovered.index[0] if len(recovered) else None
    points = [[d.strftime("%Y-%m-%d"), float(v), float(dd)]
             for d, v, dd in zip(monthly.index, monthly.values, dd_ser.values)]
    years = (monthly.index[-1] - monthly.index[0]).days / 365.25
    cagr = (monthly.iloc[-1] / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan
    CURVES[name] = {
        "points": points, "mdd": mdd, "cagr": float(cagr),
        "peak_date": peak_date.strftime("%Y-%m-%d"), "peak_value": float(monthly.loc[peak_date]),
        "trough_date": trough_date.strftime("%Y-%m-%d"), "trough_value": float(monthly.loc[trough_date]),
        "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date is not None else None,
    }
    print(f"{name}: CAGR {cagr:+.2%}, MDD {mdd:.1%}, {len(points)}pts")


# A3/C3 cross-sectional (US+KR)
with open("s1_s20_batch_trades.pkl", "rb") as f:
    d = pickle.load(f)
for name in ["A3_cross_sectional_momentum_US", "C3_low_volatility_US", "C3_low_volatility_KR",
            "S2_vcp_breakout_US"]:
    strat, market = name.rsplit("_", 1)
    key = (strat, market)
    if key in d:
        extract(name, d[key]["equity"])

# 펀더멘털 4종 canonical
with open("fundamentals_trades.pkl", "rb") as f:
    d = pickle.load(f)
for strat in ["VALUE_MOMENTUM", "PBR_FSCORE", "QUALITY", "PBR_FSCORE_VALUE_MOMENTUM"]:
    key = (strat, 0.075, 2.0)
    if key in d:
        extract(f"{strat}_US", d[key]["equity"])

# S22/S23 canonical
with open("new_strategies_trades.pkl", "rb") as f:
    d = pickle.load(f)
for strat in ["S22", "S23"]:
    key = (strat, 0.075, 2.0)
    if key in d:
        extract(f"{strat}_US", d[key]["equity"])

# 급등주모멘텀 2종 (stage1 대표)
with open("momentum_breakout_results.pkl", "rb") as f:
    d = pickle.load(f)
for screen in ["trend_template", "vcp_surge"]:
    key = ("stage1", screen)
    if key in d and "wf_summary" in d[key]:
        pass  # momentum_breakout_results.pkl은 equity Series를 안 남김(fold_detail만) - 스킵

with open("artifact_build_all/top_equity_curves.json", "w") as f:
    json.dump(CURVES, f)
print(f"\n저장: top_equity_curves.json ({len(CURVES)}개 전략)")
