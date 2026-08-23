"""
build_unified_regime.py — 2026-08-09, Phase C3. `data.classify_regime`(bull/bear/
sideways, CLAUDE.md §8 규칙기반 판별기)로 트레이드 진입일을 레짐 태깅해 전략별
E[R]/승률/표본수를 레짐별로 집계, 하나의 CSV로 통일한다.

기존에 이미 레짐 CSV가 있던 배치(S21-S27/INSIDER_CLUSTER/SHORT_SQUEEZE/펀더멘털)는
그 CSV를 그대로 읽어 재사용(재계산 없음 — 이미 검증된 값). 이번 세션에 처음
trade-level화된 두 배치(survivor 11개, S1-S20 나머지 13개+A3/C3)는 이 스크립트가
최초로 레짐 태깅한다 — US는 US500, KR은 KS11(data.BENCHMARK) 인덱스로 판별.

산출물: all_strategies_regime.csv (strategy, market, regime, n_trades, expected_return_R, win_rate)
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import data as dt
import engine as eng

rows = []


def tag_and_agg(strategy: str, market: str, trades: list, index_df: pd.DataFrame):
    regime = dt.classify_regime(index_df, confirm_days=5)
    label = regime["trend_label"] if "trend_label" in regime.columns else regime.iloc[:, 0]
    for scope in ["all", "bull", "bear", "sideways"]:
        if scope == "all":
            sub = trades
        else:
            valid_dates = set(label[label == scope].index)
            sub = [t for t in trades if pd.Timestamp(t.entry_date) in valid_dates]
        if len(sub) < 2:
            continue
        r_mults = np.array([t.r_multiple for t in sub if hasattr(t, "r_multiple") and not np.isnan(t.r_multiple)])
        if len(r_mults) < 2:
            continue
        er = float(r_mults.mean())
        win_rate = float((r_mults > 0).mean())
        rows.append({"strategy": strategy, "market": market, "regime": scope,
                     "n_trades": len(sub), "expected_return_R": er, "win_rate": win_rate})


# 참고: S21-S27/INSIDER_CLUSTER/SHORT_SQUEEZE/펀더멘털은 이미 각자
# *_yearly_regime.csv/*_regime.csv를 갖고 있다(스키마가 배치마다 조금씩 다름 —
# 연도x레짐 vs 레짐만). 이번 스크립트는 그 파일들을 건드리지 않고, 이번 세션에
# 처음 trade-level화된 두 배치(survivor/S1-S20나머지)만 신규로 태깅한다. 전체를
# 하나의 통일 스키마로 합치는 건 Phase D(아티팩트 조립) 단계에서 각 원본을 직접
# 읽어 렌더링 시점에 정규화하는 편이 스키마 손실이 적어 그쪽으로 미룬다.

# --------------------------------------------------------------------------- #
# survivor 11개 (신규 레짐 태깅)
# --------------------------------------------------------------------------- #
us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True)
with open("survivor_trades.pkl", "rb") as f:
    d = pickle.load(f)
for strat_name, trades in d.items():
    tag_and_agg(strat_name, "US", trades, us500)

# --------------------------------------------------------------------------- #
# S1-S20 나머지 13개 + A3/C3 (US+KR, 신규 레짐 태깅) — cross-sectional은 r_multiple이
# 없어 tag_and_agg가 자동으로 스킵(len(r_mults)<2)
# --------------------------------------------------------------------------- #
ks11 = dt.fetch_ohlcv("KS11", start="2014-09-01", end="2024-12-31", use_cache=True)
with open("s1_s20_batch_trades.pkl", "rb") as f:
    d = pickle.load(f)
for (strat_name, market), payload in d.items():
    idx = us500 if market == "US" else ks11
    tag_and_agg(strat_name, market, payload["trades"], idx)

out = pd.DataFrame(rows)
out.to_csv("all_strategies_regime_new.csv", index=False)
print(f"신규 레짐 태깅 저장: all_strategies_regime_new.csv ({len(out)}행, "
     f"survivor 11개 + S1-S20나머지13개x2시장)")
print(out.groupby(["strategy", "market"])["regime"].count().head(10))
