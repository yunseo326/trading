"""
build_stoprr_breakdown.py — 2026-08-09, Phase C4 마무리. Phase C2에서 만든 -3/-5/-7%
xRR(1-4) 스윕 데이터(s1_s20_stoprr_trades.pkl, expensive_stoprr_trades.pkl)를
독립 1축 breakdown(stop 축 breakdown은 RR을 canonical=2.0 고정, RR 축 breakdown은
stop을 canonical=5%로 고정)으로 정리해 아티팩트용 JSON을 만든다. S21-S27 기존
5/7.5/10% 그리드도 같은 stop 축에 합쳐 하나의 연속 스펙트럼(3/5/7/7.5/10%)으로
보여준다.

산출물: artifact_build_all/unified_stoprr_breakdown.json
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

rows = []


def add(strategy, market, axis, value, n, er, win_rate):
    rows.append({"strategy": strategy, "market": market, "axis": axis, "value": value,
                "n_trades": n, "expected_return_R": er, "win_rate": win_rate})


def er_stats(trades):
    r = np.array([t.r_multiple for t in trades if not np.isnan(t.r_multiple)])
    if len(r) < 5:
        return None
    return len(r), float(r.mean()), float((r > 0).mean())


# S1-S20 나머지 13개 (신규 -3/-5/-7% + 기존 canonical 7.5%)
with open("s1_s20_stoprr_trades.pkl", "rb") as f:
    d1 = pickle.load(f)
with open("s1_s20_batch_trades.pkl", "rb") as f:
    d1_canon = pickle.load(f)  # canonical: rr=3.0 고정, stop=strategies.py 기본값(ATR 기반, 여기선 비교축 아님)

for (name, market, stop_pct, rr), payload in d1.items():
    stats = er_stats(payload["trades"])
    if stats is None:
        continue
    n, er, wr = stats
    if rr == 2.0:  # stop 축 breakdown: RR=2.0 고정
        add(name, market, "stop_pct", stop_pct, n, er, wr)
    if stop_pct == 0.05:  # RR 축 breakdown: stop=5% 고정
        add(name, market, "rr", rr, n, er, wr)

# S25/S26/INSIDER_CLUSTER/SHORT_SQUEEZE: 신규 -3/-5/-7% + 기존 5/7.5/10%
with open("expensive_stoprr_trades.pkl", "rb") as f:
    d2 = pickle.load(f)
with open("s25_s26_trades.pkl", "rb") as f:
    d2b = pickle.load(f)
with open("insider_cluster_trades.pkl", "rb") as f:
    d2c = pickle.load(f)
with open("short_interest_trades.pkl", "rb") as f:
    d2d = pickle.load(f)

combined = dict(d2)
for src in (d2b, d2c, d2d):
    for key, payload in src.items():
        combined.setdefault(key, payload)

for (name, stop_pct, rr), payload in combined.items():
    stats = er_stats(payload["trades"])
    if stats is None:
        continue
    n, er, wr = stats
    if rr == 2.0:
        add(name, "US", "stop_pct", stop_pct, n, er, wr)
    if stop_pct == 0.05:
        add(name, "US", "rr", rr, n, er, wr)

# S21-S24: 기존 5/7.5/10% 그리드에서 같은 축 추출
with open("new_strategies_trades.pkl", "rb") as f:
    d3 = pickle.load(f)
for (name, stop_pct, rr), payload in d3.items():
    stats = er_stats(payload["trades"])
    if stats is None:
        continue
    n, er, wr = stats
    if rr == 2.0:
        add(name, "US", "stop_pct", stop_pct, n, er, wr)
    if stop_pct == 0.075:
        add(name, "US", "rr", rr, n, er, wr)

# 펀더멘털 4종
try:
    with open("fundamentals_trades.pkl", "rb") as f:
        d4 = pickle.load(f)
    for (name, stop_pct, rr), payload in d4.items():
        stats = er_stats(payload["trades"])
        if stats is None:
            continue
        n, er, wr = stats
        if rr == 2.0:
            add(name, "US", "stop_pct", stop_pct, n, er, wr)
        if stop_pct == 0.075:
            add(name, "US", "rr", rr, n, er, wr)
except FileNotFoundError:
    pass

out = pd.DataFrame(rows)
out.to_csv("all_strategies_stoprr_breakdown.csv", index=False)
with open("artifact_build_all/unified_stoprr_breakdown.json", "w") as f:
    f.write(out.where(pd.notna(out), None).to_json(orient="records"))
print(f"저장: all_strategies_stoprr_breakdown.csv / unified_stoprr_breakdown.json ({len(out)}행)")
print(out.groupby("axis")["strategy"].nunique())
