"""
dashboard.py — build a self-contained results dashboard (no external CDN).

Run:  python dashboard.py   ->  writes dashboard.html (open in any browser).

P4-2: load_data() now parses live results from CSV instead of an embedded
dict — re-running `tournament.py` then `walkforward.py` then this script
picks up whatever the latest backtest produced, no manual editing.

Inputs (all optional individually; missing files degrade that panel rather
than crashing — see _read_csv):
    tournament_group_a.csv       — strategy x market x regime edge matrix (P4)
    tournament_group_b.csv       — sizing sweep (B1/B2/B3, §8) on the winning edge
    walkforward_rolling_summary.csv — P1-1 multi-fold rolling OOS verdicts (preferred)
    walkforward_oos.csv          — legacy single-split OOS (fallback if the
                                    rolling file hasn't been generated yet)
"""

from __future__ import annotations

import csv
import html
import json
import math
import os

STRATEGY_LABELS = {
    "A1_volatility_breakout": "A1 변동성돌파",
    "A2_timeseries_momentum": "A2 시계열모멘텀",
    "C1_mean_reversion": "C1 평균회귀",
    "C2_support_resistance": "C2 지지저항",
    "A3_cross_sectional_momentum": "A3 횡단면모멘텀",
    "C3_low_volatility": "C3 저변동성",
    # 2026-07-19 알파 확장 라운드 (§5) — OOS 패널(walkforward_rolling_summary.csv)에서만
    # 쓰임; tournament_group_a.csv(P4 스냅샷)는 재생성 전이라 엣지 매트릭스에는 아직 안 뜸.
    "S1_gap_and_go": "S1 갭앤고",
    "S2_vcp_breakout": "S2 VCP돌파",
    "S3_darvas_box": "S3 다바스박스",
    "S4_rsi2_reversion": "S4 RSI(2)회귀",
    "S5_high_tight_flag": "S5 급등눌림목",
    "S6_new_high_momentum": "S6 신고가모멘텀",
    "S7_ttm_squeeze": "S7 TTM스퀴즈",
    "S8_lw_volatility_breakout": "S8 LW변동성돌파",
    "S9_ema_pullback_continuation": "S9 EMA눌림목",
    "S10_turtle_soup_reversal": "S10 터틀수프반전",
    "S11_golden_cross": "S11 골든크로스",
    "S12_episodic_pivot": "S12 에피소딕피벗",
    "S13_nr7_breakout": "S13 NR7돌파",
    "S14_adx_trend_breakout": "S14 ADX추세돌파",
    "S15_week52_low_reversal": "S15 52주신저가회귀",
    "S16_turn_of_month": "S16 월말월초계절성",
    "S17_fibonacci_retracement_bounce": "S17 피보나치되돌림",
    "S18_pre_holiday_effect": "S18 휴장일직전",
}
SINGLE_NAME_ORDER = ["A1_volatility_breakout", "A2_timeseries_momentum",
                     "C1_mean_reversion", "C2_support_resistance"]
CROSS_ORDER = ["A3_cross_sectional_momentum", "C3_low_volatility"]
REGIME_ORDER = {
    "US": ["bear_2022", "recovery_2023", "bull_2024"],
    "KR": ["bear_2022", "recovery_2023", "weak_2024"],
}


def _read_csv(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(row: dict, key: str, default=float("nan")) -> float:
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Data (parsed from CSV — see module docstring)
# --------------------------------------------------------------------------- #

ENTRY_STYLE_LABELS = {"all_in": "올인", "scaled_2way": "2분할", "scaled_3way": "3분할"}


def load_data(data_dir: str = ".") -> dict:
    path = lambda name: os.path.join(data_dir, name)
    group_a = _read_csv(path("tournament_group_a.csv"))
    group_b = _read_csv(path("tournament_group_b.csv"))
    rolling = _read_csv(path("walkforward_rolling_summary.csv"))
    legacy_oos = _read_csv(path("walkforward_oos.csv"))
    montecarlo = _read_csv(path("montecarlo_distribution.csv"))

    # --- 01 matrix (single-name) — E[R] 기준 (2026-07-20 방향전환) ---------
    cells: dict = {}
    for row in group_a:
        if row.get("type") != "single_name" or row["strategy"] not in SINGLE_NAME_ORDER:
            continue
        label = STRATEGY_LABELS[row["strategy"]]
        n = int(_f(row, "n_trades", 0))
        if n == 0:
            cells[(label, row["market"], row["regime"])] = None
            continue
        cells[(label, row["market"], row["regime"])] = (
            _f(row, "expected_return_pct_of_principal") * 100, _f(row, "expected_return_R"),
            _f(row, "win_rate_p") * 100, _f(row, "cagr") * 100, n, row.get("verdict", ""),
        )
    col_order = [(mk, rg) for mk in ("US", "KR") for rg in REGIME_ORDER[mk]]
    matrix = {"row_order": [STRATEGY_LABELS[s] for s in SINGLE_NAME_ORDER],
             "col_order": col_order, "cells": cells}

    # --- 02 cross-sectional --------------------------------------------
    cross = []
    for row in group_a:
        if row.get("type") != "cross_sectional" or row["strategy"] not in CROSS_ORDER:
            continue
        n = int(_f(row, "n_trades", 0))
        if n == 0:
            continue
        cross.append((STRATEGY_LABELS[row["strategy"]], row["market"], row["regime"],
                     _f(row, "win_rate_p") * 100, _f(row, "cagr") * 100, n, n < 20))

    # --- 03 walk-forward OOS survival — E[R] 기준 3-상태 판정 ---------------
    oos: dict[str, list] = {"US": [], "KR": []}
    oos_detail: dict[tuple, str] = {}
    if rolling:
        for row in rolling:
            mk = row["market"]
            if mk not in oos or row["strategy"] not in STRATEGY_LABELS:
                continue
            n_pass = int(_f(row, "n_folds_is_passed", 0))
            fv = row.get("final_verdict", "")
            if n_pass < 5:
                status = "is_fail"
            elif fv == "생존":
                status = "survive"
            elif fv == "참고용(표본부족)":
                status = "insufficient"
            else:
                status = "collapse"
            label = STRATEGY_LABELS[row["strategy"]]
            oos[mk].append((label, status))
            frac = _f(row, "survival_fraction")
            er = _f(row, "expected_return_R")
            pct = _f(row, "expected_return_pct_of_principal")
            n_oos = int(_f(row, "n_oos_trades_pooled", 0))
            detail = f"{int(_f(row,'n_folds_oos_survived',0))}/{n_pass} 폴드 생존"
            if not math.isnan(frac):
                detail += f" ({frac*100:.0f}%)"
            if not math.isnan(pct):
                detail += f" · 원금대비 {pct*100:+.2f}%/트레이드(E[R]={er:+.2f}R) · OOS n={n_oos}"
            oos_detail[(mk, label)] = detail
    elif legacy_oos:
        for row in legacy_oos:
            mk = row["market"]
            if mk not in oos or row["strategy"] not in STRATEGY_LABELS:
                continue
            if row.get("IS_passed", "False") != "True":
                status = "is_fail"
            elif row.get("OOS_survived", "False") == "True":
                status = "survive"
            else:
                status = "collapse"
            oos[mk].append((STRATEGY_LABELS[row["strategy"]], status))

    # --- 04 sizing (Group B) — 베팅비율 x 진입방식 그리드 (2026-07-20) -------
    sizing_grid = [{
        "entry_style": r.get("entry_style", ""), "risk_pct": _f(r, "param") * 100,
        "return_pct": _f(r, "median_return_pct_of_principal") * 100,
        "ruin_pct": _f(r, "practical_risk_of_ruin") * 100,
        "n_trades": int(_f(r, "n_trades", 0)),
    } for r in group_b if r.get("sweep") == "risk_pct_x_entry_style"]

    best_edge = None
    if group_b:
        best_edge = f"{STRATEGY_LABELS.get(group_b[0]['strategy'], group_b[0]['strategy'])} / {group_b[0]['market']}"

    # --- 05 Monte Carlo 확률분포 ------------------------------------------
    mc = {}
    if montecarlo:
        r = montecarlo[0]
        mc = {
            "strategy": STRATEGY_LABELS.get(r.get("strategy", ""), r.get("strategy", "")),
            "market": r.get("market", ""), "entry_style": r.get("entry_style", ""),
            "risk_pct": _f(r, "risk_pct") * 100,
            "p5": _f(r, "p5") * 100, "p10": _f(r, "p10") * 100, "p25": _f(r, "p25") * 100,
            "p50": _f(r, "p50") * 100, "p75": _f(r, "p75") * 100, "p90": _f(r, "p90") * 100,
            "p95": _f(r, "p95") * 100,
            "prob_profit": _f(r, "prob_profit") * 100,
            "prob_loss_50pct_or_worse": _f(r, "prob_loss_50pct_or_worse") * 100,
            "n_trades": int(_f(r, "n_trades", 0)), "n_sims": int(_f(r, "n_sims", 0)),
        }

    # --- 06 "내 투자 방식 예측기" — 클라이언트 사이드 부트스트랩용 원자료 ------
    predictor_data = {}
    pred_path = path("predictor_data.json")
    if os.path.exists(pred_path):
        with open(pred_path, encoding="utf-8") as f:
            predictor_data = json.load(f)

    # --- 07 실 수익곡선 (TASKS.md P4-3) — walk-forward 실제 OOS 폴드 수익률을
    # 그대로 이어붙인 진짜(합성 아닌) 지수화 자산곡선. 폴드별 집계치만으로
    # 만들 수 있어 새 백테스트 불필요(§3-12와 동일 방법론).
    equity_curves: dict[str, list[dict]] = {}
    ec_rows = _read_csv(path("equity_curves.csv"))
    for row in ec_rows:
        equity_curves.setdefault(row["strategy"], []).append(
            {"date": row["date"], "equity_index": _f(row, "equity_index")})

    return {"matrix": matrix, "cross": cross, "oos": oos, "oos_detail": oos_detail,
           "sizing_grid": sizing_grid, "best_edge": best_edge, "montecarlo": mc,
           "using_rolling_oos": bool(rolling), "predictor_data": predictor_data,
           "equity_curves": equity_curves}


# --------------------------------------------------------------------------- #
# Color / format helpers
# --------------------------------------------------------------------------- #

def _lerp(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))

NEG = (218, 54, 51)      # #DA3633
NEUTRAL = (42, 50, 61)   # #2A323D
POS = (46, 160, 67)      # #2EA043

def er_color(er: float) -> str:
    """Diverging color for E[R] (R-multiple, 2026-07-20 방향전환 — margin_over_p_star
    대체), clamped to [-0.3, +0.6] based on observed strategy E[R] ranges (ALPHA_LOG.md)."""
    if math.isnan(er):
        return f"rgb{NEUTRAL}"
    if er >= 0:
        t = min(er, 0.6) / 0.6
        r, g, b = _lerp(NEUTRAL, POS, t)
    else:
        t = min(-er, 0.3) / 0.3
        r, g, b = _lerp(NEUTRAL, NEG, t)
    return f"rgb({r},{g},{b})"


def ruin_color(ruin_pct: float) -> str:
    """Green at 0% practical ruin risk, red by 50%+ — used for the sizing grid."""
    if math.isnan(ruin_pct):
        return f"rgb{NEUTRAL}"
    t = min(max(ruin_pct, 0), 50) / 50
    r, g, b = _lerp(POS, NEG, t)
    return f"rgb({r},{g},{b})"

def money(v: float) -> str:
    if v <= 0:
        return "$0"
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if v >= div:
            return f"${v/div:.1f}{unit}"
    return f"${v:.0f}"

def esc(s) -> str:
    return html.escape(str(s))


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #

def render_heatmap(m: dict) -> str:
    regimes = m["col_order"]
    head = "".join(
        f'<th class="col"><span class="mkt {mk.lower()}">{mk}</span>'
        f'<span class="rgm">{esc(rg.replace("_", " "))}</span></th>'
        for mk, rg in regimes
    )
    rows = ""
    for strat in m["row_order"]:
        tds = ""
        for mk, rg in regimes:
            c = m["cells"].get((strat, mk, rg))
            if c is None:
                tds += '<td class="cell muted" title="표본 작음 / 대체로 약함">·</td>'
            else:
                pct, er, p, cagr, n, verdict = c
                bg = er_color(er)  # color scale still keyed off R (already tuned), display is %
                sign = "+" if pct >= 0 else ""
                tip = f"원금대비 {sign}{pct:.2f}%/트레이드  E[R]={er:+.2f}R  win%={p:.1f}%  CAGR={cagr:+.1f}%  n={n}  {verdict}"
                tds += (f'<td class="cell" style="background:{bg}" title="{esc(tip)}">'
                        f'<b>{sign}{pct:.2f}%</b><small>n{n}</small></td>')
        rows += f'<tr><th class="rowlab">{esc(strat)}</th>{tds}</tr>'
    return (f'<table class="heat"><thead><tr><th class="corner">전략 \\ 시장·레짐</th>'
            f'{head}</tr></thead><tbody>{rows}</tbody></table>')


def render_cross(cross: list) -> str:
    items = ""
    for name, mk, rg, wr, cagr, n, warn in cross:
        w = ' <span class="flag">n={}</span>'.format(n) if warn else ""
        items += (f'<div class="crow"><span class="cname">{esc(name)}</span>'
                  f'<span class="cmkt {mk.lower()}">{mk}</span>'
                  f'<span class="crgm">{esc(rg.replace("_"," "))}</span>'
                  f'<span class="cwr">승률 {wr:.1f}%</span>'
                  f'<span class="ccagr">CAGR {cagr:+.0f}%{w}</span></div>')
    return f'<div class="cross">{items}</div>'


def render_oos(oos: dict, oos_detail: dict) -> str:
    label = {"survive": ("생존", "ok"), "collapse": ("OOS 붕괴", "bad"),
             "is_fail": ("IS 탈락", "warn"), "insufficient": ("참고용(표본부족)", "insuff")}
    cols = ""
    for mk in ("US", "KR"):
        badges = ""
        for name, status in oos[mk]:
            txt, cls = label[status]
            detail = oos_detail.get((mk, name), "")
            title = f' title="{esc(detail)}"' if detail else ""
            badges += f'<div class="badge {cls}"{title}><span>{esc(name)}</span><em>{txt}</em></div>'
        cols += f'<div class="ooscol"><h4><span class="mkt {mk.lower()}">{mk}</span></h4>{badges}</div>'
    return f'<div class="oos">{cols}</div>'


def _bar_rows(data, value_fn, label_fn, color_fn, vmax=None, note_fn=None):
    """Generic horizontal bar rows scaled to vmax (abs)."""
    vmax = vmax or max(abs(value_fn(d)) for d in data) or 1
    out = ""
    for d in data:
        v = value_fn(d)
        w = max(1.5, abs(v) / vmax * 100)
        note = f'<span class="note">{note_fn(d)}</span>' if note_fn else ""
        out += (f'<div class="barrow"><span class="blab">{label_fn(d)}</span>'
                f'<span class="btrack"><span class="bfill" style="width:{w:.1f}%;'
                f'background:{color_fn(d)}"></span></span>{note}</div>')
    return out


def render_sizing_grid(grid: list[dict]) -> str:
    """베팅비율(risk_pct) x 진입방식(올인/분할) 그리드 (2026-07-20, 레버리지/Kelly
    sweep 대체). 셀 = 원금 대비 중앙값 수익률(부트스트랩), 배경색 = 실질적 파산확률."""
    if not grid:
        return ('<div class="chart wide"><div class="ctitle">베팅비율 × 진입방식 스윕</div>'
                '<p class="ctake">데이터 없음</p></div>')
    styles = [s for s, _ in [("all_in", 1), ("scaled_2way", 2), ("scaled_3way", 3)]
             if any(d["entry_style"] == s for d in grid)]
    risk_pcts = sorted({d["risk_pct"] for d in grid})
    by_key = {(d["entry_style"], d["risk_pct"]): d for d in grid}

    head = "".join(f'<th class="col">{rp:g}%</th>' for rp in risk_pcts)
    rows = ""
    for style in styles:
        tds = ""
        for rp in risk_pcts:
            d = by_key.get((style, rp))
            if d is None or math.isnan(d["return_pct"]):
                tds += '<td class="cell muted">·</td>'
                continue
            bg = ruin_color(d["ruin_pct"])
            sign = "+" if d["return_pct"] >= 0 else ""
            tip = f"원금대비 중앙값 {sign}{d['return_pct']:.0f}%  실질파산확률 {d['ruin_pct']:.0f}%  n={d['n_trades']}"
            tds += (f'<td class="cell" style="background:{bg}" title="{esc(tip)}">'
                    f'<b>{sign}{d["return_pct"]:.0f}%</b><small>파산{d["ruin_pct"]:.0f}%</small></td>')
        rows += f'<tr><th class="rowlab">{esc(ENTRY_STYLE_LABELS.get(style, style))}</th>{tds}</tr>'

    return (f'<div class="chart wide"><div class="ctitle">베팅비율 × 진입방식 스윕 '
            f'<span class="csub">셀=원금 대비 중앙값 수익률(부트스트랩) · 배경색=실질적 파산확률(MaxDD&gt;90%)</span></div>'
            f'<table class="heat sizing-heat"><thead><tr><th class="corner">진입방식 \\ 베팅비율</th>'
            f'{head}</tr></thead><tbody>{rows}</tbody></table>'
            f'<p class="ctake">레버리지 sweep과 Kelly 강제 사이징은 폐기됐다(ALPHA_LOG.md — '
            f'"레버리지는 손해"가 이미 실증됨). 베팅비율은 순수 실험 변수, 올인/분할진입은 둘 다 '
            f'테스트 — 초록에 가까울수록 안전, 빨강에 가까울수록 파산위험이 크다.</p></div>')


def render_montecarlo(mc: dict) -> str:
    """확률분포 패널 (CLAUDE.md §10) — 단일 확정 수치가 아니라 부트스트랩으로 얻은
    원금 대비 수익률 분포(p5~p95)를 보여준다."""
    if not mc:
        return ('<div class="chart wide"><div class="ctitle">몬테카를로 확률분포</div>'
                '<p class="ctake">데이터 없음</p></div>')
    W, H = 640, 130
    padL, padR, padT = 60, 60, 30
    lo = min(mc["p5"], 0) - 5
    hi = max(mc["p95"], 0) + 5
    def X(v):
        return padL + (v - lo) / (hi - lo) * (W - padL - padR)
    zero_x = X(0)
    y_mid = padT + 30

    whisker = f'<line x1="{X(mc["p5"]):.1f}" y1="{y_mid}" x2="{X(mc["p95"]):.1f}" y2="{y_mid}" stroke="#586170" stroke-width="2"/>'
    box = (f'<rect x="{X(mc["p25"]):.1f}" y="{y_mid-16}" width="{X(mc["p75"])-X(mc["p25"]):.1f}" height="32" '
          f'rx="4" fill="rgba(79,209,197,0.28)" stroke="#4FD1C5" stroke-width="1.5"/>')
    median_line = (f'<line x1="{X(mc["p50"]):.1f}" y1="{y_mid-16}" x2="{X(mc["p50"]):.1f}" y2="{y_mid+16}" '
                   f'stroke="#E6EDF3" stroke-width="2.5"/>')
    zero_line = (f'<line x1="{zero_x:.1f}" y1="{padT}" x2="{zero_x:.1f}" y2="{y_mid+40}" '
                f'stroke="#8B98A9" stroke-dasharray="3 3"/>'
                f'<text x="{zero_x:.1f}" y="{padT-8}" class="ax" text-anchor="middle">0%</text>')
    labels = "".join(
        f'<text x="{X(mc[k]):.1f}" y="{y_mid+40}" class="ax" text-anchor="middle">{mc[k]:+.0f}%</text>'
        for k in ("p5", "p50", "p95"))

    svg = (f'<svg viewBox="0 0 {W} {H}" class="svg" role="img" aria-label="원금 대비 수익률 확률분포">'
          f'{zero_line}{whisker}{box}{median_line}{labels}</svg>')

    style_lbl = ENTRY_STYLE_LABELS.get(mc["entry_style"], mc["entry_style"])
    caption = (f'<b>{esc(mc["strategy"])} / {esc(mc["market"])}</b>({style_lbl} · 베팅비율 '
              f'{mc["risk_pct"]:.0f}%) 기준, {mc["n_trades"]}회 트레이드 후 원금 대비 수익률을 '
              f'과거 R분포에서 {mc["n_sims"]:,}회 리샘플링한 결과: 90% 구간 '
              f'<b>{mc["p5"]:+.0f}%~{mc["p95"]:+.0f}%</b>, 중앙값 <b>{mc["p50"]:+.0f}%</b>. '
              f'이익 확률 {mc["prob_profit"]:.0f}%, 원금 50%+ 손실 확률 {mc["prob_loss_50pct_or_worse"]:.0f}%. '
              f'<b>이것은 확정된 수익 예측이 아니라 과거 트레이드의 R분포를 리샘플링한 확률분포다 '
              f'— 미래 수익을 보장하지 않는다.</b> 또한 이 시뮬레이션은 <b>무제한 자본 수용력을 '
              f'가정</b>한다 — 복리로 포지션이 아무리 커져도 같은 R분포·같은 슬리피지가 그대로 '
              f'적용된다고 본다. 실제로는 계좌가 커질수록 그 종목의 일일 거래대금을 넘어서는 '
              f'사이즈가 되어 슬리피지가 악화되고 체결 자체가 어려워지므로, 특히 수익률이 매우 '
              f'큰 구간의 수치는 실제보다 낙관적일 수 있다(QUESTIONS.md §15-b).')

    return (f'<div class="chart wide"><div class="ctitle">몬테카를로 확률분포 '
            f'<span class="csub">원금 대비 수익률 · 상자=25~75%ile, 수염=5~95%ile, 흰선=중앙값</span></div>'
            f'{svg}<p class="ctake">{caption}</p></div>')


EQUITY_PALETTE = [
    "#7EE0D6", "#F0B37E", "#C99A4A", "#8FA8F0", "#E2929E", "#9FD671",
    "#D6A6F0", "#6FB8E0", "#E0A0D6", "#B8C87E", "#E0C070",
]


def render_equity_curves(equity_curves: dict) -> str:
    """
    TASKS.md P4-3 "실 수익곡선 출력" — 요약 지표만 있던 걸 실제 지수화 자산곡선으로
    보완. 부트스트랩/합성이 아니라 walk-forward가 이미 계산해둔 실제 OOS 폴드별
    수익률을 시간순 그대로 이어붙인 것(§3-12와 동일 방법론) — 폴드 해상도(6개월
    단위 계단형)라 일별 곡선처럼 매끈하지는 않지만 전부 실제 검증된 수치다.
    """
    if not equity_curves:
        return ('<div class="chart wide"><div class="ctitle">실 수익곡선</div>'
                '<p class="ctake">equity_curves.csv 없음.</p></div>')

    W, H = 920, 380
    padL, padR, padT, padB = 56, 20, 20, 30
    all_vals = [pt["equity_index"] for pts in equity_curves.values() for pt in pts]
    lo, hi = min(all_vals) * 0.97, max(all_vals) * 1.03
    all_dates = [pt["date"] for pts in equity_curves.values() for pt in pts]
    t0, t1 = min(all_dates), max(all_dates)
    import datetime as _dt
    d0 = _dt.date.fromisoformat(t0)
    d1 = _dt.date.fromisoformat(t1)
    span_days = max((d1 - d0).days, 1)

    def X(dstr):
        d = _dt.date.fromisoformat(dstr)
        return padL + (d - d0).days / span_days * (W - padL - padR)

    def Y(v):
        return padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB)

    base_y = Y(100)
    grid = (f'<line x1="{padL}" y1="{base_y:.1f}" x2="{W-padR}" y2="{base_y:.1f}" '
           f'stroke="#8B98A9" stroke-dasharray="3 3"/><text x="{padL-8}" y="{base_y+4:.1f}" class="ax" '
           f'text-anchor="end">100(원금)</text>')

    order = sorted(k for k in equity_curves if k != "COMBINED_11_EQUAL_WEIGHT")
    lines = []
    legend_items = []
    for i, name in enumerate(order):
        pts = equity_curves[name]
        color = EQUITY_PALETTE[i % len(EQUITY_PALETTE)]
        path_str = " ".join(f"{X(p['date']):.1f},{Y(p['equity_index']):.1f}" for p in pts)
        lines.append(f'<polyline points="{path_str}" fill="none" stroke="{color}" '
                     f'stroke-width="1.3" opacity="0.55"/>')
        final_v = pts[-1]["equity_index"]
        legend_items.append(
            f'<span class="eqlegend-item"><span class="eqdot" style="background:{color}"></span>'
            f'{esc(STRATEGY_LABELS.get(name, name))} <b>{final_v:.0f}</b></span>')

    if "COMBINED_11_EQUAL_WEIGHT" in equity_curves:
        pts = equity_curves["COMBINED_11_EQUAL_WEIGHT"]
        path_str = " ".join(f"{X(p['date']):.1f},{Y(p['equity_index']):.1f}" for p in pts)
        lines.append(f'<polyline points="{path_str}" fill="none" stroke="#E6EDF3" stroke-width="3"/>')
        final_v = pts[-1]["equity_index"]
        lines.append(f'<circle cx="{X(pts[-1]["date"]):.1f}" cy="{Y(final_v):.1f}" r="4" fill="#E6EDF3"/>')
        legend_items.insert(0,
            f'<span class="eqlegend-item"><span class="eqdot" style="background:#E6EDF3"></span>'
            f'<b>11개 균등가중 합산</b> <b>{final_v:.0f}</b></span>')

    svg = (f'<svg viewBox="0 0 {W} {H}" class="svg" role="img" aria-label="실 수익곡선">'
          f'{grid}{"".join(lines)}</svg>')

    return (f'<div class="chart wide"><div class="ctitle">실 수익곡선 (walk-forward 실제 OOS, '
            f'지수화 100=원금)<span class="csub">폴드 해상도(6개월 단위) · risk_pct 1% 기본값 '
            f'기준 · 2010-2024</span></div>{svg}'
            f'<div class="eqlegend">{"".join(legend_items)}</div>'
            f'<p class="ctake">부트스트랩이나 합성이 아니라 walk-forward가 실제로 산출한 '
            f'폴드별 OOS 수익률을 시간순으로 그대로 이어붙인 곡선이다(§3-12 방법론) — '
            f'폴드 해상도라 계단형으로 보이지만 전부 실제 검증치. 11개를 균등가중으로 합치면'
            f'(흰색 굵은 선) 개별 전략보다 변동이 완만해지는 다각화 효과가 그대로 보인다.</p>'
            f'</div>')


def render_predictor(predictor_data: dict) -> str:
    """
    "내 투자 방식 예측기" (2026-07-22, 사용자 지시 §3) — 시작 자본/베팅비율/전략(들)/
    투자 기간을 입력받아 부트스트랩 시뮬레이션으로 예상 CAGR·N개월 후 자산·MaxDD·실질적
    파산확률을 보여준다. dashboard.html은 서버 없는 정적 페이지이므로 계산은 전부
    브라우저 안에서(클라이언트 사이드 JS) 실행 — 각 전략의 실제(walk-forward 생존 확인된)
    R-multiple 배열을 JSON으로 그대로 심어 넣고, engine.predict_investment_outcome/
    bootstrap_sizing_paths와 동일한 로직(리샘플링 복리 시뮬레이션)을 JS로 재구현한다.
    """
    if not predictor_data:
        return ('<div class="chart wide"><div class="ctitle">내 투자 방식 예측기</div>'
                '<p class="ctake">predictor_data.json 없음 — tournament.get_survivor_trades()로 생성 필요.</p></div>')

    checkboxes = "".join(
        f'<label><input type="checkbox" value="{esc(name)}" '
        f'{"checked" if i < 3 else ""}>{esc(STRATEGY_LABELS.get(name, name))} '
        f'<span class="note" style="min-width:0">(n={v["n"]})</span></label>'
        for i, (name, v) in enumerate(sorted(predictor_data.items())))

    data_json = json.dumps(predictor_data, ensure_ascii=False)

    js = f"""
<script>
const PREDICTOR_DATA = {data_json};
// 2026-07-22: 처음엔 선택한 전략들의 R-multiple을 그냥 하나로 풀링했는데(ALPHA_LOG.md
// §3-13에서 실제로 이 버그를 발견) — 그러면 시뮬레이션되는 트레이드 "빈도"가 선택한
// 전략 수만큼 그대로 합산돼(예: 11개 전략 x 각자 연 150회 = 연 1,650회로 뻥튀기) 복리가
// 비현실적으로 폭발한다. 자본을 전략 수만큼 균등분할하고 각 전략을 "자기 실제 빈도"로
// 독립 시뮬레이션하는 걸로 고쳤는데(라운드마다 그 전략의 상대빈도만큼의 확률로만 발동),
// 그 버전도 "포지션 가치"(주수x가격)를 전혀 계산 안 해서 스탑이 타이트한 트레이드가
// 서브계좌 자본 전체보다 큰 매수금액을 요구할 수 있다는 걸 놓쳤다(500만원 시나리오
// 워크스루에서 발견, ALPHA_LOG.md §3-17) — 지금은 진입/청산을 실제 시각순으로 걷고
// N=리스크금액/스탑폭 포지션 사이징을 강제해서, 그 서브계좌의 가용현금 안에서만 진입
// 가능하도록 한다(engine.bootstrap_multi_strategy_paths_capital_constrained와 동일 로직).
function runPredictor(){{
  const boxes = document.querySelectorAll('.predictor-strats input:checked');
  const selected = Array.from(boxes).map(b => b.value);
  const out = document.getElementById('predictor-out');
  if (selected.length === 0) {{ alert('전략을 하나 이상 선택하세요'); return; }}
  const capital = parseFloat(document.getElementById('p-capital').value) || 100000;
  const riskPct = (parseFloat(document.getElementById('p-riskpct').value) || 1) / 100;
  const months = parseFloat(document.getElementById('p-months').value) || 12;
  const years = months / 12;
  const horizonDays = 365.25 * years;
  const nSims = 400;
  const n = selected.length;

  const rArrays = selected.map(name => PREDICTOR_DATA[name].r);
  const stopPctArrays = selected.map(name => PREDICTOR_DATA[name].stopPct);
  const holdDaysArrays = selected.map(name => PREDICTOR_DATA[name].holdDays);
  const tradesPerStrategy = selected.map(name => {{
    const tpy = 365.25 / PREDICTOR_DATA[name].daysPerTrade;
    return Math.max(1, Math.round(tpy * years));
  }});
  const maxRounds = Math.max(...tradesPerStrategy);
  const fireProb = tradesPerStrategy.map(t => t / maxRounds);
  const capPerStrategy = capital / n;

  const finals = new Array(nSims);
  const maxdds = new Array(nSims);
  let ruinCount = 0;
  for (let s = 0; s < nSims; s++) {{
    const freeCash = new Array(n).fill(capPerStrategy);
    const openPositions = [];  // {{ strategyIdx, exitDay, buyValue, riskAmount, r }}
    let runningMax = capital, maxdd = 0;
    for (let round = 0; round < maxRounds; round++) {{
      const day = round / maxRounds * horizonDays;
      // free up matured positions
      for (let k = openPositions.length - 1; k >= 0; k--) {{
        const pos = openPositions[k];
        if (pos.exitDay <= day) {{
          const proceeds = pos.buyValue + pos.riskAmount * pos.r;
          freeCash[pos.strategyIdx] += Math.max(proceeds, 0);
          openPositions.splice(k, 1);
        }}
      }}
      for (let i = 0; i < n; i++) {{
        if (Math.random() < fireProb[i]) {{
          const idx = (Math.random() * rArrays[i].length) | 0;
          const r = rArrays[i][idx];
          const stopPct = stopPctArrays[i][idx];
          const holdDays = holdDaysArrays[i][idx];
          if (stopPct > 0) {{
            const riskAmount = freeCash[i] * riskPct;
            const buyValue = riskAmount / stopPct;
            if (buyValue > 0 && buyValue <= freeCash[i]) {{
              freeCash[i] -= buyValue;
              openPositions.push({{strategyIdx: i, exitDay: day + Math.max(holdDays, 1),
                                  buyValue, riskAmount, r}});
            }}
          }}
        }}
      }}
      const openValue = openPositions.reduce((a, p) => a + p.buyValue, 0);
      const total = freeCash.reduce((a, b) => a + b, 0) + openValue;
      if (total > runningMax) runningMax = total;
      const dd = runningMax > 0 ? total / runningMax - 1 : 0;
      if (dd < maxdd) maxdd = dd;
    }}
    // settle any still-open positions at the horizon using their own r
    for (const pos of openPositions) {{
      const proceeds = pos.buyValue + pos.riskAmount * pos.r;
      freeCash[pos.strategyIdx] += Math.max(proceeds, 0);
    }}
    finals[s] = freeCash.reduce((a, b) => a + b, 0);
    maxdds[s] = maxdd;
    if (maxdd <= -0.9) ruinCount++;
  }}
  finals.sort((a, b) => a - b);
  maxdds.sort((a, b) => a - b);
  const pct = (arr, p) => arr[Math.min(arr.length - 1, Math.max(0, Math.round(p / 100 * (arr.length - 1))))];
  const median = pct(finals, 50);
  const mean = finals.reduce((a, b) => a + b, 0) / nSims;
  const cagr = (years > 0 && median > 0) ? Math.pow(median / capital, 1 / years) - 1 : NaN;
  const medMaxDD = pct(maxdds, 50);
  const fmt = v => v.toLocaleString('en-US', {{maximumFractionDigits: 0}});
  const freqDesc = selected.map((name, i) => name + '(' + tradesPerStrategy[i] + '회)').join(', ');
  document.getElementById('p-ntrades').textContent =
    n + '개 전략, 각자 실제 빈도로 병행: ' + freqDesc;
  const cagrEl = document.getElementById('p-cagr');
  cagrEl.textContent = (cagr * 100).toFixed(1) + '%';
  cagrEl.className = 'pval ' + (cagr >= 0 ? 'pos' : 'neg');
  document.getElementById('p-median').textContent = fmt(median);
  document.getElementById('p-mean').textContent = fmt(mean);
  document.getElementById('p-p5').textContent = fmt(pct(finals, 5));
  document.getElementById('p-p95').textContent = fmt(pct(finals, 95));
  document.getElementById('p-maxdd').textContent = (medMaxDD * 100).toFixed(1) + '%';
  const ruinPct = ruinCount / nSims * 100;
  const ruinEl = document.getElementById('p-ruin');
  ruinEl.textContent = ruinPct.toFixed(1) + '%';
  ruinEl.className = 'pval ' + (ruinPct >= 20 ? 'neg' : (ruinPct >= 5 ? 'warn' : 'pos'));
  out.classList.add('show');
}}
</script>"""

    return f"""<div class="chart wide">
<div class="ctitle">내 투자 방식 예측기 <span class="csub">브라우저에서 직접 계산(서버 없음) · 부트스트랩 리샘플링</span></div>
<div class="predictor-form">
  <label>시작 자본<input type="number" id="p-capital" value="100000000" step="1000000"></label>
  <label>베팅비율 (%)<input type="number" id="p-riskpct" value="5" step="1" min="0.1"></label>
  <label>투자 기간 (개월)<input type="number" id="p-months" value="12" step="1" min="1"></label>
  <button class="predictor-btn" onclick="runPredictor()" type="button">예측 실행</button>
  <div class="predictor-strats">{checkboxes}</div>
</div>
<div class="predictor-out" id="predictor-out">
  <p class="ctake" style="margin-bottom:10px">시뮬레이션 구성: <b id="p-ntrades">-</b></p>
  <div class="pgrid">
    <div class="pstat"><div class="plab">중앙값 CAGR</div><div class="pval" id="p-cagr">-</div></div>
    <div class="pstat"><div class="plab">최종자산 중앙값</div><div class="pval" id="p-median">-</div></div>
    <div class="pstat"><div class="plab">최종자산 평균</div><div class="pval" id="p-mean">-</div></div>
    <div class="pstat"><div class="plab">p5 최종자산</div><div class="pval" id="p-p5">-</div></div>
    <div class="pstat"><div class="plab">p95 최종자산</div><div class="pval" id="p-p95">-</div></div>
    <div class="pstat"><div class="plab">MaxDD 중앙값</div><div class="pval" id="p-maxdd">-</div></div>
    <div class="pstat"><div class="plab">실질적 파산확률(DD&gt;90%)</div><div class="pval" id="p-ruin">-</div></div>
  </div>
  <p class="ctake">이것은 확정 예측이 아니라 선택한 전략의 실제 walk-forward 생존 R-multiple 분포를
  리샘플링한 확률분포다 — 미래 수익을 보장하지 않는다. 여러 전략을 동시에 고르면 자본을 균등분할해
  각자 실제 트레이드 빈도로 병행 운용한 것으로 근사한다(전략별 R-multiple을 그냥 하나로 풀링하면
  빈도가 전략 수만큼 부풀려져 비현실적으로 폭발함 — ALPHA_LOG.md §3-13). <b>매수마다 실제
  포지션 가치(주수×가격)를 계산해서 그 전략 몫 가용현금 안에서만 진입 가능하도록 자금제약을
  강제한다</b> — 처음엔 이것도 없어서(그냥 리스크금액만 계산하고 실제 매수금액이 자본을
  넘을 수 있다는 걸 놓침) 특히 스탑이 타이트한 트레이드에서 수익률이 크게 과장됐었다
  (ALPHA_LOG.md §3-17). <b>전략 간 상관관계는 반영되지 않는다</b>(실제로는 여러 전략이 같은
  날 같은 방향으로 손실을 낼 수 있어 이 추정보다 실제 파산확률이 더 높을 수 있음). 또한 매매
  수수료·슬리피지는 반영 안 하며, 계좌가 아주 커졌을 때의 시장충격(market impact)도 고려하지
  않는다(장기·고베팅비율일수록 여전히 낙관적일 수 있음, QUESTIONS.md §15-b).</p>
</div>
{js}
</div>"""


# --------------------------------------------------------------------------- #
# Assemble
# --------------------------------------------------------------------------- #

CSS = """
:root{
  --bg:#0E1116; --panel:#161B22; --panel2:#1C232D; --border:#2A323D;
  --text:#E6EDF3; --muted:#8B98A9; --pos:#2EA043; --neg:#DA3633;
  --warn:#D29922; --accent:#4FD1C5;
  --mono:ui-monospace,SFMono-Regular,"JetBrains Mono",Menlo,Consolas,monospace;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:var(--sans);
  line-height:1.5;-webkit-font-smoothing:antialiased}
.wrap{max-width:1100px;margin:0 auto;padding:40px 24px 80px}
.eyebrow{font-family:var(--mono);font-size:11px;letter-spacing:.22em;
  text-transform:uppercase;color:var(--accent);margin:0 0 8px}
h1{font-size:30px;font-weight:750;letter-spacing:-.02em;margin:0 0 6px}
.sub{color:var(--muted);font-size:14px;margin:0 0 4px}
.rerun{font-family:var(--mono);font-size:11px;color:var(--muted)}
.caveat{margin:22px 0 34px;padding:14px 16px;border-left:3px solid var(--warn);
  background:rgba(210,153,34,.08);border-radius:0 8px 8px 0;font-size:13px;color:#E8D9B0}
section{margin:38px 0}
.snum{font-family:var(--mono);color:var(--accent);font-size:12px;margin-right:8px}
h2{font-size:18px;font-weight:650;margin:0 0 4px;letter-spacing:-.01em}
.shint{color:var(--muted);font-size:12.5px;margin:0 0 16px}
/* heatmap */
.heat{border-collapse:separate;border-spacing:3px;width:100%;font-family:var(--mono)}
.heat th{font-weight:500}
.corner{text-align:left;color:var(--muted);font-size:11px;padding:4px 8px;font-family:var(--sans)}
.col{padding:4px 2px;font-size:11px;line-height:1.3}
.col .mkt{display:block;font-weight:700}.col .rgm{display:block;color:var(--muted);font-size:10px}
.mkt.us{color:#7EE0D6}.mkt.kr{color:#F0B37E}
.rowlab{text-align:right;color:var(--text);font-size:12px;padding-right:10px;
  white-space:nowrap;font-family:var(--sans)}
.cell{width:88px;height:46px;text-align:center;border-radius:5px;color:#fff;
  vertical-align:middle;transition:transform .08s}
.cell:hover{transform:scale(1.06);outline:1px solid rgba(255,255,255,.35)}
.cell b{display:block;font-size:15px;line-height:1}.cell small{font-size:9.5px;opacity:.7}
.cell.muted{background:var(--panel2);color:#4A5563}
.legend{display:flex;align-items:center;gap:8px;margin-top:12px;font-size:11px;
  color:var(--muted);font-family:var(--mono)}
.grad{height:9px;width:170px;border-radius:5px;
  background:linear-gradient(90deg,#DA3633,#2A323D,#2EA043)}
/* cross-sectional */
.cross{display:flex;flex-direction:column;gap:6px}
.crow{display:flex;align-items:center;gap:10px;background:var(--panel);
  border:1px solid var(--border);border-radius:7px;padding:8px 12px;font-size:12.5px}
.cname{font-weight:600;min-width:130px}.cmkt{font-family:var(--mono);font-size:11px}
.cmkt.us{color:#7EE0D6}.cmkt.kr{color:#F0B37E}
.crgm{color:var(--muted);font-family:var(--mono);font-size:11px;min-width:100px}
.cwr{margin-left:auto;font-family:var(--mono)}.ccagr{font-family:var(--mono);color:var(--pos);min-width:150px;text-align:right}
.flag{color:var(--warn);font-size:10px}
/* oos */
.oos{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.ooscol h4{margin:0 0 10px;font-size:13px}
.badge{display:flex;justify-content:space-between;align-items:center;
  padding:8px 12px;border-radius:7px;margin-bottom:6px;font-size:12.5px;
  background:var(--panel);border:1px solid var(--border)}
.badge em{font-style:normal;font-family:var(--mono);font-size:11px}
.badge.ok{border-left:3px solid var(--pos)}.badge.ok em{color:var(--pos)}
.badge.bad{border-left:3px solid var(--neg)}.badge.bad em{color:var(--neg)}
.badge.warn{border-left:3px solid var(--muted);opacity:.75}.badge.warn em{color:var(--muted)}
.badge.insuff{border-left:3px solid var(--warn)}.badge.insuff em{color:var(--warn)}
/* sizing charts */
.sizing{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.chart{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px 18px}
.chart.wide{grid-column:1/-1}
.ctitle{font-size:13.5px;font-weight:650;margin-bottom:14px}
.csub{color:var(--muted);font-weight:400;font-size:11px;font-family:var(--mono)}
.barrow{display:flex;align-items:center;gap:10px;margin:7px 0;font-family:var(--mono);font-size:11.5px}
.blab{min-width:34px;color:var(--muted);text-align:right}
.btrack{flex:1;background:var(--panel2);border-radius:4px;height:16px;overflow:hidden}
.bfill{display:block;height:100%;border-radius:4px}
.note{min-width:150px;color:var(--muted);font-size:11px}
.ctake{font-size:12px;color:#C3CDD9;margin:14px 0 0;line-height:1.55}
.ctake b{color:var(--text)}
.svg{width:100%;height:auto;background:var(--panel2);border-radius:8px}
.svg .ax{fill:var(--muted);font-size:10px;font-family:var(--mono)}
.svg .pt{fill:#8FE0A0;font-size:10px;font-family:var(--mono)}
.svg .ptr{fill:#F3A19E;font-size:10px;font-family:var(--mono)}
.eqlegend{display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:14px;font-size:11px;
  color:var(--muted);font-family:var(--mono)}
.eqlegend-item{display:inline-flex;align-items:center;gap:5px}
.eqlegend-item b{color:var(--text);font-weight:600}
.eqdot{width:8px;height:8px;border-radius:50%;display:inline-block}
footer{margin-top:50px;color:var(--muted);font-size:11px;font-family:var(--mono);
  border-top:1px solid var(--border);padding-top:16px}
/* predictor panel */
.predictor-form{display:flex;flex-wrap:wrap;align-items:flex-end;gap:14px 22px;margin-bottom:8px}
.predictor-form label{font-size:11.5px;color:var(--muted);display:flex;flex-direction:column;gap:4px}
.predictor-form input[type=number]{background:var(--panel2);border:1px solid var(--border);color:var(--text);
  border-radius:6px;padding:7px 9px;font-family:var(--mono);font-size:13px;width:150px}
.predictor-strats{display:flex;flex-wrap:wrap;gap:6px 16px;width:100%;margin-top:6px}
.predictor-strats label{flex-direction:row;align-items:center;gap:6px;font-size:11.5px;
  color:var(--text);white-space:nowrap}
.predictor-btn{background:var(--accent);color:#0E1116;border:none;border-radius:6px;padding:9px 18px;
  font-weight:700;font-size:13px;cursor:pointer}
.predictor-btn:hover{opacity:.88}
.predictor-out{margin-top:16px;display:none}
.predictor-out.show{display:block}
.pgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:12px}
.pstat{background:var(--panel2);border-radius:8px;padding:10px 12px}
.pstat .plab{font-size:10.5px;color:var(--muted);margin-bottom:4px}
.pstat .pval{font-family:var(--mono);font-size:17px;font-weight:700}
.pstat .pval.pos{color:var(--pos)}.pstat .pval.neg{color:var(--neg)}.pstat .pval.warn{color:var(--warn)}
@media(max-width:720px){.oos,.sizing{grid-template-columns:1fr}.cell{width:auto}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
"""

def build(data: dict) -> str:
    m = data["matrix"]
    using_rolling = data.get("using_rolling_oos", False)
    oos_hint = (
        "다중폴드 롤링 walk-forward(US 2010~2024/30폴드, KR 2018~2024/14폴드 — 시장별 데이터"
        "범위 확장, QUESTIONS.md §13). 생존 = IS 통과 폴드 중 70% 이상에서 OOS E[R]&gt;0 &amp; "
        "OOS 표본이 최소표본 방어선(n≥30) 이상 — 승률-vs-p*/이항검정은 참고용 진단 필드로만 report."
        if using_rolling else
        "IS=2022–2023 → OOS=2024(단일 폴드 — 다중폴드 재검증 전 1차 필터). 생존 = OOS에서도 E[R]&gt;0."
    )
    caveat = (
        "아래 결과는 2026-07-20 방향전환(승률→기대수익률 E[R] 기준, 고정 스탑/RR/사이징→실험 "
        "변수, 레버리지·Kelly 폐기)을 반영한 재실행 기준이다. 그래도 남는 한계(후보풀 생존편향 등)는 "
        "QUESTIONS.md 참고 — 실자본 투입 전 반드시 재확인할 것. 수치는 과거 백테스트이며 미래 수익 보장이 아니다."
        if using_rolling else
        "아래 \"생존\"은 단일 IS/OOS 폴드 + 생존편향이 남은 후보풀 위의 1차 필터다. 실자본 투입 전 "
        "다중폴드 walk-forward로 반드시 재검증할 것. 수치는 과거 백테스트이며 미래 수익 보장이 아니다."
    )
    sizing_label = f"최고 엣지 {esc(data['best_edge'])}" if data.get("best_edge") else "사이징 스윕"
    body = f"""
    <div class="wrap">
      <p class="eyebrow">Backtest Tournament · US + KR</p>
      <h1>전략 기대수익률(E[R]) & 사이징 리포트</h1>
      <p class="sub">완전비용(수수료+KR 매도세+동적 슬리피지) 반영 · 스탑폭/RR/베팅비율은 실험 변수(고정값 아님)</p>
      <p class="rerun">tournament.py / walkforward.py 최신 실행 결과 (CSV 자동연결)</p>

      <div class="caveat"><b>읽기 전 경고:</b> {caveat}</div>

      <section>
        <h2><span class="snum">01</span>엣지 매트릭스 <span class="csub" style="font-size:11px">(원금 대비 %, 트레이드당 · 2026-07-21부터 주지표)</span></h2>
        <p class="shint">셀 = 트레이드 1회당 기대수익률을 원금 대비 %로 환산(베팅비율 1% 기준) — 색상은
        R-multiple 스케일로 계산하되 표시 숫자만 %로 바꿈. 초록=엣지 있음, 빨강=엣지 소멸. 마우스오버로
        R-multiple·승률·CAGR·표본수·판정(생존/참고용(표본부족)/실패) 상세. 판정 기준은 승률-vs-p*가 아니라
        E[R]&gt;0 + 최소표본(ALPHA_LOG.md §1)임에 유의 — 승률 자체는 이제 참고 지표.</p>
        {render_heatmap(m)}
        <div class="legend"><span>엣지 소멸</span><span class="grad"></span><span>엣지 강함</span>
        <span style="margin-left:16px">· = 표본 작음/약함</span></div>
      </section>

      <section>
        <h2><span class="snum">02</span>횡단면 전략 <span class="csub" style="font-size:11px">(단위 다름 · 직접비교 주의)</span></h2>
        <p class="shint">종목별 실체결 기반 완전 라운드트립 트레이드의 실제 승률/r_like(변동성정규화
        손익) — 명시적 스탑이 없어 단일종목 R과 완전히 같은 척도는 아니다. walk-forward 수치를 1차 신뢰 지표로.</p>
        {render_cross(data["cross"])}
      </section>

      <section>
        <h2><span class="snum">03</span>Walk-forward OOS 생존</h2>
        <p class="shint">{oos_hint}</p>
        {render_oos(data["oos"], data.get("oos_detail", {}))}
      </section>

      <section>
        <h2><span class="snum">04</span>사이징 랩 <span class="csub" style="font-size:11px">({sizing_label})</span></h2>
        <p class="shint">레버리지 sweep과 Kelly 강제 사이징은 폐기됐다 — 남은 실험 축은 베팅비율(risk_pct,
        계좌 대비 트레이드당 %)과 진입방식(올인 vs 분할진입)뿐이다. 모든 결과는 원금(초기자본) 기준으로
        환산해 표시(고정 규칙 §3-7). 파산확률은 형식적(equity≤0)이 아니라 실질적(MaxDD&gt;90%) 기준.</p>
        {render_sizing_grid(data["sizing_grid"])}
      </section>

      <section>
        <h2><span class="snum">05</span>몬테카를로 확률분포</h2>
        <p class="shint">사이징 랩에서 파산확률 20% 이하인 셀 중 원금 대비 중앙값 수익률이 가장 높은 조합을
        골라, 그 조합의 R분포를 리샘플링해 "얼마나 벌거나 잃을 확률이 몇 %인지"를 분포로 보여준다 —
        단일 확정 수치가 아니다(CLAUDE.md §10).</p>
        {render_montecarlo(data["montecarlo"])}
      </section>

      <section>
        <h2><span class="snum">06</span>내 투자 방식 예측기</h2>
        <p class="shint">시작 자본·베팅비율·투자 기간·전략(복수 선택 가능)을 넣으면 그 전략(들)의
        실제 walk-forward 생존 R-multiple 이력을 브라우저에서 직접 리샘플링해 예상 CAGR·N개월 후
        자산분포(p5~p95)·MaxDD·실질적 파산확률을 계산한다 — 서버 호출 없이 전부 클라이언트에서 실행.</p>
        {render_predictor(data["predictor_data"])}
      </section>

      <section>
        <h2><span class="snum">07</span>실 수익곡선</h2>
        <p class="shint">TASKS.md P4-3 — 요약 지표만 있던 걸 실제 지수화 자산곡선으로 보완했다.
        부트스트랩·합성이 아니라 walk-forward가 실제로 산출한 폴드별 OOS 수익률을 시간순으로
        그대로 이어붙인 곡선(§3-12 방법론) — risk_pct 1% 기본값 기준.</p>
        {render_equity_curves(data["equity_curves"])}
      </section>

      <footer>생성: dashboard.py · 데이터: tournament_group_a/b.csv, montecarlo_distribution.csv,
      walkforward_rolling_summary.csv (없으면 walkforward_oos.csv), predictor_data.json,
      equity_curves.csv</footer>
    </div>
    """
    return f"<!doctype html><html lang='ko'><head><meta charset='utf-8'>" \
           f"<meta name='viewport' content='width=device-width,initial-scale=1'>" \
           f"<title>전략 기대수익률(E[R]) & 사이징 리포트</title><style>{CSS}</style></head>" \
           f"<body>{body}</body></html>"


if __name__ == "__main__":
    out = build(load_data())
    with open("dashboard.html", "w", encoding="utf-8") as f:
        f.write(out)
    print(f"dashboard.html written ({len(out):,} bytes)")
