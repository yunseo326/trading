"""
dca_ninesig_dashboard.py — CLAUDE.md §10 필수 산출물(HTML 대시보드: 전략별 기대수익률
비교 + 원금 대비 확률분포 몬테카를로 시뮬레이션)을 이 배치(적립식 TQQQ/QLD/QQQ vs
9Sig-영구적립) 전용으로 생성. letf_dashboard.py와 같은 원칙(외부 CDN 0, 자립형 단일
HTML) — 이 배치는 스키마가 아예 달라(자금가중 XIRR/MOIC, cagr 없음) 별도 파일로 분리.

실행 순서: dca_ninesig_run.py -> dca_monte_carlo.py -> 이 스크립트.
출력: dca_ninesig_dashboard.html
"""

from __future__ import annotations

import json

import pandas as pd

# 팔레트: dataviz 스킬 references/palette.md 카테고리컬 순서 그대로(고정 순서 준수)
SERIES = {
    "DCA_TQQQ": dict(label="TQQQ 적립식", light="#2a78d6", dark="#3987e5"),
    "DCA_QLD": dict(label="QLD 적립식", light="#eb6834", dark="#d95926"),
    "DCA_QQQ": dict(label="QQQ 적립식", light="#1baf7a", dark="#199e70"),
    "9Sig_TQQQ60_AGG40_bookliteral": dict(label="9Sig (책 원문, 결함 있음)", light="#eda100", dark="#c98500"),
    "9Sig_TQQQ60_AGG40_scaled": dict(label="9Sig (적립금 반영 보정판)", light="#e87ba4", dark="#d55181"),
}
MC_KEY_MAP = {
    "DCA_TQQQ": "DCA_TQQQ", "DCA_QLD": "DCA_QLD", "DCA_QQQ": "DCA_QQQ",
    "9Sig_TQQQ60_AGG40_bookliteral": "9Sig_TQQQ_bookliteral",
    "9Sig_TQQQ60_AGG40_scaled": "9Sig_TQQQ_scaled",
}
ROLL_KEY_MAP = {
    "DCA_TQQQ": "DCA_TQQQ", "DCA_QLD": "DCA_QLD", "DCA_QQQ": "DCA_QQQ",
    "9Sig_TQQQ60_AGG40_bookliteral": "9Sig_TQQQ60_AGG40_bookliteral",
    "9Sig_TQQQ60_AGG40_scaled": "9Sig_TQQQ60_AGG40_scaled",
}
FULL_KEY_MAP = {
    "DCA_TQQQ": "DCA_TQQQ_since_inception", "DCA_QLD": "DCA_QLD_since_inception",
    "DCA_QQQ": "DCA_QQQ_since_inception",
    "9Sig_TQQQ60_AGG40_bookliteral": "9Sig_TQQQ60_AGG40_bookliteral",
    "9Sig_TQQQ60_AGG40_scaled": "9Sig_TQQQ60_AGG40_scaled",
}

TOP15_LABELS = {
    "NVDA": "Nvidia", "AAPL": "Apple", "GOOGL": "Alphabet", "MSFT": "Microsoft",
    "AMZN": "Amazon", "TSM": "TSMC", "AVGO": "Broadcom", "005930": "삼성전자",
    "TSLA": "Tesla", "META": "Meta", "000660": "SK하이닉스", "MU": "Micron",
    "BRK-B": "Berkshire Hathaway", "LLY": "Eli Lilly", "WMT": "Walmart",
}

W, H_LINE, H_RANGE = 820, 380, 260
PAD_L, PAD_R, PAD_T, PAD_B = 56, 20, 20, 36


def pct(x: float) -> str:
    return f"{x * 100:.1f}%" if pd.notna(x) else "n/a"


def moic_fmt(x: float) -> str:
    return f"{x:.1f}배" if pd.notna(x) else "n/a"


def build_summary_table(full_df: pd.DataFrame) -> str:
    rows = []
    for key, meta in SERIES.items():
        r = full_df[full_df["strategy"] == FULL_KEY_MAP[key]].iloc[0]
        rows.append(f"""
        <tr>
          <td><span class="swatch" style="--c: var(--{key})"></span>{meta['label']}</td>
          <td>{pd.Timestamp(r['start']).date()}</td>
          <td class="num">{pct(r['xirr'])}</td>
          <td class="num">{moic_fmt(r['moic'])}</td>
          <td class="num">{pct(r['mdd_pct'])}</td>
        </tr>""")
    return "".join(rows)


def scale_x(v, vmin, vmax, w0, w1):
    if vmax == vmin:
        return (w0 + w1) / 2
    return w0 + (v - vmin) / (vmax - vmin) * (w1 - w0)


def build_line_chart(roll_df: pd.DataFrame) -> str:
    roll_df = roll_df.copy()
    roll_df["start"] = pd.to_datetime(roll_df["start"])
    all_starts = sorted(roll_df["start"].unique())
    x0, x1 = PAD_L, W - PAD_R
    y0, y1 = PAD_T, H_LINE - PAD_B
    t0, t1 = all_starts[0].value, all_starts[-1].value

    xirr_min = min(0.0, roll_df["xirr"].min())
    xirr_max = roll_df["xirr"].max()
    pad = (xirr_max - xirr_min) * 0.08

    def xf(ts):
        return scale_x(ts.value, t0, t1, x0, x1)

    def yf(v):
        return scale_x(v, xirr_min - pad, xirr_max + pad, y1, y0)

    svg = [f'<svg viewBox="0 0 {W} {H_LINE}" class="chart" role="img" '
           f'aria-label="10년 롤링 윈도우 자금가중수익률(XIRR)">']

    # gridlines (0%, 10%, 20%, 30%, 40%)
    for gv in [0.0, 0.1, 0.2, 0.3, 0.4]:
        if gv < xirr_min - pad or gv > xirr_max + pad:
            continue
        gy = yf(gv)
        svg.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" class="grid"/>')
        svg.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" class="axis-label" text-anchor="end">{gv*100:.0f}%</text>')

    # x-axis year ticks
    years = sorted(set(d.year for d in all_starts))
    for yr in years:
        if yr % 2 != 0:
            continue
        ts = pd.Timestamp(f"{yr}-01-01")
        if ts.value < t0 or ts.value > t1:
            continue
        gx = xf(ts)
        svg.append(f'<text x="{gx:.1f}" y="{y1 + 20}" class="axis-label" text-anchor="middle">{yr}</text>')

    for key, meta in SERIES.items():
        sub = roll_df[roll_df["strategy"] == ROLL_KEY_MAP[key]].sort_values("start")
        if sub.empty:
            continue
        pts = " ".join(f"{xf(row.start):.1f},{yf(row.xirr):.1f}" for row in sub.itertuples())
        svg.append(f'<polyline points="{pts}" fill="none" stroke="var(--{key})" stroke-width="2" '
                    f'stroke-linejoin="round" stroke-linecap="round" data-series="{key}"/>')
        last = sub.iloc[-1]
        lx, ly = xf(last["start"]), yf(last["xirr"])
        svg.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="4.5" fill="var(--{key})" '
                    f'stroke="var(--surface-2)" stroke-width="2"/>')
        # per-point invisible hit targets for tooltip
        for row in sub.itertuples():
            px, py = xf(row.start), yf(row.xirr)
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="transparent" class="hit" '
                        f'data-label="{meta["label"]}" data-date="{row.start.date()}" '
                        f'data-xirr="{pct(row.xirr)}"/>')

    svg.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="axis-line"/>')
    svg.append("</svg>")
    return "".join(svg)


RANGE_ROW_LABELS = {
    "DCA_TQQQ": "TQQQ", "DCA_QLD": "QLD", "DCA_QQQ": "QQQ",
    "9Sig_TQQQ60_AGG40_bookliteral": "9Sig-원문",
    "9Sig_TQQQ60_AGG40_scaled": "9Sig-보정",
}


def build_range_plot(mc_summary: pd.DataFrame) -> str:
    import math
    range_pad_l = 84
    x0, x1 = range_pad_l, W - PAD_R - 10
    row_h = (H_RANGE - PAD_T - PAD_B) / len(SERIES)

    all_vals = []
    for key in SERIES:
        r = mc_summary[mc_summary["strategy"] == MC_KEY_MAP[key]].iloc[0]
        all_vals += [max(r["p5"], 0.05), r["p95"]]
    vmin, vmax = min(all_vals), max(all_vals)
    log_min, log_max = math.log10(vmin), math.log10(vmax)

    def xf(v):
        v = max(v, vmin)
        return scale_x(math.log10(v), log_min, log_max, x0, x1)

    svg = [f'<svg viewBox="0 0 {W} {H_RANGE}" class="chart" role="img" '
           f'aria-label="15년 몬테카를로 시뮬레이션 원금 대비 배수 분포(P5-P95)">']

    for gv in [1, 2, 5, 10, 25, 50, 100, 250]:
        if gv < vmin or gv > vmax:
            continue
        gx = xf(gv)
        svg.append(f'<line x1="{gx:.1f}" y1="{PAD_T - 4}" x2="{gx:.1f}" y2="{H_RANGE - PAD_B}" class="grid"/>')
        svg.append(f'<text x="{gx:.1f}" y="{H_RANGE - PAD_B + 18}" class="axis-label" '
                    f'text-anchor="middle">{gv}배</text>')
    svg.append(f'<line x1="{xf(1):.1f}" y1="{PAD_T - 4}" x2="{xf(1):.1f}" y2="{H_RANGE - PAD_B}" '
               f'class="baseline"/>')

    for i, (key, meta) in enumerate(SERIES.items()):
        r = mc_summary[mc_summary["strategy"] == MC_KEY_MAP[key]].iloc[0]
        cy = PAD_T + row_h * i + row_h / 2
        p5x, p95x = xf(r["p5"]), xf(r["p95"])
        p25x, p75x = xf(r["p25"]), xf(r["p75"])
        p50x = xf(r["p50"])
        svg.append(f'<line x1="{p5x:.1f}" y1="{cy:.1f}" x2="{p95x:.1f}" y2="{cy:.1f}" '
                    f'stroke="var(--{key})" stroke-width="2" opacity="0.5"/>')
        svg.append(f'<rect x="{min(p25x,p75x):.1f}" y="{cy-9:.1f}" width="{abs(p75x-p25x):.1f}" height="18" '
                    f'fill="var(--{key})" opacity="0.28" rx="3"/>')
        svg.append(f'<circle cx="{p50x:.1f}" cy="{cy:.1f}" r="6" fill="var(--{key})" '
                    f'stroke="var(--surface-2)" stroke-width="2" class="hit" '
                    f'data-label="{meta["label"]}" '
                    f'data-date="중앙값 {r["p50"]:.1f}배 (P5 {r["p5"]:.1f} ~ P95 {r["p95"]:.1f})" '
                    f'data-xirr="손실확률 {r["prob_loss"]*100:.1f}%"/>')
        svg.append(f'<text x="{range_pad_l - 12}" y="{cy+4:.1f}" class="axis-label" '
                    f'text-anchor="end">{RANGE_ROW_LABELS[key]}</text>')

    svg.append("</svg>")
    return "".join(svg)


def build_legend() -> str:
    items = "".join(
        f'<span class="legend-item"><span class="swatch" style="--c: var(--{k})"></span>{m["label"]}</span>'
        for k, m in SERIES.items()
    )
    return f'<div class="legend">{items}</div>'


def build_kpi_header(full_df: pd.DataFrame, winrate_df: pd.DataFrame) -> str:
    tqqq = full_df[full_df["strategy"] == "DCA_TQQQ_since_inception"].iloc[0]
    scaled = full_df[full_df["strategy"] == "9Sig_TQQQ60_AGG40_scaled"].iloc[0]
    book = full_df[full_df["strategy"] == "9Sig_TQQQ60_AGG40_bookliteral"].iloc[0]

    vs_tqqq = winrate_df[(winrate_df["dca"] == "DCA_TQQQ") &
                          (winrate_df["ninesig"] == "9Sig_TQQQ60_AGG40_bookliteral")]
    total_windows = int(vs_tqqq["n_windows"].sum())
    scaled_10y = winrate_df[(winrate_df["dca"] == "DCA_TQQQ") & (winrate_df["horizon"] == "10y") &
                             (winrate_df["ninesig"] == "9Sig_TQQQ60_AGG40_scaled")].iloc[0]

    kpis = f"""
    <div class="kpi-row">
      <div class="kpi"><div class="label">TQQQ 적립식 · 전체기간 MOIC</div>
        <div class="value accent">{tqqq['moic']:.1f}배</div></div>
      <div class="kpi"><div class="label">9Sig 보정판 · 전체기간 MOIC</div>
        <div class="value good">{scaled['moic']:.1f}배</div></div>
      <div class="kpi"><div class="label">9Sig 원문 · 전체기간 MOIC</div>
        <div class="value critical">{book['moic']:.1f}배</div></div>
    </div>
    <div class="chip-row">
      <span class="chip critical"><span class="dot"></span>9Sig 원문 방식: 롤링 윈도우 {total_windows}개 전부에서 순수 적립식보다 열세</span>
      <span class="chip good"><span class="dot"></span>보정판(적립금 반영)은 10년 기준 승률 {scaled_10y['ninesig_win_rate']*100:.0f}% — 순수 적립식과 동률권, MDD는 더 낮음</span>
    </div>"""
    return kpis


LUMPSUM_PAIRS = [
    ("Lumpsum_TQQQ", "DCA_TQQQ_since_inception", "TQQQ"),
    ("Lumpsum_QLD", "DCA_QLD_since_inception", "QLD"),
    ("Lumpsum_QQQ", "DCA_QQQ_since_inception", "QQQ"),
    ("Lumpsum_9Sig_TQQQ60_AGG40", "9Sig_TQQQ60_AGG40_scaled", "9Sig (보정판)"),
]


def build_lumpsum_table(lump_df: pd.DataFrame, recur_df: pd.DataFrame, winrate_df: pd.DataFrame) -> str:
    rows = []
    for lump_key, recur_key, label in LUMPSUM_PAIRS:
        l = lump_df[lump_df["strategy"] == lump_key].iloc[0]
        r = recur_df[recur_df["strategy"] == recur_key].iloc[0]
        w = winrate_df[(winrate_df["horizon"] == "10y") & (winrate_df["strategy"] == recur_key)]
        win_pct = f"{w.iloc[0]['lumpsum_win_rate']*100:.0f}%" if len(w) else "n/a"
        rows.append(f"""
        <tr>
          <td>{label}</td>
          <td class="num">{pct(r['xirr'])}</td>
          <td class="num">{pct(l['xirr'])}</td>
          <td class="num">{moic_fmt(r['moic'])}</td>
          <td class="num">{moic_fmt(l['moic'])}</td>
          <td class="num">{win_pct}</td>
        </tr>""")
    return "".join(rows)


def build_lumpsum_bar_chart(lump_df: pd.DataFrame, recur_df: pd.DataFrame) -> str:
    import math
    w, h = 820, 210
    pad_l, pad_r, pad_t, pad_b = 100, 60, 12, 30
    x0, x1 = pad_l, w - pad_r
    n = len(LUMPSUM_PAIRS)
    group_h = (h - pad_t - pad_b) / n
    bar_h = 16

    moics = []
    for lump_key, recur_key, _ in LUMPSUM_PAIRS:
        moics.append(lump_df[lump_df["strategy"] == lump_key].iloc[0]["moic"])
        moics.append(recur_df[recur_df["strategy"] == recur_key].iloc[0]["moic"])
    vmin, vmax = 1.0, max(moics)
    log_min, log_max = math.log10(vmin), math.log10(vmax)

    def xf(v):
        return scale_x(math.log10(max(v, vmin)), log_min, log_max, x0, x1)

    svg = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" '
           f'aria-label="적립식 대비 일시불 투자의 원금 대비 배수(MOIC) 비교, 로그축">']
    for gv in [1, 5, 25, 100, 300]:
        if gv > vmax * 1.05:
            continue
        gx = xf(gv)
        svg.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{h - pad_b}" class="grid"/>')
        svg.append(f'<text x="{gx:.1f}" y="{h - pad_b + 18}" class="axis-label" '
                    f'text-anchor="middle">{gv}배</text>')

    for i, (lump_key, recur_key, label) in enumerate(LUMPSUM_PAIRS):
        lump_v = lump_df[lump_df["strategy"] == lump_key].iloc[0]["moic"]
        recur_v = recur_df[recur_df["strategy"] == recur_key].iloc[0]["moic"]
        gy0 = pad_t + group_h * i
        y_recur = gy0 + group_h * 0.28
        y_lump = gy0 + group_h * 0.64
        svg.append(f'<text x="{pad_l - 12}" y="{gy0 + group_h/2 + 4:.1f}" class="axis-label" '
                    f'text-anchor="end" font-size="12">{label}</text>')
        for y, v, css_class, tag in [(y_recur, recur_v, "bar-neutral", "적립식(연속유입)"),
                                       (y_lump, lump_v, "bar-accent", "일시불(동일 총액, 첫날 매수)")]:
            bx = xf(v)
            svg.append(f'<rect x="{x0}" y="{y - bar_h/2:.1f}" width="{bx - x0:.1f}" height="{bar_h}" '
                        f'rx="3" class="{css_class} hit" data-label="{label} · {tag}" '
                        f'data-date="MOIC {v:.1f}배" data-xirr=""/>')
            svg.append(f'<text x="{bx + 6:.1f}" y="{y + 4:.1f}" class="axis-label" '
                        f'font-family="var(--font-mono)">{v:.1f}배</text>')

    svg.append(f'<line x1="{x0}" y1="{pad_t}" x2="{x0}" y2="{h - pad_b}" class="axis-line"/>')
    svg.append("</svg>")
    return "".join(svg)


def build_top15_dumbbell(top15_df: pd.DataFrame) -> str:
    dca = top15_df[top15_df["mode"] == "DCA"].set_index("ticker")
    sig = top15_df[top15_df["mode"] == "9Sig_scaled"].set_index("ticker")
    order = dca.sort_values("xirr", ascending=False).index.tolist()

    w = 820
    pad_l, pad_r, pad_t, pad_b = 92, 20, 12, 32
    row_h = 27
    h = pad_t + pad_b + row_h * len(order)
    x0, x1 = pad_l, w - pad_r

    all_xirr = list(dca["xirr"]) + list(sig["xirr"])
    vmin, vmax = min(0.0, min(all_xirr)), max(all_xirr)
    pad = (vmax - vmin) * 0.1

    def xf(v):
        return scale_x(v, vmin - pad, vmax + pad, x0, x1)

    svg = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" '
           f'aria-label="시가총액 상위 15개 종목의 적립식 대비 9Sig 자금가중수익률 비교">']
    for gv in [0.0, 0.2, 0.4, 0.6]:
        if gv < vmin - pad or gv > vmax + pad:
            continue
        gx = xf(gv)
        svg.append(f'<line x1="{gx:.1f}" y1="{pad_t - 4}" x2="{gx:.1f}" y2="{h - pad_b + 4}" class="grid"/>')
        svg.append(f'<text x="{gx:.1f}" y="{pad_t - 8}" class="axis-label" text-anchor="middle">'
                    f'{gv*100:.0f}%</text>')
    svg.append(f'<line x1="{xf(0):.1f}" y1="{pad_t - 4}" x2="{xf(0):.1f}" y2="{h - pad_b + 4}" '
               f'class="baseline"/>')

    for i, ticker in enumerate(order):
        cy = pad_t + row_h * i + row_h / 2
        dv, sv = dca.loc[ticker, "xirr"], sig.loc[ticker, "xirr"]
        name = TOP15_LABELS.get(ticker, ticker)
        dx, sx = xf(dv), xf(sv)
        svg.append(f'<text x="{pad_l - 10}" y="{cy+4:.1f}" class="axis-label" text-anchor="end" '
                    f'font-size="11.5">{ticker}</text>')
        svg.append(f'<line x1="{dx:.1f}" y1="{cy:.1f}" x2="{sx:.1f}" y2="{cy:.1f}" class="dumbbell-line"/>')
        svg.append(f'<circle cx="{dx:.1f}" cy="{cy:.1f}" r="5" class="dot-dca hit" '
                    f'data-label="{name} · 적립식" data-date="XIRR {pct(dv)}" data-xirr=""/>')
        svg.append(f'<circle cx="{sx:.1f}" cy="{cy:.1f}" r="5" class="dot-9sig hit" '
                    f'data-label="{name} · 9Sig(보정판)" data-date="XIRR {pct(sv)}" data-xirr=""/>')

    svg.append(f'<line x1="{x0}" y1="{h-pad_b}" x2="{x1}" y2="{h-pad_b}" class="axis-line"/>')
    svg.append("</svg>")
    return "".join(svg)


def build_top15_table(top15_df: pd.DataFrame) -> str:
    dca = top15_df[top15_df["mode"] == "DCA"].set_index("ticker")
    sig = top15_df[top15_df["mode"] == "9Sig_scaled"].set_index("ticker")
    order = dca.sort_values("xirr", ascending=False).index.tolist()
    rows = []
    for ticker in order:
        d, s = dca.loc[ticker], sig.loc[ticker]
        name = TOP15_LABELS.get(ticker, ticker)
        rows.append(f"""
        <tr>
          <td>{ticker}<span style="color:var(--ink-500)"> · {name}</span></td>
          <td>{pd.Timestamp(d['start']).date()}</td>
          <td class="num">{pct(d['xirr'])}</td>
          <td class="num">{moic_fmt(d['moic'])}</td>
          <td class="num">{pct(d['mdd_pct'])}</td>
          <td class="num">{pct(s['xirr'])}</td>
          <td class="num">{moic_fmt(s['moic'])}</td>
        </tr>""")
    return "".join(rows)


REGIME_LABELS = {
    "ma200": "200일선 필터(+4.5%/-3% 버퍼)", "disparity": "이격도 밴드매수(60일, 92~105%)",
    "ichimoku": "일목균형표", "dual_momentum": "듀얼 모멘텀(GEM)",
    "infinite_buying": "무한매수법(라오어)", "plain_dca_baseline": "순수 적립식(비교 기준선)",
}
REGIME_ORDER = ["plain_dca_baseline", "ma200", "dual_momentum", "ichimoku",
                "infinite_buying", "disparity"]


def build_regime_bar_chart(regime_df: pd.DataFrame) -> str:
    import math
    w, h = 820, 220
    pad_l, pad_r, pad_t, pad_b = 210, 60, 12, 30
    x0, x1 = pad_l, w - pad_r
    n = len(REGIME_ORDER)
    row_h = (h - pad_t - pad_b) / n
    bar_h = 16

    moics = [regime_df[regime_df["strategy"] == s].iloc[0]["moic"] for s in REGIME_ORDER]
    vmin, vmax = 1.0, max(moics)
    log_min, log_max = math.log10(vmin), math.log10(vmax)

    def xf(v):
        return scale_x(math.log10(max(v, vmin)), log_min, log_max, x0, x1)

    svg = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" '
           f'aria-label="규칙기반 온오프 전략별 원금 대비 배수(MOIC) 비교, 로그축">']
    for gv in [1, 3, 10, 30]:
        if gv > vmax * 1.05:
            continue
        gx = xf(gv)
        svg.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{h - pad_b}" class="grid"/>')
        svg.append(f'<text x="{gx:.1f}" y="{h - pad_b + 18}" class="axis-label" '
                    f'text-anchor="middle">{gv}배</text>')

    for i, key in enumerate(REGIME_ORDER):
        r = regime_df[regime_df["strategy"] == key].iloc[0]
        cy = pad_t + row_h * i + row_h / 2
        css_class = "bar-accent" if key == "plain_dca_baseline" else "bar-neutral"
        bx = xf(r["moic"])
        svg.append(f'<text x="{pad_l - 12}" y="{cy+4:.1f}" class="axis-label" '
                    f'text-anchor="end" font-size="11.5">{REGIME_LABELS[key]}</text>')
        svg.append(f'<rect x="{x0}" y="{cy - bar_h/2:.1f}" width="{bx - x0:.1f}" height="{bar_h}" '
                    f'rx="3" class="{css_class} hit" data-label="{REGIME_LABELS[key]}" '
                    f'data-date="MOIC {r["moic"]:.2f}배 · XIRR {pct(r["xirr"])}" data-xirr=""/>')
        svg.append(f'<text x="{bx + 6:.1f}" y="{cy + 4:.1f}" class="axis-label" '
                    f'font-family="var(--font-mono)">{r["moic"]:.1f}배</text>')

    svg.append(f'<line x1="{x0}" y1="{pad_t}" x2="{x0}" y2="{h - pad_b}" class="axis-line"/>')
    svg.append("</svg>")
    return "".join(svg)


def build_regime_table(regime_df: pd.DataFrame, winrate_df: pd.DataFrame) -> str:
    rows = []
    for key in REGIME_ORDER:
        r = regime_df[regime_df["strategy"] == key].iloc[0]
        invested_pct = r["final_stock_value"] / r["final_value"] if r["final_value"] else float("nan")
        w = winrate_df[winrate_df["strategy"] == key]
        win_txt = f"{w.iloc[0]['win_rate_vs_dca']*100:.0f}%" if len(w) else "—(기준선)"
        rows.append(f"""
        <tr>
          <td>{REGIME_LABELS[key]}</td>
          <td class="num">{pct(r['xirr'])}</td>
          <td class="num">{moic_fmt(r['moic'])}</td>
          <td class="num">{pct(r['mdd_pct'])}</td>
          <td class="num">{invested_pct*100:.0f}%</td>
          <td class="num">{int(r['n_buys'])}</td>
          <td class="num">{int(r['n_sells'])}</td>
          <td class="num">{win_txt}</td>
        </tr>""")
    return "".join(rows)


def build_winrate_table(winrate_df: pd.DataFrame) -> str:
    rows = []
    for _, r in winrate_df.iterrows():
        rows.append(f"""
        <tr>
          <td>{r['horizon']}</td>
          <td>{SERIES.get(r['ninesig'], {}).get('label', r['ninesig'])}</td>
          <td>{SERIES.get(r['dca'], {}).get('label', r['dca'])}</td>
          <td class="num">{r['n_windows']}</td>
          <td class="num">{r['ninesig_win_rate']*100:.0f}%</td>
          <td class="num">{r['mean_xirr_diff']*100:+.1f}%p</td>
        </tr>""")
    return "".join(rows)


BUYONLY_LABELS = {
    "ma200_norm": "200일선(위에서 매수)", "ma200_inv": "200일선(아래서 매수, 반대)",
    "disparity_norm": "이격도(과매도서 매수, 원래방향)", "disparity_inv": "이격도(과매수/정상서 매수, 반대)",
    "ichimoku_norm": "일목균형표(구름위서 매수)", "ichimoku_inv": "일목균형표(구름아래서 매수, 반대)",
    "dual_momentum_norm": "듀얼모멘텀(QQQ선택시 매수)", "dual_momentum_inv": "듀얼모멘텀(QQQ비선택시 매수, 반대)",
}
BUYONLY_ORDER = list(BUYONLY_LABELS.keys())


def build_buyonly_dot_chart(buyonly_df: pd.DataFrame, dca_xirr: float) -> str:
    w = 820
    pad_l, pad_r, pad_t, pad_b = 230, 20, 12, 30
    row_h = 26
    h = pad_t + pad_b + row_h * len(BUYONLY_ORDER)
    x0, x1 = pad_l, w - pad_r

    vals = [buyonly_df[buyonly_df["strategy"] == k].iloc[0]["xirr"] for k in BUYONLY_ORDER] + [dca_xirr]
    vmin, vmax = min(vals), max(vals)
    pad = (vmax - vmin) * 0.25 or 0.02

    def xf(v):
        return scale_x(v, vmin - pad, vmax + pad, x0, x1)

    svg = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" '
           f'aria-label="매수전용(never-sell) 진입타이밍 8종의 XIRR, 순수 적립식 기준선과 비교">']
    for gv in [0.36, 0.38, 0.40, 0.42]:
        if gv < vmin - pad or gv > vmax + pad:
            continue
        gx = xf(gv)
        svg.append(f'<line x1="{gx:.1f}" y1="{pad_t-4}" x2="{gx:.1f}" y2="{h-pad_b+4}" class="grid"/>')
        svg.append(f'<text x="{gx:.1f}" y="{pad_t-8}" class="axis-label" text-anchor="middle">{gv*100:.0f}%</text>')

    dca_x = xf(dca_xirr)
    svg.append(f'<line x1="{dca_x:.1f}" y1="{pad_t-4}" x2="{dca_x:.1f}" y2="{h-pad_b+4}" class="baseline"/>')

    for i, key in enumerate(BUYONLY_ORDER):
        r = buyonly_df[buyonly_df["strategy"] == key].iloc[0]
        cy = pad_t + row_h * i + row_h / 2
        dx = xf(r["xirr"])
        css = "dot-9sig" if r["xirr"] < dca_xirr else "dot-dca"
        svg.append(f'<text x="{pad_l - 12}" y="{cy+4:.1f}" class="axis-label" text-anchor="end" '
                    f'font-size="11.5">{BUYONLY_LABELS[key]}</text>')
        svg.append(f'<circle cx="{dx:.1f}" cy="{cy:.1f}" r="5.5" class="{css} hit" '
                    f'data-label="{BUYONLY_LABELS[key]}" data-date="XIRR {pct(r["xirr"])}" '
                    f'data-xirr="MOIC {r["moic"]:.1f}배 · 매수 {int(r["n_buys"])}회"/>')

    svg.append(f'<line x1="{x0}" y1="{h-pad_b}" x2="{x1}" y2="{h-pad_b}" class="axis-line"/>')
    svg.append("</svg>")
    return "".join(svg)


def build_buyonly_table(buyonly_df: pd.DataFrame, winrate_df: pd.DataFrame) -> str:
    rows = []
    for key in BUYONLY_ORDER:
        r = buyonly_df[buyonly_df["strategy"] == key].iloc[0]
        invested_pct = r["final_stock_value"] / r["final_value"] if r["final_value"] else float("nan")
        w = winrate_df[winrate_df["strategy"] == key]
        win_txt = f"{w.iloc[0]['win_rate_vs_dca']*100:.0f}%" if len(w) else "n/a"
        rows.append(f"""
        <tr>
          <td>{BUYONLY_LABELS[key]}</td>
          <td class="num">{pct(r['xirr'])}</td>
          <td class="num">{moic_fmt(r['moic'])}</td>
          <td class="num">{pct(r['mdd_pct'])}</td>
          <td class="num">{invested_pct*100:.0f}%</td>
          <td class="num">{int(r['n_buys'])}</td>
          <td class="num">{win_txt}</td>
        </tr>""")
    return "".join(rows)


CSS = """
:root {
  color-scheme: light;
  --surface-0: #eef0f4; --surface-1: #f6f7f9; --surface-2: #ffffff; --surface-3: #e7e9ee;
  --ink-900: #10141f; --ink-700: #3d4457; --ink-500: #6b7386; --border: #d7dae2;
  --accent: #a2650f; --accent-soft: #f2e4cd;
  --good: #1c7a52; --good-soft: #d9efe3;
  --critical: #b23a22; --critical-soft: #fbe1da;
  --font-body: Pretendard, "Apple SD Gothic Neo", "Malgun Gothic", -apple-system, "Segoe UI", sans-serif;
  --font-mono: ui-monospace, "SF Mono", "Cascadia Mono", "D2Coding", Consolas, monospace;
  --DCA_TQQQ: #2a78d6; --DCA_QLD: #eb6834; --DCA_QQQ: #1baf7a;
  --9Sig_TQQQ60_AGG40_bookliteral: #eda100; --9Sig_TQQQ60_AGG40_scaled: #e87ba4;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface-0: #0a0c10; --surface-1: #12151c; --surface-2: #181c25; --surface-3: #20242f;
    --ink-900: #f2f3f6; --ink-700: #c3c8d4; --ink-500: #838ba0; --border: #2a2f3c;
    --accent: #e3a53e; --accent-soft: #3a2f18;
    --good: #4bc490; --good-soft: #163227;
    --critical: #e0654a; --critical-soft: #3a1f1a;
    --DCA_TQQQ: #3987e5; --DCA_QLD: #d95926; --DCA_QQQ: #199e70;
    --9Sig_TQQQ60_AGG40_bookliteral: #c98500; --9Sig_TQQQ60_AGG40_scaled: #d55181;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface-0: #0a0c10; --surface-1: #12151c; --surface-2: #181c25; --surface-3: #20242f;
  --ink-900: #f2f3f6; --ink-700: #c3c8d4; --ink-500: #838ba0; --border: #2a2f3c;
  --accent: #e3a53e; --accent-soft: #3a2f18;
  --good: #4bc490; --good-soft: #163227;
  --critical: #e0654a; --critical-soft: #3a1f1a;
  --DCA_TQQQ: #3987e5; --DCA_QLD: #d95926; --DCA_QQQ: #199e70;
  --9Sig_TQQQ60_AGG40_bookliteral: #c98500; --9Sig_TQQQ60_AGG40_scaled: #d55181;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 40px 28px 72px; font-family: var(--font-body);
  background: var(--surface-0); color: var(--ink-900); line-height: 1.5;
}
.wrap { max-width: 920px; margin: 0 auto; }
.eyebrow { font-size: 11.5px; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--accent); margin: 0 0 10px; }
h1 { font-size: 25px; font-weight: 700; margin: 0 0 6px; letter-spacing: -0.01em; text-wrap: balance; }
h2 { font-size: 16px; font-weight: 700; margin: 44px 0 4px; color: var(--ink-900); }
.subtitle { color: var(--ink-700); font-size: 14.5px; margin: 0 0 22px; max-width: 640px; }
.note { color: var(--ink-500); font-size: 12.5px; max-width: 860px; line-height: 1.65; }
.card { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 22px 26px; margin-top: 12px; }

/* KPI / status strip */
.kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 4px; }
.kpi { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px 18px; }
.kpi .label { font-size: 12px; color: var(--ink-500); margin-bottom: 8px; }
.kpi .value { font-family: var(--font-mono); font-size: 26px; font-weight: 600;
  font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
.kpi .value.accent { color: var(--DCA_TQQQ); }
.kpi .value.good { color: var(--good); }
.kpi .value.critical { color: var(--critical); }
.chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 28px; }
.chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; font-weight: 600;
  padding: 6px 12px; border-radius: 999px; }
.chip.critical { background: var(--critical-soft); color: var(--critical); }
.chip.good { background: var(--good-soft); color: var(--good); }
.chip .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }

table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }
th { color: var(--ink-500); font-weight: 600; font-size: 11.5px; text-transform: uppercase;
  letter-spacing: 0.04em; }
td.num, th.num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.table-scroll { overflow-x: auto; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  background: var(--c); margin-right: 7px; vertical-align: middle; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin: 2px 0 4px; font-size: 12.5px;
  color: var(--ink-700); }
.legend-item { display: inline-flex; align-items: center; }
.chart { width: 100%; height: auto; display: block; margin-top: 8px; }
.grid { stroke: var(--border); stroke-width: 1; }
.axis-line { stroke: var(--ink-500); stroke-width: 1; }
.baseline { stroke: var(--ink-500); stroke-width: 1; stroke-dasharray: 3 3; }
.axis-label { fill: var(--ink-500); font-size: 10.5px; font-family: var(--font-mono); }
.hit { cursor: pointer; }
.bar-neutral { fill: var(--ink-500); opacity: 0.55; }
.bar-accent { fill: var(--accent); }
.dot-dca { fill: var(--DCA_TQQQ); }
.dot-9sig { fill: var(--9Sig_TQQQ60_AGG40_scaled); }
.dumbbell-line { stroke: var(--border); stroke-width: 2; }
.hit:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
footer.note { margin-top: 36px; padding-top: 16px; border-top: 1px solid var(--border); }
#tooltip { position: fixed; pointer-events: none; background: var(--surface-2);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px; font-size: 12.5px;
  color: var(--ink-900); box-shadow: 0 8px 24px rgba(0,0,0,0.18); display: none; z-index: 10;
  max-width: 240px; font-size: 12.5px; }
#tooltip .tt-label { font-weight: 600; margin-bottom: 3px; }
#tooltip .tt-sub { color: var(--ink-700); font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
"""

JS = """
const tt = document.getElementById('tooltip');
document.querySelectorAll('.hit').forEach(el => {
  el.addEventListener('mousemove', (e) => {
    tt.style.display = 'block';
    tt.style.left = (e.clientX + 14) + 'px';
    tt.style.top = (e.clientY + 14) + 'px';
    const xirrLine = el.dataset.xirr ? `<div class="tt-sub">${el.dataset.xirr}</div>` : '';
    tt.innerHTML = `<div class="tt-label">${el.dataset.label}</div>
      <div class="tt-sub">${el.dataset.date}</div>${xirrLine}`;
  });
  el.addEventListener('mouseleave', () => { tt.style.display = 'none'; });
});
"""


def main():
    full_df = pd.read_csv("dca_ninesig_full_history_summary.csv")
    roll10_df = pd.read_csv("dca_ninesig_rolling_10y.csv")
    winrate_df = pd.read_csv("dca_ninesig_paired_winrate.csv")
    mc_df = pd.read_csv("dca_monte_carlo_summary.csv")
    lump_full_df = pd.read_csv("lumpsum_vs_recurring_full_history.csv")
    lump_winrate_df = pd.read_csv("lumpsum_vs_recurring_winrate.csv")
    top15_df = pd.read_csv("top15_full_history.csv")
    regime_df = pd.read_csv("regime_full_history.csv")
    regime_winrate_df = pd.read_csv("regime_paired_winrate.csv")
    buyonly_df = pd.read_csv("buyonly_full_history.csv")
    buyonly_winrate_df = pd.read_csv("buyonly_paired_winrate.csv")
    dca_baseline_xirr = regime_df[regime_df["strategy"] == "plain_dca_baseline"].iloc[0]["xirr"]

    html = f"""<title>적립식 TQQQ/QLD/QQQ vs 9Sig — 다중검증 결과</title>
<style>{CSS}</style>
<div class="wrap">
<p class="eyebrow">개인 퀀트 리서치 · 다중검증</p>
<h1>매달 적립 투자: TQQQ/QLD/QQQ 적립식 vs 9Sig</h1>
<p class="subtitle">월 적립금 1단위 기준 · 왕복거래비용 0.05% 반영 · 자금가중수익률(XIRR)과
원금 대비 배수(MOIC)로 비교합니다 — 매달 새 현금흐름이 있어 CAGR은 쓰지 않았습니다.</p>

{build_kpi_header(full_df, winrate_df)}

<h2>1. 전체기간 실적 (각 종목 상장일부터 2026-07-24까지)</h2>
<div class="card">
<div class="table-scroll">
<table>
<thead><tr><th>전략</th><th>시작일</th><th class="num">XIRR(자금가중, 연율)</th>
<th class="num">MOIC(원금 대비 배수)</th><th class="num">MDD</th></tr></thead>
<tbody>{build_summary_table(full_df)}</tbody>
</table>
</div>
</div>

<h2>2. 롤링 10년 다중검증 — "언제 시작했어도" 견고했는가</h2>
<p class="note">TQQQ 상장일(2010-02-11)부터 지금까지, 6개월 간격으로 시작일을 바꿔가며 매번
"그 날부터 신규로 10년간 적립했다면"을 처음부터 다시 시뮬레이션(13개 윈도우). 9Sig 두 버전은
같은 자산(TQQQ/AGG)·같은 시작일 집합이라 직접 비교 가능합니다. 선 위에 마우스를 올리면
윈도우별 수치가 나옵니다.</p>
<div class="card">
{build_legend()}
{build_line_chart(roll10_df)}
</div>
<p class="note"><b>핵심 발견</b>: "책 원문 그대로"의 9Sig(신규 적립금을 전액 채권에 대기시켰다가
분기마다 시그널로만 재배치)는 13개 윈도우 전부에서 순수 적립식보다 크게 열세입니다 — 시그널
목표선이 최초 유입액 기준으로만 9%/분기 복리 성장하고 이후 커지는 적립금 규모를 반영하지
않아, 세월이 갈수록 신규 자금이 채권에 영구히 쌓이기만 하는 구조적 함정이 있기 때문입니다
(레버리지 자산이 분기 9%(연 ~41%) 목표를 대체로 앞질러 "매수" 신호가 드물게만 뜸). 매달 신규
적립금의 "목표 주식 몫"만큼 시그널 라인도 같이 키워주는 보정판(scaled)을 적용하면 순수 TQQQ
적립식과 거의 대등한 수익률을 내면서(10년 윈도우 중앙값: 보정판 39.2% vs TQQQ적립식 35.7%)
전체기간 MDD는 더 낮습니다(-63.5% vs -81.6%, 아래 표 참고) — 다만 어느 쪽이 이기는지는
윈도우마다 갈립니다(10년 기준 9Sig 보정판 승률 62%, 5년 기준 41%, 통계적으로는 사실상
동률권 — 아래 승률 표 참고).</p>

<h2>3. 15년 몬테카를로 시뮬레이션 (블록 부트스트랩 3,000회)</h2>
<p class="note">실제 월별 수익률 이력에서 12개월 블록을 복원추출로 이어붙여 만든 가상 15년
경로 3,000개의 "원금 대비 최종 배수(MOIC)" 분포 — 점은 중앙값, 굵은 막대는 25~75백분위,
가는 선은 5~95백분위(로그축). TQQQ·AGG는 같은 블록 시점을 공유해 두 자산의 상관관계(2022년
동반 하락 등)를 그대로 보존했습니다. 점 위에 마우스를 올리면 손실확률이 나옵니다.</p>
<div class="card">
{build_legend()}
{build_range_plot(mc_df)}
</div>

<h2>4. 페어링 승률 (같은 시작일끼리 비교)</h2>
<div class="card">
<div class="table-scroll">
<table>
<thead><tr><th>호라이즌</th><th>9Sig 버전</th><th>비교대상</th><th class="num">윈도우 수</th>
<th class="num">9Sig 승률</th><th class="num">평균 XIRR차</th></tr></thead>
<tbody>{build_winrate_table(winrate_df)}</tbody>
</table>
</div>
</div>

<h2>5. 동일 금액을 초기에 일시불로 매수했다면?</h2>
<p class="note">지금까지는 "매달 나눠서 계속 넣는" 적립식이었습니다. 대신 그 기간 총
적립액을 <b>첫날 한 번에</b> 넣고 그대로 뒀다면 어땠을지 비교합니다(TQQQ/QLD/QQQ는
전략1 매수보유, 9Sig는 전략5 일시불 버전 — 이미 §7에 있던 함수를 그대로 재사용).
막대는 원금 대비 배수(MOIC, 로그축) — 진한 색이 일시불, 옅은 색이 적립식입니다.</p>
<div class="card">
{build_lumpsum_bar_chart(lump_full_df, full_df)}
</div>
<p class="note"><b>겉보기 역설처럼 보이지만 둘 다 맞는 결과입니다</b>: 연율화 수익률
(XIRR) 기준으로는 일시불과 적립식이 거의 동률(아래 표, 10년 롤링 승률 46~62%로
사실상 반반)인데, 최종 배수(MOIC)는 일시불이 압도적으로 큽니다(TQQQ 기준 311배 vs
46배, 약 6.7배 차이). 모순이 아니라 <b>IRR과 MOIC가 서로 다른 걸 잰다</b>는
뜻입니다 — XIRR은 "넣은 시점부터 그 돈이 번 연 환산 속도"라 각 적립분이 자기 몫의
속도만 인정받지만, MOIC는 "총 원금이 최종적으로 몇 배가 됐는가"라 <b>일시불은
처음부터 전액이 16년 내내 복리로 굴러간 반면 적립식은 그 돈의 상당 부분이 훨씬
나중에야 투입돼 복리를 누릴 시간이 짧았던 몫이 섞여 있는 차이</b>가 그대로
드러납니다. 낙폭(MDD)은 둘이 거의 같습니다(TQQQ -81.7% vs -81.6%) — 적립이 끝난
뒤에 온 폭락은 어느 쪽도 못 피합니다.</p>
<div class="card">
<div class="table-scroll">
<table>
<thead><tr><th>전략</th><th class="num">적립식 XIRR</th><th class="num">일시불 XIRR</th>
<th class="num">적립식 MOIC</th><th class="num">일시불 MOIC</th>
<th class="num">일시불 승률(10년 롤링)</th></tr></thead>
<tbody>{build_lumpsum_table(lump_full_df, full_df, lump_winrate_df)}</tbody>
</table>
</div>
</div>

<h2>6. 시가총액 상위 15개 종목 — 적립식 vs 9Sig</h2>
<p class="note">2026-07-27 기준 시가총액 상위권 15개 종목(3개 소스로 교차확인 —
비상장인 SpaceX와 사우디 거래소 상장인 Saudi Aramco는 FDR로 시세를 조달할 수 없어
제외하고 다음 순위인 Walmart로 대체, 삼성전자·SK하이닉스는 유동성이 낮은 미국 OTC
예탁증서 대신 원 상장 거래소(KRX) 티커를 사용 — QUESTIONS.md §25 기록)에 같은 월
적립식과 9Sig(보정판, TQQQ가 아닌 각 종목 자체를 60%, AGG를 40%로 사용)를 적용했습니다.
점을 이으면 종목별로 두 방식이 얼마나 갈리는지 보입니다(적립식 XIRR 높은 순 정렬).</p>
<div class="chip-row">
  <span class="chip critical"><span class="dot"></span>5년 롤링 다중검증(근사 페어링, 897개 윈도우): 9Sig가 적립식을 이긴 종목은 15개 중 1개뿐</span>
</div>
<div class="card">
<div class="legend">
  <span class="legend-item"><span class="swatch" style="--c: var(--DCA_TQQQ)"></span>적립식</span>
  <span class="legend-item"><span class="swatch" style="--c: var(--9Sig_TQQQ60_AGG40_scaled)"></span>9Sig(보정판)</span>
</div>
{build_top15_dumbbell(top15_df)}
</div>
<p class="note"><b>핵심 발견 — "보정판" 9Sig는 TQQQ 전용 처방이지 만능이 아닙니다.</b>
§2에서 9Sig-보정판이 TQQQ 적립식과 동률권이었던 건, 분기 9%(연 ~41%) 목표가 마침 TQQQ의
실제 장기 성장률과 비슷한 수준이었기 때문입니다. 일반 대형주는 대부분 연 10~25%대로
자라 이 목표보다 훨씬 느리므로, 목표선이 실제 주가를 계속 앞질러 "채권으로 매도" 신호가
과도하게 자주 뜨고 그만큼 복리를 깎아먹습니다 — 5년 롤링 다중검증(적립식·9Sig 시작일을
±60일 이내로 근사 페어링, 15종목 합산 897개 윈도우)에서 <b>9Sig가 적립식을 이긴 비율은
27.5%뿐이고, 종목별로 봐도 15개 중 14개에서 9Sig 승률이 50% 미만</b>(유일한 예외는
SK하이닉스 58.6%). <b>즉 "9Sig 보정판이 적립식과 대등하다"는 §2의 결론은 TQQQ(3배
레버리지, 극단적 변동성)에 한정된 결과이지, 아무 종목에나 적용해도 되는 일반 규칙이
아닙니다.</b>
</p>
<p class="note"><b>추가 참고</b>: 9Sig는 채권 슬리브로 AGG(2003-09-29 상장)를 쓰므로, 그보다
먼저 상장된 종목(NVDA/AAPL/MSFT/AMZN/TSM/MU/BRK-B/LLY/WMT)은 적립식 열은 자기 상장일
부터, 9Sig 열은 2003-09-29부터로 <b>전체기간 표의 시작일 자체가 다릅니다</b>(위 다중검증
승률은 이 문제를 피하려 실제로 겹치는 기간의 롤링 윈도우만 근사 페어링한 것이고, 아래
"전체기간" 표는 그렇지 않으므로 TSM처럼 9Sig가 전체기간 기준 오히려 높게 나오는 종목은
9Sig의 장점이 아니라 DCA가 겪은 2000년대 초 닷컴버블 붕괴 구간을 9Sig가 2003년 이후만
보느라 건너뛴 영향일 수 있습니다). 삼성전자·SK하이닉스(KRW 표시가)를 AGG(USD 표시)와
같은 9Sig 슬리브에서 리밸런싱하는 것은 비율 지표(XIRR/MOIC)만 보므로 계산상 문제는
없지만, 실제로는 환전이 필요한 다국통화 포트폴리오라는 점은 반영하지 않았습니다.</p>
<div class="card">
<div class="table-scroll">
<table>
<thead><tr><th>종목</th><th>시작일</th><th class="num">적립식 XIRR</th>
<th class="num">적립식 MOIC</th><th class="num">적립식 MDD</th>
<th class="num">9Sig XIRR</th><th class="num">9Sig MOIC</th></tr></thead>
<tbody>{build_top15_table(top15_df)}</tbody>
</table>
</div>
</div>

<h2>7. 규칙기반 온오프 전략 5종 — 신호 있을 때만 매수, 없으면 대기현금</h2>
<p class="note">지금까지의 적립식/9Sig는 매달 들어온 돈을 늘 TQQQ에 바로 투입했습니다.
이번엔 신호에 따라 <b>"이번 달엔 사지 않고 현금으로 대기"</b>하는 경우가 실제로 생기는
5개 규칙을 적용했습니다 — 200일선 필터(QQQ 기준, +4.5%/-3% 버퍼), 듀얼 모멘텀(GEM,
QQQ/VEU/AGG/BIL), 이격도 밴드매수(QQQ 60일 이격도 92~105%, 신규 구현), 일목균형표
(QQQ 구름+전환선), 무한매수법(라오어, TQQQ 자체 물타기 규칙). 신호가 꺼져 있는 달의
적립금은 대기현금(SHY 등가, 무이자 아님)으로 쌓이다가 신호가 켜지면 그동안 쌓인
현금을 한번에 투입합니다 — 그래서 수익률을 "주식 평가금액 + 대기현금(둘 다 nav에
이미 포함) / 총 적립액"(MOIC)으로 봅니다. 무한매수법만 예외로 신호 없이 TQQQ 자체
가격 규칙만으로 매수/매도합니다.</p>
<div class="chip-row">
  <span class="chip critical"><span class="dot"></span>5개 규칙 전부 순수 적립식(XIRR 40.2%)보다 낮은 수익률 — 최고는 듀얼모멘텀 30.1%</span>
</div>
<div class="card">
{build_regime_bar_chart(regime_df)}
</div>
<div class="card">
<div class="table-scroll">
<table>
<thead><tr><th>전략</th><th class="num">XIRR</th><th class="num">MOIC</th>
<th class="num">MDD</th><th class="num">현재 투자비중</th>
<th class="num">매수 횟수</th><th class="num">매도 횟수</th>
<th class="num">5년 롤링 승률(vs 적립식)</th></tr></thead>
<tbody>{build_regime_table(regime_df, regime_winrate_df)}</tbody>
</table>
</div>
</div>
<p class="note"><b>관찰</b>: "언제 살지 고르는" 모든 규칙이 그냥 매달 사는 것보다
못했습니다 — TQQQ처럼 장기 우상향이 강한 레버리지 자산은 며칠이라도 밖에 나가 있는
비용(그 사이 급등을 놓침)이 타이밍으로 얻는 이득보다 크다는, §7에서 반복 확인된
패턴이 적립식 버전에서도 그대로 재현됩니다. <b>이격도 밴드매수(신규 구현)와
무한매수법은 5년 롤링 46개 윈도우 중 단 한 번도 적립식을 이기지 못했습니다</b> —
이격도 밴드매수는 "이미 하락 중일 때 사는" 역추세 방식이라 하락이 계속되는 구간에서
계속 물리고(투자 비중 18.8%로 가장 낮은데도 MDD는 -65.2%로 오히려 큼), 무한매수법은
일별로 물타기를 반복하다 보니(전체 배치 중 매수 1,719회로 압도적으로 잦음) 상승장의
복리를 스스로 깎아먹습니다(§7-1에서 일시불 버전으로도 이미 확인된 것과 같은 결론).
200일선 필터·듀얼모멘텀·일목균형표는 MDD를 -50~-70%대로 낮추는 효과는 있지만(순수
적립식 -81.6%), 그 대가로 XIRR을 3~10%p 정도 희생합니다. <b>현재 투자비중</b> 열은
2026-07-24 하루의 스냅샷일 뿐이라는 점(그날 하필 이격도·일목균형표가 매도 상태였던
것)에 유의해야 합니다 — 시계열 전체의 평균 투자비중이 아닙니다.</p>

<h2>8. 매수전용(never-sell) 진입타이밍 8종 — "팔지는 않고, 언제 살지"만 조절</h2>
<p class="note">§7의 5개 전략은 신호가 꺼지면 <b>매도</b>까지 하는 로테이션이었습니다.
이번엔 사용자 요청대로 <b>한번 산 물량은 절대 팔지 않는</b> 변형입니다 — 신호가
"사라"고 할 때만 그동안 쌓인 대기현금(이번 달 몫 + 못 샀던 예전 몫 전부)을 한번에
매수하고, "사지마라"면 그냥 계속 현금을 쌓아 둡니다. 4개 신호(200일선/이격도/
일목균형표/듀얼모멘텀) 각각 <b>정방향</b>(신호 원래 정의 그대로 — 예: 200일선 위에서
매수)과 <b>역방향</b>(반대 — 200일선 아래서 매수)을 모두 테스트해 8개 변형입니다.
무한매수법은 그 자체가 이미 매수/매도 사이클 구조라 "청산 없음" 프레임에 맞지 않아
제외했습니다(QUESTIONS.md §27 기록).</p>
<div class="chip-row">
  <span class="chip good"><span class="dot"></span>8개 변형 모두 순수 적립식(40.2%)과 XIRR 차이가 ±1~2%p 이내로 수렴 — §7 로테이션 전략(최대 -39%p차)과 대조적으로 매도가 없으니 손해도 작음</span>
</div>
<div class="card">
{build_buyonly_dot_chart(buyonly_df, dca_baseline_xirr)}
</div>
<div class="card">
<div class="table-scroll">
<table>
<thead><tr><th>전략</th><th class="num">XIRR</th><th class="num">MOIC</th>
<th class="num">MDD</th><th class="num">현재 투자비중</th>
<th class="num">매수 횟수</th><th class="num">5년 롤링 승률(vs 적립식)</th></tr></thead>
<tbody>{build_buyonly_table(buyonly_df, buyonly_winrate_df)}</tbody>
</table>
</div>
</div>
<p class="note"><b>관찰 — "팔지 않는" 것만으로 §7 로테이션의 손해 대부분이 사라집니다.</b>
전체기간 XIRR은 8개 변형 전부 38.1~40.6% 사이(순수 적립식 40.2%)로 사실상 한 덩어리이고,
심지어 <b>200일선(아래서 매수) 변형은 전체기간 기준 40.6%로 순수 적립식을 근소하게
앞섭니다</b> — 다만 5년 롤링 다중검증 승률은 15.2%로 낮아(대부분의 개별 구간에서는
뒤처지지만 몇몇 구간에서 크게 이겨 전체 경로 평균을 끌어올린 것), "이 한 경로에서
운 좋게 앞섰다"와 "대체로 우위"는 다른 이야기라는 이 프로젝트의 반복되는 다중검증
교훈이 여기서도 적용됩니다. MDD도 8개 전부 -81%대로 순수 적립식(-81.6%)과 거의
차이가 없는데, 당연한 결과입니다 — 결국 한번 산 물량은 절대 안 팔기 때문에 큰
폭락이 오면(2022년 등) 이미 보유 중인 물량은 §7의 로테이션 전략들과 달리 피할 방법이
없습니다. <b>즉 "진입 타이밍만 고르고 청산은 안 한다"는 접근은 수익률을 거의 훼손하지
않지만 낙폭 방어 효과도 거의 없다</b>는, §7(로테이션형: 수익 희생하고 낙폭 방어)과
정확히 대칭을 이루는 트레이드오프입니다.</p>

<footer class="note">데이터: FDR Adj Close(배당 재투자 반영), 소스코드
<code>dca_ninesig_run.py</code>/<code>dca_monte_carlo.py</code>/<code>dca_lumpsum_compare.py</code>/
<code>dca_top15_stocks.py</code>/<code>dca_regime_strategies_run.py</code>/
<code>dca_buyonly_signal_run.py</code>/
<code>letf_strategies.py</code>(strategy14_recurring_dca, strategy5c_nine_sig_recurring,
strategy_recurring_binary_regime, strategy17_recurring_infinite_buying,
strategy_recurring_buy_on_signal). 전체 방법론·가정은 ALPHA_LOG.md §7-4~§7-7,
QUESTIONS.md 참고. 원화 명목값(예: 매달 10만원)은 위
배수에 실제 월 적립액을 곱해 환산하면 됩니다 — 환율(KRW→USD) 변동은 이 분석 범위
밖입니다.</footer>
</div>

<div id="tooltip"></div>
<script>{JS}</script>
"""

    with open("dca_ninesig_dashboard.html", "w") as f:
        f.write(html)
    print("완료: dca_ninesig_dashboard.html")


if __name__ == "__main__":
    main()
