"""
fundamentals_strategy.py — 2026-08-07. `fundamentals_data.py`의 연간
point-in-time 스냅샷(장부가치/이익/현금흐름 등)을 PBR·Piotroski F스코어
일별 패널로 변환하고, 4개 요청 전략(PBR+F스코어+가치+모멘텀 / 가치+모멘텀 /
PBR+F스코어 / 퀄리티팩터)의 횡단면 선정 함수를 만든다. 실행은 기존
`swing_screens.backtest_periodic_selection`(S23/S24와 동일 프레임 — 리밸런싱
날짜에 선정된 종목을 그 날 시가에 진입, 종목별 stop%/RR)을 그대로 재사용한다.

**F스코어(Piotroski 2000) 9개 이진지표** — 연간 스냅샷 2개(당해/전기)가 있어야
계산 가능(그래서 각 종목의 첫 연간 스냅샷 해에는 F스코어가 없음):
1. ROA>0, 2. CFO>0, 3. ΔROA>0, 4. CFO>순이익(발생액 품질),
5. Δ레버리지<0(부채/자산 감소), 6. Δ유동비율>0, 7. 신주발행 없음(발행주식수 증가X),
8. Δ매출총이익률>0, 9. Δ자산회전율>0. 항목별 데이터 결측 시 그 항목만 보류(0점
처리, 결측 자체로 종목을 통째로 빼지 않음 — Piotroski 원 논문보다 관대한
처리, QUESTIONS.md 기록).

**PBR** = 시가총액/장부가치 = (일별 종가 x 최근 10-K 시점 발행주식수) /
최근 10-K 시점 자기자본. 분자(가격)만 매일 갱신, 분모는 연 1회(최근 10-K)
고정 — Fama-French식 관행과 동일.

**룩어헤드 방지**: 두 패널 다 각 스냅샷의 `filed`일 이후부터만 그 값을 노출
(forward-fill은 filed일부터 시작, 그 이전은 NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import swing_screens as ss


def build_fscore_snapshot(snap: pd.DataFrame) -> pd.DataFrame:
    """한 종목의 연간 스냅샷(fy_end 오름차순)에 F스코어(0~9)와 그 유효개시일
    (해당 연도 10-K의 filed일)을 추가."""
    s = snap.sort_values("fy_end").reset_index(drop=True).copy()
    roa = s["net_income"] / s["assets"]
    leverage = s["liabilities"] / s["assets"]
    current_ratio = s["assets_current"] / s["liabilities_current"]
    gross_margin = s["gross_profit"] / s["revenues"]
    asset_turnover = s["revenues"] / s["assets"]

    def _pos(x):
        return (x > 0).astype(float).where(x.notna())

    def _improve(x):
        d = x.diff()
        return (d > 0).astype(float).where(d.notna())

    def _decline(x):
        d = x.diff()
        return (d < 0).astype(float).where(d.notna())

    f1 = _pos(roa)
    f2 = _pos(s["cfo"])
    f3 = _improve(roa)
    f4 = (s["cfo"] > s["net_income"]).astype(float).where(s["cfo"].notna() & s["net_income"].notna())
    f5 = _decline(leverage)
    f6 = _improve(current_ratio)
    share_growth = s["shares"].pct_change()
    f7 = (share_growth <= 0.005).astype(float).where(share_growth.notna())  # 0.5% 이내는 RSU 등 미세증가 허용
    f8 = _improve(gross_margin)
    f9 = _improve(asset_turnover)

    components = pd.concat([f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)
    s["fscore"] = components.sum(axis=1, min_count=1)
    s["fscore_n_available"] = components.notna().sum(axis=1)
    return s


def build_panels(snapshots: dict[str, pd.DataFrame], price_panel: pd.DataFrame,
                 min_fscore_components: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`snapshots`(종목별 연간 스냅샷) + 일별 종가패널 -> (pbr_panel, fscore_panel),
    둘 다 price_panel과 같은 (날짜 x 종목) 형태. `min_fscore_components`
    미만으로 서브지표가 계산된 연도는 F스코어를 신뢰하지 않고 NaN 처리."""
    idx = price_panel.index
    pbr_cols, fscore_cols = {}, {}
    for sym, snap in snapshots.items():
        if sym not in price_panel.columns:
            continue
        s = build_fscore_snapshot(snap)
        s = s.dropna(subset=["filed"])
        if s.empty:
            continue
        # two different fy_end rows can rarely share the same 'filed' date
        # (e.g. a combined/late filing) -> dedupe on 'filed' (latest fy_end
        # wins, matching "most recently disclosed as of that date") so the
        # per-symbol series has a unique index before reindexing against idx.
        s = s.sort_values(["filed", "fy_end"]).drop_duplicates(subset=["filed"], keep="last")

        book_per_share = s["equity"] / s["shares"]
        bps_series = pd.Series(book_per_share.values, index=s["filed"].values).sort_index()
        bps_daily = bps_series.reindex(idx.union(bps_series.index)).sort_index().ffill().reindex(idx)
        pbr_cols[sym] = price_panel[sym] / bps_daily

        fscore = s["fscore"].where(s["fscore_n_available"] >= min_fscore_components)
        fscore_series = pd.Series(fscore.values, index=s["filed"].values).sort_index()
        fscore_daily = fscore_series.reindex(idx.union(fscore_series.index)).sort_index().ffill().reindex(idx)
        fscore_cols[sym] = fscore_daily

    pbr_panel = pd.DataFrame(pbr_cols, index=idx)
    fscore_panel = pd.DataFrame(fscore_cols, index=idx)
    return pbr_panel, fscore_panel


# --------------------------------------------------------------------------- #
# Cross-sectional selection functions (swing_screens.backtest_periodic_selection input)
# --------------------------------------------------------------------------- #

def pbr_value_selections(pbr_panel: pd.DataFrame, bottom_pct: float = 0.30,
                         freq: str = "M", min_universe: int = 20) -> dict[pd.Timestamp, list[str]]:
    dates = ss.rebalance_dates(pbr_panel.index, freq)
    out = {}
    for d in dates:
        if d not in pbr_panel.index:
            continue
        row = pbr_panel.loc[d].dropna()
        row = row[row > 0]  # 음수/0 장부가치는 PBR 정의 불가 -> 제외
        if len(row) < min_universe:
            continue
        n_pick = max(1, int(np.ceil(len(row) * bottom_pct)))
        out[d] = row.nsmallest(n_pick).index.tolist()
    return out


def fscore_quality_selections(fscore_panel: pd.DataFrame, min_score: float = 7.0,
                              freq: str = "M") -> dict[pd.Timestamp, list[str]]:
    dates = ss.rebalance_dates(fscore_panel.index, freq)
    out = {}
    for d in dates:
        if d not in fscore_panel.index:
            continue
        row = fscore_panel.loc[d].dropna()
        picked = row[row >= min_score].index.tolist()
        if picked:
            out[d] = picked
    return out


def intersect_selections(*selection_dicts: dict[pd.Timestamp, list[str]]) -> dict[pd.Timestamp, list[str]]:
    """공통 리밸런싱일(모든 딕셔너리에 다 존재하는 날짜)에서 종목 교집합만 채택."""
    common_dates = set(selection_dicts[0])
    for sd in selection_dicts[1:]:
        common_dates &= set(sd)
    out = {}
    for d in sorted(common_dates):
        syms = set(selection_dicts[0][d])
        for sd in selection_dicts[1:]:
            syms &= set(sd[d])
        if syms:
            out[d] = sorted(syms)
    return out
