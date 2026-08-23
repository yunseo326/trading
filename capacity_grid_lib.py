"""
capacity_grid_lib.py — 2026-08-09, "전체 전략 확장" Phase C1.

`analyze_capacity_grid.py`(S21-S24 전용, ALPHA_LOG.md §8-4/§8-6)에 하드코딩됐던
동시보유 capacity(5/10/15) x 교체기준(rotation) x 사이징모드(fractional/whole_share)
시뮬레이션 엔진을 **전략명+trades 리스트+market+선택적 시가총액 lookup**을 인자로
받는 재사용 가능한 라이브러리로 추출한다. `analyze_capacity_grid.py`는 그대로 두고
(S21-S24 파이프라인이 이미 이 파일에 의존 — 회귀 위험 방지), 이 라이브러리는 나머지
전략 배치(S1-S20/A-C, S25-S27, INSIDER_CLUSTER, SHORT_SQUEEZE, 급등주모멘텀,
펀더멘털)에서 신규로 재사용한다.

원본 대비 일반화 포인트:
  - `mark_to_market`/`_open_position`은 이제 `costs`(시장별 dt.MARKET_COSTS 항목)와
    `risk_pct`를 인자로 받는다 — US 하드코딩 제거, KR 등 다른 시장도 지원.
  - `build_candidates_generic`은 특정 pkl 스키마 대신 **trades 리스트를 직접** 받고,
    "극단값(extreme)" 점수를 계산하는 `score_fn(trade) -> float`을 전략별로 주입할
    수 있다. `score_fn`을 안 주면 기본값으로 **정규화된 스탑거리의 역수**
    (`stop_dist_pct`가 좁을수록 고득점 — "타이트한 스탑=고확신 셋업"이라는 범용
    근사, 원본의 RSI/ADX/IBS/모멘텀 등 전략별 신호강도 대신 씀)를 쓴다 —
    S21-S24처럼 전략 고유 신호강도가 있으면 그 전략만 `score_fn`을 넘겨 원래
    방식대로 계산해도 된다.
  - `mktcap` 교체기준을 오름차순/내림차순 둘로 분리했다(시가총액 lookup이 없는
    배치는 이 두 기준을 건너뛴다 — `mc_lookup=None`이면 ROTATIONS에서 자동 제외).
  - CROSS_SECTIONAL 전략(A3/C3 등, 개별 종목 stop/RR 없이 리밸런싱 가중치만 있음)은
    이 라이브러리의 대상이 아니다 — capacity/rotation 개념 자체가 "몇 종목을 동시
    보유하나"인데 cross-sectional은 이미 매 리밸런싱마다 고정 비중으로 여러 종목을
    보유하므로 별도 트랙(단순 CAGR/MDD만 계산)으로 처리한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import engine as eng


def mark_to_market(entry_price: float, stop_level: float, exit_close: float,
                   mode: str, costs: dict) -> float:
    exit_fill = exit_close * (1 - costs["slippage"])
    if mode == "return":
        entry_cost = entry_price * (1 + costs["commission"])
        sell_proceeds = exit_fill * (1 - costs["commission"] - costs["sell_tax"])
        return (sell_proceeds - entry_cost) / entry_cost if entry_cost else np.nan
    pnl_per_share = exit_fill * (1 - costs["commission"] - costs["sell_tax"]) \
        - entry_price * (1 + costs["commission"])
    stop_dist = entry_price - stop_level
    return pnl_per_share / stop_dist if stop_dist > 0 else np.nan


def default_extremity_score(trade: eng.Trade) -> float:
    """전략별 신호강도가 없을 때 쓰는 범용 극단값 근사: 스탑거리(%)가 좁을수록
    고득점(1에 근접), 넓을수록 저득점(0에 근접) — `eng.MIN_STOP_DIST_PCT`(2%)~30%
    범위로 클리핑 후 선형 정규화."""
    stop_dist_pct = (trade.entry_price - trade.stop_level) / trade.entry_price
    lo, hi = eng.MIN_STOP_DIST_PCT, 0.30
    clipped = min(max(stop_dist_pct, lo), hi)
    return 1.0 - (clipped - lo) / (hi - lo)


def build_candidates_generic(trades: list[eng.Trade], natural_col: str = "return_pct",
                             score_fn=None) -> dict[pd.Timestamp, list[dict]]:
    """trades(엔진버그 회귀점검을 이미 통과한 리스트 — 호출부 책임)를
    candidates_by_day로 변환. `natural_col`은 'r_multiple'|'return_pct' — 자연청산
    (전략 고유 stop/target 도달)시 실현손익을 어느 필드로 잴지."""
    score_fn = score_fn or default_extremity_score
    candidates_by_day: dict[pd.Timestamp, list[dict]] = {}
    skipped = 0
    for t in trades:
        score = score_fn(t)
        if score is None or (isinstance(score, float) and np.isnan(score)):
            skipped += 1
            continue
        return_pct_natural = t.pnl / (t.shares * t.entry_price) if t.shares else np.nan
        rec = {
            "symbol": t.symbol, "entry_date": pd.Timestamp(t.entry_date), "score": float(score),
            "entry_price": t.entry_price, "stop_level": t.stop_level,
            "exit_date_natural": pd.Timestamp(t.exit_date),
            "r_multiple_natural": t.r_multiple, "return_pct_natural": return_pct_natural,
        }
        candidates_by_day.setdefault(rec["entry_date"], []).append(rec)
    return candidates_by_day


def _open_position(c: dict, cash: float, sizing_mode: str, risk_pct: float) -> dict | None:
    """analyze_capacity_grid.py의 `_open_position`과 동일 로직(risk_dollars=가용현금x
    risk_pct, capital_committed<=cash 강제 — 무담보 레버리지 버그 재발 방지,
    ALPHA_LOG.md §8-6 3번째 자체발견 버그 참고)."""
    stop_dist = c["entry_price"] - c["stop_level"]
    if stop_dist <= 0 or cash <= 0:
        return None
    risk_dollars_target = cash * risk_pct
    shares_by_risk = risk_dollars_target / stop_dist
    if sizing_mode == "fractional":
        capital_committed = min(shares_by_risk * c["entry_price"], cash)
        if capital_committed <= 0:
            return None
        return dict(c, capital_committed=capital_committed)
    shares_by_cash = cash / c["entry_price"]
    shares = int(min(shares_by_risk, shares_by_cash))
    if shares <= 0:
        return None
    return dict(c, capital_committed=shares * c["entry_price"])


ROTATIONS_ALL = [
    ("mktcap_desc", "시가총액(큰 종목 방출)"),
    ("mktcap_asc", "시가총액(작은 종목 방출)"),
    ("pnl", "손익비(최악 R배수 방출)"),
    ("return", "수익률(최악 %수익률 방출)"),
    ("time", "시간(최오래보유 방출)"),
    ("extreme", "변수의 극단값(진입신호 최약 방출)"),
]
SIZING_MODES = [("fractional", "이상적 소수주식(기존)"), ("whole_share", "실제 정수주식(종목가격 반영)")]


def available_rotations(mc_lookup) -> list[tuple[str, str]]:
    """mc_lookup이 없으면(그 배치의 시가총액 패널 미구축) mktcap 기준 2개를 뺀
    4개만 반환 — 나머지 배치가 이 축이 없다고 에러 내지 않고 자동으로 스킵하게."""
    if mc_lookup is None:
        return [r for r in ROTATIONS_ALL if not r[0].startswith("mktcap")]
    return ROTATIONS_ALL


def simulate(strategy: str, candidates_by_day: dict, close_lookup, master_dates: pd.DatetimeIndex,
            max_positions: int, rotation: str, natural_col: str, sizing_mode: str,
            costs: dict, initial_capital: float, risk_pct: float, mc_lookup=None) -> dict | None:
    """analyze_capacity_grid.py의 `simulate`와 동일 구조(가용현금 명시적 추적,
    손익은 항상 return_pct 기반) + mktcap_desc/mktcap_asc 분리, market별 costs/
    initial_capital/risk_pct 파라미터화."""
    cash = initial_capital
    open_positions: dict[str, dict] = {}
    trade_log = []
    equity_events = [(master_dates[0], cash)]
    n_unaffordable = 0

    def _return_frac(pos: dict, is_natural: bool, px: float | None = None) -> float:
        return pos["return_pct_natural"] if is_natural else mark_to_market(
            pos["entry_price"], pos["stop_level"], px, "return", costs)

    def _close(sym: str, pos: dict, date: pd.Timestamp, r: float, reason: str):
        nonlocal cash
        pnl = pos["capital_committed"] * r
        cash += pos["capital_committed"] + pnl
        trade_log.append({"strategy": strategy, "capacity": max_positions, "rotation": rotation,
                          "sizing_mode": sizing_mode, "symbol": sym, "entry_date": pos["entry_date"],
                          "exit_date": date, "pnl": pnl, "pnl_pct": r,
                          "capital_committed": pos["capital_committed"],
                          "exit_reason": reason, "capital_after": cash})
        equity_events.append((date, cash))

    for date in master_dates:
        for sym in list(open_positions):
            pos = open_positions[sym]
            if pos["exit_date_natural"] == date:
                _close(sym, pos, date, _return_frac(pos, True), "natural")
                del open_positions[sym]

        cands = candidates_by_day.get(date)
        if not cands:
            continue
        rotated_today = False
        take = sorted(cands, key=lambda c: -c["score"])
        for c in take:
            if c["symbol"] in open_positions:
                continue
            free = max_positions - len(open_positions)
            if free > 0:
                newpos = _open_position(c, cash, sizing_mode, risk_pct)
                if newpos is None:
                    n_unaffordable += 1
                    continue
                cash -= newpos["capital_committed"]
                open_positions[c["symbol"]] = newpos
                continue
            if rotated_today or not open_positions:
                break
            if rotation == "time":
                evict_sym = min(open_positions, key=lambda s: open_positions[s]["entry_date"])
            elif rotation == "extreme":
                evict_sym = min(open_positions, key=lambda s: open_positions[s]["score"])
            elif rotation == "mktcap_desc":
                evict_sym = max(open_positions, key=lambda s: (mc_lookup(s, date) if mc_lookup and pd.notna(mc_lookup(s, date)) else -np.inf))
            elif rotation == "mktcap_asc":
                evict_sym = min(open_positions, key=lambda s: (mc_lookup(s, date) if mc_lookup and pd.notna(mc_lookup(s, date)) else np.inf))
            elif rotation in ("pnl", "return"):
                mode = "pnl" if rotation == "pnl" else "return"
                def mtm_key(s):
                    pos = open_positions[s]
                    px = close_lookup(s, date)
                    if px is None or pd.isna(px):
                        return np.inf
                    return mark_to_market(pos["entry_price"], pos["stop_level"], px, mode, costs)
                evict_sym = min(open_positions, key=mtm_key)
            else:
                raise ValueError(rotation)

            epos = open_positions[evict_sym]
            px = close_lookup(evict_sym, date)
            if px is None or pd.isna(px):
                break
            _close(evict_sym, epos, date, _return_frac(epos, False, px), f"rotated_out({rotation})")
            del open_positions[evict_sym]
            newpos = _open_position(c, cash, sizing_mode, risk_pct)
            if newpos is None:
                n_unaffordable += 1
                rotated_today = True
                continue
            cash -= newpos["capital_committed"]
            open_positions[c["symbol"]] = newpos
            rotated_today = True

    for sym, pos in list(open_positions.items()):
        _close(sym, pos, pos["exit_date_natural"], _return_frac(pos, True), "natural(end-of-sim)")

    if not trade_log:
        return None
    log_df = pd.DataFrame(trade_log).sort_values("entry_date")
    if log_df.empty:
        return None
    first, last = log_df["entry_date"].min(), log_df["exit_date"].max()
    years = (last - first).days / 365.25
    final_cash = cash
    cagr = (final_cash / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan
    eq = pd.Series([c for _, c in sorted(equity_events)])
    peak = eq.cummax()
    mdd = float(((eq - peak) / peak).min())
    n_rot = int(log_df["exit_reason"].str.startswith("rotated_out").sum())
    return {
        "n_trades": len(log_df), "years_span": round(years, 2),
        "trades_per_year": len(log_df) / years if years > 0 else np.nan,
        "win_rate": float((log_df["pnl"] > 0).mean()),
        "avg_pnl_pct": float(log_df["pnl_pct"].mean()),
        "cagr": cagr, "final_capital": final_cash, "mdd": mdd, "n_rotated_out": n_rot,
        "n_unaffordable": n_unaffordable, "log": log_df,
        "equity_events": sorted(equity_events),  # [(date, cash), ...] — 자본곡선 그래프용(날짜 보존)
    }


# --------------------------------------------------------------------------- #
# Pyramiding (불타기) capacity 시뮬레이션 — 2026-08-13, 사용자 지시.
# `simulate()`는 `open_positions: dict[symbol, position]`이라 종목당 슬롯 1개
# 강제(`if c["symbol"] in open_positions: continue`)가 구조에 박혀있어, 별도
# 함수로 분리(원본은 절대 안 건드림 — S21-24 등 이미 검증된 파이프라인이 의존).
# --------------------------------------------------------------------------- #

SELECTION_MODES = [
    ("normal", "기존 로테이션 기준(재신호 특별취급 없음)"),
    ("exclude_repeat", "재신호 종목 제외(종목당 사실상 1포지션으로 회귀)"),
    ("prioritize_repeat", "재신호 종목 우선(불타기 포지션부터 보호)"),
]


def simulate_pyramid(strategy: str, candidates_by_day: dict, close_lookup, master_dates: pd.DatetimeIndex,
                     max_positions: int, rotation: str, selection_mode: str,
                     natural_col: str, sizing_mode: str,
                     costs: dict, initial_capital: float, risk_pct: float, mc_lookup=None) -> dict | None:
    """simulate()와 동일 구조(비용모델/사이징/로테이션 그대로 재사용)지만
    `open_positions`를 심볼이 아니라 `(symbol, entry_date)` 튜플로 키잉해서
    같은 종목의 포지션이 여러 개(불타기) 동시에 열려있을 수 있다.

    `selection_mode`:
      - "normal": 재신호 여부와 무관하게 기존 rotation 기준(mktcap/pnl/return/
        time/extreme) 그대로 포지션 단위로 적용.
      - "exclude_repeat": 이미 그 종목의 포지션이 하나라도 열려있으면 새
        신호는 후보에서 아예 제외(불타기 안 함, capacity_grid_lib.simulate()
        원본과 유사하지만 이 함수 안에서 재현해 다른 축과 나란히 비교 가능).
      - "prioritize_repeat": 슬롯이 다 찼을 때 "이미 다른 레그가 열려있는
        종목"의 포지션은 뒤로 미루고(방어), 단일-레그 종목부터 로테이션으로
        방출 — 전부 다중레그뿐이면 그때만 다중레그 중에서도 방출.
    """
    cash = initial_capital
    open_positions: dict[tuple, dict] = {}  # (symbol, entry_date) -> position(+"symbol")
    trade_log = []
    equity_events = [(master_dates[0], cash)]
    n_unaffordable = 0

    def _return_frac(pos: dict, is_natural: bool, px: float | None = None) -> float:
        return pos["return_pct_natural"] if is_natural else mark_to_market(
            pos["entry_price"], pos["stop_level"], px, "return", costs)

    def _close(key: tuple, pos: dict, date: pd.Timestamp, r: float, reason: str):
        nonlocal cash
        sym = pos["symbol"]
        pnl = pos["capital_committed"] * r
        cash += pos["capital_committed"] + pnl
        trade_log.append({"strategy": strategy, "capacity": max_positions, "rotation": rotation,
                          "selection_mode": selection_mode, "sizing_mode": sizing_mode, "symbol": sym,
                          "entry_date": pos["entry_date"], "exit_date": date, "pnl": pnl, "pnl_pct": r,
                          "capital_committed": pos["capital_committed"],
                          "exit_reason": reason, "capital_after": cash})
        equity_events.append((date, cash))

    def symbols_open() -> set:
        return {p["symbol"] for p in open_positions.values()}

    def eviction_candidates() -> list[tuple]:
        """방출 후보 키 목록 — prioritize_repeat면 단일-레그 종목의 포지션을
        먼저 소진, 전부 다중레그면 전체로 확대."""
        if selection_mode != "prioritize_repeat":
            return list(open_positions.keys())
        counts: dict[str, int] = {}
        for p in open_positions.values():
            counts[p["symbol"]] = counts.get(p["symbol"], 0) + 1
        single_leg_keys = [k for k, p in open_positions.items() if counts[p["symbol"]] == 1]
        return single_leg_keys if single_leg_keys else list(open_positions.keys())

    for date in master_dates:
        for key in list(open_positions):
            pos = open_positions[key]
            if pos["exit_date_natural"] == date:
                _close(key, pos, date, _return_frac(pos, True), "natural")
                del open_positions[key]

        cands = candidates_by_day.get(date)
        if not cands:
            continue
        rotated_today = False
        take = sorted(cands, key=lambda c: -c["score"])
        for c in take:
            key = (c["symbol"], c["entry_date"])
            if key in open_positions:
                continue
            if selection_mode == "exclude_repeat" and c["symbol"] in symbols_open():
                continue  # 이미 이 종목 포지션이 열려있으면 재신호는 후보에서 제외
            free = max_positions - len(open_positions)
            if free > 0:
                newpos = _open_position(c, cash, sizing_mode, risk_pct)
                if newpos is None:
                    n_unaffordable += 1
                    continue
                cash -= newpos["capital_committed"]
                open_positions[key] = dict(newpos, symbol=c["symbol"])
                continue
            if rotated_today or not open_positions:
                break

            pool = eviction_candidates()
            if not pool:
                break
            if rotation == "time":
                evict_key = min(pool, key=lambda k: open_positions[k]["entry_date"])
            elif rotation == "extreme":
                evict_key = min(pool, key=lambda k: open_positions[k]["score"])
            elif rotation == "mktcap_desc":
                evict_key = max(pool, key=lambda k: (mc_lookup(open_positions[k]["symbol"], date)
                                                     if mc_lookup and pd.notna(mc_lookup(open_positions[k]["symbol"], date)) else -np.inf))
            elif rotation == "mktcap_asc":
                evict_key = min(pool, key=lambda k: (mc_lookup(open_positions[k]["symbol"], date)
                                                     if mc_lookup and pd.notna(mc_lookup(open_positions[k]["symbol"], date)) else np.inf))
            elif rotation in ("pnl", "return"):
                mode = "pnl" if rotation == "pnl" else "return"
                def mtm_key(k):
                    pos = open_positions[k]
                    px = close_lookup(pos["symbol"], date)
                    if px is None or pd.isna(px):
                        return np.inf
                    return mark_to_market(pos["entry_price"], pos["stop_level"], px, mode, costs)
                evict_key = min(pool, key=mtm_key)
            else:
                raise ValueError(rotation)

            epos = open_positions[evict_key]
            px = close_lookup(epos["symbol"], date)
            if px is None or pd.isna(px):
                break
            _close(evict_key, epos, date, _return_frac(epos, False, px), f"rotated_out({rotation})")
            del open_positions[evict_key]
            newpos = _open_position(c, cash, sizing_mode, risk_pct)
            if newpos is None:
                n_unaffordable += 1
                rotated_today = True
                continue
            cash -= newpos["capital_committed"]
            open_positions[key] = dict(newpos, symbol=c["symbol"])
            rotated_today = True

    for key, pos in list(open_positions.items()):
        _close(key, pos, pos["exit_date_natural"], _return_frac(pos, True), "natural(end-of-sim)")

    if not trade_log:
        return None
    log_df = pd.DataFrame(trade_log).sort_values("entry_date")
    if log_df.empty:
        return None
    first, last = log_df["entry_date"].min(), log_df["exit_date"].max()
    years = (last - first).days / 365.25
    final_cash = cash
    cagr = (final_cash / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan
    eq = pd.Series([c for _, c in sorted(equity_events)])
    peak = eq.cummax()
    mdd = float(((eq - peak) / peak).min())
    n_rot = int(log_df["exit_reason"].str.startswith("rotated_out").sum())
    return {
        "n_trades": len(log_df), "years_span": round(years, 2),
        "trades_per_year": len(log_df) / years if years > 0 else np.nan,
        "win_rate": float((log_df["pnl"] > 0).mean()),
        "avg_pnl_pct": float(log_df["pnl_pct"].mean()),
        "cagr": cagr, "final_capital": final_cash, "mdd": mdd, "n_rotated_out": n_rot,
        "n_unaffordable": n_unaffordable, "log": log_df,
        "equity_events": sorted(equity_events),
    }
