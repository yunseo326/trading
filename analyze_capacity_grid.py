"""
analyze_capacity_grid.py — 2026-08-08, 사용자 지시 누적:

  1) "하루 1거래를 풀고 총 5개,10,15개로 조건을 바꿔보자. 하루에 5,10,15개까지
     매수할 수 있지만 보유하고 있는 종목이 5,10,15개를 넘어가면 안되는거야. 기존
     종목을 바꾸는 조건을 지금처럼 시가총액, 손익비, 수익률, 시간, 변수의
     극단값으로 진행하면 될 것 같아. 그리고 실제 매매일지도 만들어줘."
  2) "엔진버그를 고치고 지금계산부터는 제대로해줘 ... 손익을 %비율도 추가해줘.
     그리고 종목이 많으면 수익이 증가하는 이유로 종목의 가격때문일수도 있어 ...
     실제종목반영을 해야 현실적일 것 같은데..."

§8-3의 "하루 1거래"(capacity=1)를 §11류(S22 전용, 레짐필터 있음)의 자본상한+
로테이션 프레임으로 일반화해 capacity∈{5,10,15}로 완화, S21/S22/S23/S24 4개 전략
전체·전체기간(레짐필터 없음)에 적용 — 5x3x4=60개 시나리오. 캐노니컬 설정만 사용.

**설계**: 신규 후보 우선순위는 5개 시나리오 전부 "그 전략 고유 신호의 극단값"으로
통일(손익비/수익률/시간은 신규 신호엔 정의가 안 됨 — 보유이력 없음). 교체(꽉 찼을
때 방출)만 5개로 다르게: 시가총액(현재 시총 최대 보유종목 방출), 손익비(현재 평가
R배수 최악), 수익률(현재 평가 %수익률 최악), 시간(최오래보유), 변수의 극단값
(진입시점 신호점수 최약, 정적). 하루 최대 1회 교체(§11류 관례).

**2026-08-08 엔진버그 수정 반영**: `engine.py`에 `MIN_STOP_DIST_PCT=2%` 하한을
넣어 신호봉-체결일 갭으로 스탑거리가 압축되는 트레이드 자체를 원천 차단했다
(ALPHA_LOG.md §8-5/§8-6). 이 스크립트의 로컬 필터(stop_dist_pct<2% 사전제외)는
이제 "혹시 남아있으면" 잡아내는 회귀 점검용으로만 남겨둔다 — 정상이라면 0건이어야
한다(런타임에 개수 출력, 0이 아니면 경고).

**2026-08-08 사이징 모드 2종 비교(종목가격 반영 여부)**: 사용자가 "용량이 늘면
수익이 느는 게 종목가격 때문일 수도 있다"는 가설을 제기 — 기존 방식("fractional")은
`risk_dollars = capital*1%`를 종목가격과 무관하게 연속값으로 배분(소수 주식 매수
가정, 이 프로젝트 engine.py 전체가 쓰는 기존 관례)해 종목가격이 손익 계산에 전혀
개입하지 않는다. 이 가설을 직접 검증하기 위해 **"whole_share" 모드**를 추가:
실제 진입가(entry_price)와 스탑거리(entry_price-stop_level)로 **정수 주식수**
(`shares=floor(risk_dollars/stop_dist)`)를 계산하고 실제 투입액(`shares*entry_price`,
반올림 손실 포함)을 손익 베이스로 쓴다 — 비싼 종목일수록 목표 리스크금액을 정수
주식수로 못 채워 실제 투입액이 목표보다 작아지는(또는 극단적으론 1주도 못 사서
그 슬롯을 건너뛰는) 현실적 손실을 반영한다. 두 모드를 모두 돌려 나란히 비교.

**손익 % 비율**: 매매일지에 `pnl_pct`(그 트레이드에 배분된 자본 대비 실현수익률 —
fractional 모드에선 r_multiple/return_pct 그 자체, whole_share 모드에선 실제
투입액 대비 %) 컬럼을 추가.

산출물: 요약(strategy x capacity x rotation x sizing_mode, 120행) + 전량 매매일지
(모든 시나리오, symbol/entry/exit/pnl/pnl_pct/청산사유 포함) + 사이징모드 비교표.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import data as dt
import engine as eng
import indicators as ind
from analyze_new_strategies import CANONICAL
from swing_screens import formation_return_12_1

RISK_PCT = eng.DEFAULT_RISK_PCT  # 0.01
INITIAL_CAPITAL = 100_000.0
US_COSTS = dt.MARKET_COSTS["US"]
CAPACITIES = [5, 10, 15]
ROTATIONS = [("mktcap", "시가총액(큰 종목 방출)"), ("pnl", "손익비(최악 R배수 방출)"),
            ("return", "수익률(최악 %수익률 방출)"), ("time", "시간(최오래보유 방출)"),
            ("extreme", "변수의 극단값(진입신호 최약 방출)")]
SIZING_MODES = [("fractional", "이상적 소수주식(기존)"), ("whole_share", "실제 정수주식(종목가격 반영)")]

MC_PANEL = pd.read_pickle("new_strategies_market_cap_panel.pkl")


def lookup_mc(symbol: str, date: pd.Timestamp) -> float:
    if symbol not in MC_PANEL.columns:
        return np.nan
    col = MC_PANEL[symbol]
    if date not in col.index:
        pos = col.index.searchsorted(date)
        if pos == 0:
            return np.nan
        date = col.index[pos - 1]
    v = col.get(date, np.nan)
    return float(v) if pd.notna(v) else np.nan


def mark_to_market(entry_price: float, stop_level: float, exit_close: float, mode: str) -> float:
    exit_fill = exit_close * (1 - US_COSTS["slippage"])
    if mode == "return":
        entry_cost = entry_price * (1 + US_COSTS["commission"])
        sell_proceeds = exit_fill * (1 - US_COSTS["commission"] - US_COSTS["sell_tax"])
        return (sell_proceeds - entry_cost) / entry_cost if entry_cost else np.nan
    pnl_per_share = exit_fill * (1 - US_COSTS["commission"] - US_COSTS["sell_tax"]) \
        - entry_price * (1 + US_COSTS["commission"])
    stop_dist = entry_price - stop_level
    return pnl_per_share / stop_dist if stop_dist > 0 else np.nan


def build_candidates(strategy: str, grid_results: dict, close_panel: pd.DataFrame,
                     high_panel: pd.DataFrame) -> tuple[dict, str]:
    """-> (candidates_by_day, natural_return_col: 'r_multiple'|'return_pct')."""
    all_trades = grid_results[(strategy, *CANONICAL)]["trades"]
    trades = [t for t in all_trades if (t.entry_price - t.stop_level) / t.entry_price >= eng.MIN_STOP_DIST_PCT]
    n_filtered = len(all_trades) - len(trades)
    if n_filtered:
        print(f"  [경고] {strategy}: stop_dist_pct<{eng.MIN_STOP_DIST_PCT:.0%} 트레이드 {n_filtered}건 "
             f"— engine.py 수정이 반영 안 된 오래된 pkl일 가능성, 재확인 필요")
    else:
        print(f"  {strategy}: 사이징버그 회귀점검 통과(0건)")
    symbols = sorted({t.symbol for t in trades})
    natural_col = "r_multiple" if strategy in ("S21", "S22") else "return_pct"

    dfs = {}
    if strategy in ("S21", "S22"):
        dfs = {s: dt.fetch_ohlcv(s, start="2006-09-01", end="2024-12-31") for s in symbols}
        rsi2 = {s: ind.rsi(df, 2) for s, df in dfs.items()}
        if strategy == "S22":
            adx14 = {s: ind.adx(df, 14)["adx"] for s, df in dfs.items()}
            ibs_v = {s: ind.ibs(df) for s, df in dfs.items()}
    elif strategy == "S23":
        formation = formation_return_12_1(close_panel)
    elif strategy == "S24":
        proximity = close_panel / high_panel.rolling(252).max() - 1

    candidates_by_day: dict[pd.Timestamp, list[dict]] = {}
    skipped = 0
    for t in trades:
        sym = t.symbol
        ed = pd.Timestamp(t.entry_date)
        score = np.nan
        if strategy in ("S21", "S22"):
            df = dfs[sym]
            if ed not in df.index:
                skipped += 1
                continue
            loc = df.index.get_loc(ed)
            if loc < 1:
                skipped += 1
                continue
            sig_i = loc - 1
            r2 = rsi2[sym].iloc[sig_i]
            if strategy == "S21":
                if pd.notna(r2):
                    score = max(0.0, (5 - r2) / 5)
            else:
                adx = adx14[sym].iloc[sig_i]
                ibs_val = ibs_v[sym].iloc[sig_i]
                if pd.notna(r2) and pd.notna(adx) and pd.notna(ibs_val):
                    score = max(0, (10 - r2) / 10) + max(0, (20 - adx) / 20) + max(0, (0.2 - ibs_val) / 0.2)
        elif strategy == "S23":
            if ed in formation.index and sym in formation.columns:
                v = formation.at[ed, sym]
                score = float(v) if pd.notna(v) else np.nan
        elif strategy == "S24":
            if ed in proximity.index and sym in proximity.columns:
                v = proximity.at[ed, sym]
                score = float(v) if pd.notna(v) else np.nan

        if pd.isna(score):
            skipped += 1
            continue

        return_pct_natural = t.pnl / (t.shares * t.entry_price) if t.shares else np.nan
        rec = {
            "symbol": sym, "entry_date": ed, "score": float(score),
            "entry_price": t.entry_price, "stop_level": t.stop_level,
            "exit_date_natural": pd.Timestamp(t.exit_date),
            "r_multiple_natural": t.r_multiple, "return_pct_natural": return_pct_natural,
        }
        candidates_by_day.setdefault(ed, []).append(rec)
    print(f"  {strategy}: 후보 {sum(len(v) for v in candidates_by_day.values())}건 "
         f"(점수 계산 스킵 {skipped}건)")
    return candidates_by_day, natural_col


def _open_position(c: dict, cash: float, sizing_mode: str) -> dict | None:
    """공통 슬롯 오픈 로직 — 위험기반 사이징(risk_dollars=가용현금x1%, 실제 투입액=
    risk_dollars/stop_pct, `engine.py`의 risk_dollars=cash*risk_pct 관례와 동일하게
    가용현금 기준)을 4개 전략 전부에 통일 적용한다.

    **2026-08-08 자체발견(3번째) — 무한현금 가정 버그**: 첫 구현은 `capital_committed`를
    가용현금과 대조하지 않고 매 슬롯마다 독립적으로 계산했다 — 스탑7.5%에서 위험
    기반 사이징의 실제 투입액은 risk_dollars의 1/stop_pct(~13.3배)라, capacity=15면
    이론상 15x13.3%=200%까지 "투입"돼 무담보 레버리지가 생겼다(S23/S24는 원래
    직접비중 방식이라 이 스케일링이 아예 없었다가 실수로 붙어 CAGR이 10배씩
    부풀었던 게 발견 계기). 이제 가용현금을 명시적으로 추적하고 `capital_committed
    <= cash`를 강제한다 — 부족하면(whole_share: 1주도 못 사면, fractional: 남은
    현금으로 캡) 슬롯을 건너뛴다."""
    stop_dist = c["entry_price"] - c["stop_level"]
    if stop_dist <= 0 or cash <= 0:
        return None
    risk_dollars_target = cash * RISK_PCT
    shares_by_risk = risk_dollars_target / stop_dist
    if sizing_mode == "fractional":
        capital_committed = min(shares_by_risk * c["entry_price"], cash)
        if capital_committed <= 0:
            return None
        return dict(c, capital_committed=capital_committed)
    shares_by_cash = cash / c["entry_price"]
    shares = int(min(shares_by_risk, shares_by_cash))
    if shares <= 0:
        return None  # 종목가격이 비싸 위험예산/가용현금으로 1주도 못 삼
    return dict(c, capital_committed=shares * c["entry_price"])


def simulate(strategy: str, candidates_by_day: dict, close_lookup, master_dates: pd.DatetimeIndex,
            max_positions: int, rotation: str, natural_col: str, sizing_mode: str) -> dict:
    """가용현금(cash) 명시적 추적 — 포지션 오픈 시 capital_committed만큼 즉시 차감,
    청산 시 원금+손익을 되돌려받는다(무담보 레버리지 방지, `_open_position` 독스트링
    참고). 손익 계산은 항상 return_pct 기반(실제 투입액 x %수익률 — capital_committed가
    이미 진짜 달러 금액이므로 전략 구분 없이 동일 공식이 성립)."""
    cash = INITIAL_CAPITAL
    open_positions: dict[str, dict] = {}
    trade_log = []
    equity_events = [(master_dates[0], cash)]
    n_unaffordable = 0

    def _return_frac(pos: dict, is_natural: bool, px: float | None = None) -> float:
        return pos["return_pct_natural"] if is_natural else mark_to_market(pos["entry_price"], pos["stop_level"], px, "return")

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
                newpos = _open_position(c, cash, sizing_mode)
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
            elif rotation == "mktcap":
                evict_sym = max(open_positions, key=lambda s: (lookup_mc(s, date) if pd.notna(lookup_mc(s, date)) else -np.inf))
            elif rotation in ("pnl", "return"):
                mode = "pnl" if rotation == "pnl" else "return"
                def mtm_key(s):
                    pos = open_positions[s]
                    px = close_lookup(s, date)
                    if px is None or pd.isna(px):
                        return np.inf
                    return mark_to_market(pos["entry_price"], pos["stop_level"], px, mode)
                evict_sym = min(open_positions, key=mtm_key)
            else:
                raise ValueError(rotation)

            epos = open_positions[evict_sym]
            px = close_lookup(evict_sym, date)
            if px is None or pd.isna(px):
                break
            _close(evict_sym, epos, date, _return_frac(epos, False, px), f"rotated_out({rotation})")
            del open_positions[evict_sym]
            newpos = _open_position(c, cash, sizing_mode)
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
        return None  # 2026-08-09: 빈 trade_log에서 sort_values("entry_date")가 KeyError
                      # 나던 버그 수정(capacity_grid_lib.py와 동일 패턴, ALPHA_LOG.md §22 참고)
    log_df = pd.DataFrame(trade_log).sort_values("entry_date")
    if log_df.empty:
        return None
    first, last = log_df["entry_date"].min(), log_df["exit_date"].max()
    years = (last - first).days / 365.25
    final_cash = cash
    cagr = (final_cash / INITIAL_CAPITAL) ** (1 / years) - 1 if years > 0 else np.nan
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
        "equity_events": sorted(equity_events),  # 2026-08-09: 자본곡선 그래프용(날짜 보존) — capacity_grid_lib.py와 동일 보강
    }


def main():
    print("전체 S&P500 유니버스 로딩(캐시)...")
    sp500 = dt.get_index_constituents("S&P500")
    syms = [s.replace(".", "-") for s in sp500]
    uni = dt.fetch_universe(syms, start="2006-09-01", end="2024-12-31", use_cache=True)
    close_panel = dt.close_panel(uni)
    high_panel = pd.DataFrame({s: df["high"] for s, df in uni.items()}).sort_index()
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True).index

    close_cache = {s: df["close"] for s, df in uni.items()}

    def close_lookup(sym, date):
        s = close_cache.get(sym)
        if s is None:
            return np.nan
        return s.get(date, np.nan)

    with open("new_strategies_trades.pkl", "rb") as f:
        grid_results = pickle.load(f)

    summary_rows = []
    all_logs = []
    for strategy in ["S21", "S22", "S23", "S24"]:
        print(f"\n=== {strategy} ===")
        candidates_by_day, natural_col = build_candidates(strategy, grid_results, close_panel, high_panel)
        for cap in CAPACITIES:
            for rot_key, rot_label in ROTATIONS:
                for sizing_key, sizing_label in SIZING_MODES:
                    r = simulate(strategy, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                                natural_col, sizing_key)
                    if r is None:
                        continue
                    summary_rows.append({
                        "strategy": strategy, "capacity": cap, "rotation": rot_label,
                        "sizing_mode": sizing_label, "n_trades": r["n_trades"],
                        "trades_per_year": r["trades_per_year"], "win_rate": r["win_rate"],
                        "avg_pnl_pct": r["avg_pnl_pct"], "cagr": r["cagr"], "mdd": r["mdd"],
                        "final_capital": r["final_capital"], "n_rotated_out": r["n_rotated_out"],
                        "n_unaffordable": r["n_unaffordable"],
                    })
                    all_logs.append(r["log"])
                    print(f"  cap={cap:2d} {rot_label:24s} [{sizing_label}]: n={r['n_trades']:5d}, "
                         f"CAGR {r['cagr']:+7.2%}, MDD {r['mdd']:7.1%}, 못산슬롯{r['n_unaffordable']:4d}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv("new_strategies_capacity_grid_summary.csv", index=False)
    trades_all = pd.concat(all_logs, ignore_index=True)
    trades_all.to_csv("new_strategies_capacity_grid_trades.csv", index=False)
    print(f"\n저장: new_strategies_capacity_grid_summary.csv ({len(summary)}행, "
         f"{len(CAPACITIES)}x{len(ROTATIONS)}x{len(SIZING_MODES)}x4전략), "
         f"new_strategies_capacity_grid_trades.csv ({len(trades_all)}건 — 실제 매매일지)")

    print("\n=== 전략별 최우량 (capacity x rotation x sizing) CAGR ===")
    best = summary.loc[summary.groupby("strategy")["cagr"].idxmax()]
    print(best.to_string(index=False))

    print("\n=== 사이징모드 비교 (전략별, capacity=15 평균 CAGR) ===")
    cmp15 = summary[summary.capacity == 15].groupby(["strategy", "sizing_mode"])["cagr"].mean().unstack()
    print(cmp15.to_string())


if __name__ == "__main__":
    main()
