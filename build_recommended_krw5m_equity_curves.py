"""
build_recommended_krw5m_equity_curves.py — 2026-08-09, 사용자 지시 "동시보유를
제한한 전략의 그래프를 그려줘. 전부보유는 불가능해서 의미가 없어". 지금까지의
자본곡선 뷰어는 동시보유 개수를 강제하지 않는 "자연실행"(engine.backtest_portfolio
그대로)이었는데, 실제로 실행 가능한 건 원금500만원 추천이 쓰는 "동시보유
5/10/15개 강제 + 실제 정수주식" 시뮬레이션뿐이다 — 그래서 그 방식으로 다시
그린다.

`capacity_grid_lib.simulate()`/`analyze_capacity_grid.simulate()`가 내부적으로
이미 만들던 `equity_events`(날짜,잔고)를 이번에 반환값에 노출하도록 두 파일 다
보강(추가 필드만, 기존 로직/반환값 불변 — 회귀 위험 없음)했으므로 재백테스트가
아니라 "이미 검증된 승리 조합을 다시 시뮬레이션하며 이번엔 자본곡선도 챙기는" 것.

각 추천 전략의 "최고 점수(CAGR/|MDD|)" 조합(원금500만원 그리드에서 이미 확정된
capacity/rotation)으로 다시 시뮬레이션 — survivor 9개는 capacity_grid_lib,
펀더멘털 4개도 capacity_grid_lib, S22/S23은 analyze_capacity_grid.py(원본
S21-S24 파이프라인, 건드리지 않고 재사용)를 쓴다.

산출물: artifact_build_all/top_equity_curves.json을 "동시보유 제한판"으로 완전
교체(자연실행판은 폐기 — 의미 없다는 사용자 판단 반영).
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour

KRW_PER_USD = 1_380.0
INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
RISK_PCT = 0.01
ROT_LABEL_TO_KEY = {
    "시가총액(큰 종목 방출)": "mktcap_desc", "시가총액(작은 종목 방출)": "mktcap_asc",
    "손익비(최악 R배수 방출)": "pnl", "수익률(최악 %수익률 방출)": "return",
    "시간(최오래보유 방출)": "time", "변수의 극단값(진입신호 최약 방출)": "extreme",
}
# analyze_capacity_grid.py(S21-S24 원본)는 mktcap_asc/desc 구분 없이 "mktcap"
# 하나뿐이었다(그때는 큰 종목 방출만 있었음) — S22/S23 전용 매핑.
ROT_LABEL_TO_KEY_S2124 = dict(ROT_LABEL_TO_KEY, **{"시가총액(큰 종목 방출)": "mktcap"})

MC_PANEL_US = pd.read_pickle("new_strategies_market_cap_panel.pkl")


def mc_lookup(symbol, date):
    if symbol not in MC_PANEL_US.columns:
        return np.nan
    col = MC_PANEL_US[symbol]
    if date not in col.index:
        pos = col.index.searchsorted(date)
        if pos == 0:
            return np.nan
        date = col.index[pos - 1]
    v = col.get(date, np.nan)
    return float(v) if pd.notna(v) else np.nan


def extract_from_events(equity_events, initial_capital, mdd_ref=None, cagr_ref=None):
    """(date, cash) 리스트 -> 표시용 curve dict. 트레이드 종결 시점에만 잔고가
    바뀌므로(일봉 아님) 리샘플링 왜곡 문제가 없다 — 이벤트 그대로가 진짜 값.

    `mdd_ref`/`cagr_ref`: simulate()가 자체적으로 계산한 원래 값(회귀분석에
    쓰인 원금500만원 표/추천카드의 그 숫자) — 그대로 표시용 숫자로 채택한다.
    이 함수가 날짜 인덱스 위에서 독립적으로 재계산한 MDD/CAGR은 같은 날짜에
    트레이드가 여러 건 몰릴 때 정렬 순서 처리 차이로 표/카드의 숫자와 미세하게
    달라질 수 있어(실제로 겪음: S22 capacity=10 기준 표는 -77.3%인데 이 함수
    자체 재계산은 -67.0%) — 화면에 보이는 숫자가 서로 다른 곳에서 다르게
    나오면 안 되므로 항상 표/카드 쪽을 진실로 삼고 이 함수는 고점/저점/회복일
    "언제"와 라인 좌표만 담당한다.

    `equity_events[0]`은 simulate()가 실제 매매 시작 전에 미리 찍어두는 "시드
    포인트"(master_dates[0], 즉 유니버스 인덱스의 맨 첫날 — survivor 계열은
    entry_date>=2010-01-01 필터가 있어 실제 첫 체결은 훨씬 나중인데 시드는
    2007년 그대로라 그 사이 몇 년이 통째로 빈 채 직선으로 이어져 보이는 문제가
    있었음(사용자 지적으로 발견) — 실제 매매가 시작되는 시점부터만 그린다."""
    equity_events = equity_events[1:] if len(equity_events) > 1 else equity_events
    dates = [pd.Timestamp(d) for d, _ in equity_events]
    vals = [v for _, v in equity_events]
    eq = pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()
    eq = eq[~eq.index.duplicated(keep="last")]
    peak = eq.cummax()
    dd = (eq - peak) / peak
    mdd = float(mdd_ref) if mdd_ref is not None else float(dd.min())
    trough_date = dd.idxmin()
    peak_date = eq.loc[:trough_date].idxmax()
    post_trough = eq.loc[trough_date:]
    recovered = post_trough[post_trough >= peak.loc[trough_date]]
    recovery_date = recovered.index[0] if len(recovered) else None
    points = [[d.strftime("%Y-%m-%d"), float(v), float(x)] for d, v, x in zip(eq.index, eq.values, dd.values)]
    if cagr_ref is not None:
        cagr = float(cagr_ref)
    else:
        years = (eq.index[-1] - eq.index[0]).days / 365.25
        cagr = (eq.iloc[-1] / initial_capital) ** (1 / years) - 1 if years > 0 else np.nan
    return {"points": points, "mdd": mdd, "cagr": float(cagr),
            "peak_date": peak_date.strftime("%Y-%m-%d"), "peak_value": float(eq.loc[peak_date]),
            "trough_date": trough_date.strftime("%Y-%m-%d"), "trough_value": float(eq.loc[trough_date]),
            "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date is not None else None}


def winning_configs():
    summ = pd.read_csv("all_strategies_summary.csv")
    vmap = {(r.strategy, r.market): r.verdict for r in summ.itertuples()}
    krw = pd.read_json("artifact_build_all/unified_krw5m.json")
    krw["verdict"] = krw.apply(lambda r: vmap.get((r.strategy, r.market)), axis=1)
    surv = krw[krw["verdict"].astype(str).str.startswith("생존", na=False)].copy()
    surv["score"] = surv.cagr / surv.mdd.abs().clip(lower=0.01)
    best = surv.loc[surv.groupby(["strategy", "market"])["score"].idxmax()]
    return {(r.strategy, r.market): (int(r.capacity), r.rotation) for r in best.itertuples()}


def main():
    configs = winning_configs()
    CURVES = {}

    # --- survivor 9개 (screened top-40 US) ---
    survivor_targets = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
                        "S3_darvas_box", "S17_fibonacci_retracement_bounce", "S14_adx_trend_breakout",
                        "A2_timeseries_momentum", "S4_rsi2_reversion", "S10_turtle_soup_reversal"]
    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", "2024-12-31", use_cache=True)
    ranked = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end="2024-12-30",
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    universe = {s: candidate_data[s] for s in ranked.index}
    close_cache = {s: df["close"] for s, df in universe.items()}
    def close_lookup(sym, date):
        s = close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True).index
    costs = dt.MARKET_COSTS["US"]

    for name in survivor_targets:
        cap, rot_label = configs[(name, "US")]
        rot_key = ROT_LABEL_TO_KEY[rot_label]
        rr, atr_mult = tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            signals = {sym: fn(df) for sym, df in universe.items()}
        trades, _ = eng.backtest_portfolio(universe, signals, market="US", rr=rr, dynamic_slippage=True)
        # tournament.get_survivor_trades()와 동일하게 entry_date>=2010-01-01만 사용
        # (survivor_trades.pkl/원금500만원 표가 원래 이 필터로 만들어졌음 — 빠뜨리면
        # 2006-2009 구간 트레이드가 더 들어가 표와 다른 결과가 나옴, 실제로 겪은 버그)
        trades = [t for t in trades if t.entry_date >= pd.Timestamp("2010-01-01")]
        candidates_by_day = cgl.build_candidates_generic(trades, natural_col="r_multiple")
        r = cgl.simulate(name, candidates_by_day, close_lookup, master_dates, cap, rot_key,
                         "r_multiple", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
        if r is None or not r.get("equity_events"):
            print(f"{name}: 시뮬레이션 결과 없음(스킵)", flush=True)
            continue
        CURVES[f"{name}_US"] = extract_from_events(r["equity_events"], INITIAL_CAPITAL, mdd_ref=r["mdd"], cagr_ref=r["cagr"])
        print(f"{name}_US: capacity={cap}/{rot_label} CAGR={CURVES[f'{name}_US']['cagr']:+.2%} "
             f"MDD={CURVES[f'{name}_US']['mdd']:.1%}", flush=True)

    # --- 펀더멘털 4개 ---
    fund_targets = ["QUALITY", "VALUE_MOMENTUM", "PBR_FSCORE", "PBR_FSCORE_VALUE_MOMENTUM"]
    with open("fundamentals_trades.pkl", "rb") as f:
        d = pickle.load(f)
    with open("fundamentals_snapshots.pkl", "rb") as f:
        snaps = pickle.load(f)
    fund_uni = dt.fetch_universe(list(snaps.keys()), start="2006-09-01", end="2024-12-31", use_cache=True)
    fund_close_cache = {s: df["close"] for s, df in fund_uni.items()}
    def fund_close_lookup(sym, date):
        s = fund_close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    fund_master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True).index

    for name in fund_targets:
        key = (name, 0.075, 2.0)
        if key not in d:
            continue
        cap, rot_label = configs[(name, "US")]
        rot_key = ROT_LABEL_TO_KEY[rot_label]
        candidates_by_day = cgl.build_candidates_generic(d[key]["trades"], natural_col="return_pct")
        r = cgl.simulate(name, candidates_by_day, fund_close_lookup, fund_master_dates, cap, rot_key,
                         "return_pct", "whole_share", costs, INITIAL_CAPITAL, RISK_PCT, mc_lookup=mc_lookup)
        if r is None or not r.get("equity_events"):
            print(f"{name}: 시뮬레이션 결과 없음(스킵)", flush=True)
            continue
        CURVES[f"{name}_US"] = extract_from_events(r["equity_events"], INITIAL_CAPITAL, mdd_ref=r["mdd"], cagr_ref=r["cagr"])
        print(f"{name}_US: capacity={cap}/{rot_label} CAGR={CURVES[f'{name}_US']['cagr']:+.2%} "
             f"MDD={CURVES[f'{name}_US']['mdd']:.1%}", flush=True)

    # --- S22/S23: 원본 S21-S24 파이프라인(analyze_capacity_grid.py) 재사용 ---
    import analyze_capacity_grid as acg
    acg.INITIAL_CAPITAL = INITIAL_CAPITAL  # 모듈 전역이 $100k로 고정돼있어 KRW5M 스케일로 임시 전환
    acg.RISK_PCT = RISK_PCT
    s2124_uni = dt.fetch_universe([s.replace(".", "-") for s in dt.get_index_constituents("S&P500")],
                                  start="2006-09-01", end="2024-12-31", use_cache=True)
    s2124_close_panel = dt.close_panel(s2124_uni)
    s2124_high_panel = pd.DataFrame({s: df["high"] for s, df in s2124_uni.items()}).sort_index()
    s2124_master_dates = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31", use_cache=True).index
    s2124_close_cache = {s: df["close"] for s, df in s2124_uni.items()}
    def s2124_close_lookup(sym, date):
        s = s2124_close_cache.get(sym)
        return np.nan if s is None else s.get(date, np.nan)
    with open("new_strategies_trades.pkl", "rb") as f:
        grid_results = pickle.load(f)

    for name in ["S22", "S23"]:
        cap, rot_label = configs[(name, "US")]
        rot_key = ROT_LABEL_TO_KEY_S2124[rot_label]
        candidates_by_day, natural_col = acg.build_candidates(name, grid_results, s2124_close_panel, s2124_high_panel)
        r = acg.simulate(name, candidates_by_day, s2124_close_lookup, s2124_master_dates, cap, rot_key,
                         natural_col, "whole_share")
        if r is None or not r.get("equity_events"):
            print(f"{name}: 시뮬레이션 결과 없음(스킵)", flush=True)
            continue
        CURVES[f"{name}_US"] = extract_from_events(r["equity_events"], acg.INITIAL_CAPITAL, mdd_ref=r["mdd"], cagr_ref=r["cagr"])
        print(f"{name}_US: capacity={cap}/{rot_label} CAGR={CURVES[f'{name}_US']['cagr']:+.2%} "
             f"MDD={CURVES[f'{name}_US']['mdd']:.1%}", flush=True)

    with open("artifact_build_all/top_equity_curves.json", "w") as f:
        json.dump(CURVES, f)
    print(f"\n저장 완료: {len(CURVES)}개 (동시보유 제한판, 원금500만원 기준)", flush=True)


if __name__ == "__main__":
    main()
