"""
build_top5_live_playbook.py — 2026-08-18, 사용자 지시 "기존이랑 이번에
사용한거랑 합쳐서 실제로 어떻게 사용해야하는지도 만들어줘".

`build_todays_recommendations.py`(기존 — top4 A1/S8/S13/S17b, 고정 스냅샷
스크리닝, SURVIVOR_PARAMS canonical RR)의 "오늘 시점 신호 계산" 로직
(find_open_position — 신규진입 vs 기존보유연장 구분, 1차 신호일 기준값
유지)을 그대로 재사용하되, 이번 세션(§68)에서 나온 3가지를 반영해 갱신한다:

1. **전략 집합**: top4(S17b 포함) 대신 이번 세션이 실제로 RR/스크리닝/
   레짐×시총을 검증한 **top5(A1/S8/S13/S17-원본/S3)**를 쓴다 — S17b는
   동적청산이라 RR 스윕 자체가 적용 안 되는 별개 변형(§53)이라서 이번
   검증 대상에서 애초에 제외됐다.
2. **손익비(RR)**: §68 종합결론에서 "S13은 canonical RR=3보다 RR=2가
   월간스크리닝 하 스코어가 뚜렷이 낫다(0.257 vs 0.213)"는 게 확인돼
   S13만 RR=2.0으로 갱신, 나머지 4개는 canonical 유지.
3. **레짐×시총 caveat**: 매 신호마다 현재 레짐(`data.classify_regime`)과
   그 종목의 시가총액 3분위(`new_strategies_market_cap_panel.pkl` 평균
   기준, §68과 동일 방법론)를 태깅해서, §68에서 발견한 전략별 조건부
   약점/강점 caveat을 신호 옆에 그대로 붙인다(예: S8이 약세장에서 신호를
   내면 "이 조건은 태깅방식 민감도 있음" caveat, A1/S3가 소형주에서 신호를
   내면 "소형주 국한 시 엣지 약함" caveat).

**스크리닝 방식(중요)**: §68에서 확인했듯 "월간 재스크리닝"은 매번 새로
스크린하는 게 아니라 **~21거래일마다 한 번 스크린하고 그 사이엔 유니버스를
고정**하는 방식이다. 이 스크립트는 실행 시점 기준 1회 스크리닝하고, 그
결과를 "이번 재스크리닝 시점"으로 표시한다 — 실제 운용 시 다음 재스크리닝
(다음 실행)까지는 오늘 뽑힌 유니버스를 그대로 유지해야 하고, 매일 다시
스크린하면 안 된다(그러면 §68 섹션3이 검증한 월간 스크리닝의 성과 자체가
재현되지 않는다). 이 원칙을 산출물 note와 아티팩트 본문에 명시한다.

산출물: artifact_build_top5/top5_live_signals.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import capacity_grid_lib as cgl
import data as dt
import engine as eng
import strategies as strat
import tournament as tour
from build_todays_recommendations import find_open_position, winning_configs
from build_top5_regime_tercile_breakdown import TIERS

ROT_LABEL_TO_KEY = {
    "시가총액(큰 종목 방출)": "mktcap_desc", "시가총액(작은 종목 방출)": "mktcap_asc",
    "손익비(최악 R배수 방출)": "pnl", "수익률(최악 %수익률 방출)": "return",
    "시간(최오래보유 방출)": "time", "변수의 극단값(진입신호 최약 방출)": "extreme",
}

TOP5 = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
       "S17_fibonacci_retracement_bounce", "S3_darvas_box"]

# canonical RR(SURVIVOR_PARAMS) 유지, S13만 §68 종합결론에 따라 2.0으로 갱신.
UPDATED_RR = {
    "A1_volatility_breakout": 4.0, "S8_lw_volatility_breakout": 4.0,
    "S13_nr7_breakout": 2.0, "S17_fibonacci_retracement_bounce": 3.0,
    "S3_darvas_box": 3.0,
}
RESCREEN_CADENCE_DAYS = 21  # §68 build_eligibility()와 동일(월간 = 21거래일)
UNIVERSE_STATE_PATH = Path("top5_universe_state.json")

# 사용자 지시(2026-08-18) "사용법에 손익률얼마, 조건 뭐 이런식으로" — 진입조건
# 평문 요약(build_top10_guide.py PRINCIPLE과 동일 문구, 그 파일을 import하면
# main()이 없어 깔끔하게 재사용 불가하므로 문구만 그대로 복사 — 원문 수정 시
# 그 파일도 같이 갱신 필요).
PLAIN_RULE = {
    "A1_volatility_breakout": {
        "condition": "종가가 최근 20거래일 최고가(전일까지)를 상향 돌파하면 매수",
        "stop_rule": "ATR 기반 변동성 스탑"},
    "S8_lw_volatility_breakout": {
        "condition": "오늘 시가+전일 레인지x0.5를 종가가 상향 돌파하면 매수(Larry Williams 변동성 돌파)",
        "stop_rule": "ATR 기반 변동성 스탑"},
    "S13_nr7_breakout": {
        "condition": "최근 7일 중 레인지가 가장 좁았던 날(NR7) 다음날, 그 날의 고가를 종가가 돌파하면 매수",
        "stop_rule": "ATR 기반 변동성 스탑"},
    "S17_fibonacci_retracement_bounce": {
        "condition": "50일 스윙의 38.2~61.8% 되돌림대(골든포켓)에서 양봉 반등 시 매수",
        "stop_rule": "ATR 기반 변동성 스탑"},
    "S3_darvas_box": {
        "condition": "20일 박스(다바스 박스) 상단 돌파 시 매수",
        "stop_rule": "박스 하단과 ATR 스탑 중 더 넓은 쪽"},
}


def trading_days_elapsed(index: pd.DatetimeIndex, since: pd.Timestamp, through: pd.Timestamp) -> int:
    return int(((index > since) & (index <= through)).sum())


def load_or_screen_universe(today_str: str, sp500_pool: list[str]):
    """§68에서 검증한 '월간 재스크리닝'은 매번 새로 스크린하는 게 아니라
    ~21거래일마다 한 번 스크린하고 그 사이엔 유니버스를 고정하는 방식이다.
    사용자 지시(2026-08-18) "하루마다 스크리닝할때 어떻게 사용하면 되는지" —
    이 함수가 그 답: 매일 이 스크립트를 실행해도 되지만, 저장된 지난
    재스크리닝일로부터 아직 RESCREEN_CADENCE_DAYS(21거래일)가 안 지났으면
    스크리닝을 건너뛰고 저장된 유니버스를 재사용한다(그 유니버스 종목들의
    최신 가격만 갱신해서 신호는 매일 새로 체크). 지났으면 새로 스크린하고
    상태를 갱신한다."""
    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=today_str, use_cache=True)
    as_of = us500.index[-1]
    as_of_str = as_of.strftime("%Y-%m-%d")

    if UNIVERSE_STATE_PATH.exists():
        state = json.loads(UNIVERSE_STATE_PATH.read_text())
        screen_date = pd.Timestamp(state["screen_date"])
        elapsed = trading_days_elapsed(us500.index, screen_date, as_of)
        if elapsed < RESCREEN_CADENCE_DAYS:
            symbols = state["symbols"]
            candidate_data = dt.fetch_universe(symbols, "2006-09-01", today_str, use_cache=True)
            universe_today = {s: candidate_data[s] for s in symbols if s in candidate_data}
            return {
                "universe": universe_today, "as_of": as_of, "as_of_str": as_of_str,
                "rescreened": False, "screen_date": state["screen_date"],
                "days_since_screen": elapsed, "days_until_next_rescreen": RESCREEN_CADENCE_DAYS - elapsed,
            }

    candidate_data = dt.fetch_universe(sp500_pool, "2006-09-01", today_str, use_cache=True)
    ranked = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end=as_of_str,
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    symbols = ranked.index.tolist()
    universe_today = {s: candidate_data[s] for s in symbols}
    UNIVERSE_STATE_PATH.write_text(json.dumps({"screen_date": as_of_str, "symbols": symbols}))
    return {
        "universe": universe_today, "as_of": as_of, "as_of_str": as_of_str,
        "rescreened": True, "screen_date": as_of_str,
        "days_since_screen": 0, "days_until_next_rescreen": RESCREEN_CADENCE_DAYS,
    }

KRW_PER_USD = 1_380.0
INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
RISK_PCT = 0.01

# 사용자 지시(2026-08-18) "전체 합쳐서 총 5종목 보유하려고 하는데" — 5개 전략의
# capacity를 그대로 합치면(5+15+10+10+5=45) 실제 한 계좌로 운용 불가능한 숫자다.
# 전략간 rotation 지표(시가총액/손익비/시간/신호강도)는 서로 단위가 달라 백테스트로
# 검증된 교차전략 비교기준이 없으므로, 임의의 교차전략 스코어를 새로 발명하는 대신
# 가장 방어 가능한 배분을 썼다: 5개 전략 x 슬롯 1개(각 전략 자신의 rotation 순위
# 1위만 채택). 이후 사용자 지시(같은 날, "피보나치 추천종목은 모두 넣어줘") —
# S17은 §68 항목7에서 5개 전략 중 최고 연환산(+25.8%, 레짐 무관)으로 검증됐으니
# 1개가 아니라 그 전략의 capacity 이내 "추천종목"(우선순위표의 초록 배지, 실제
# 보유 가능한 상위 그룹) 전체를 채택한다. 나머지 4개 전략은 1위 1개만 유지.
# None이면 그 전략의 within_capacity 전체(=capacity 이내 전부), 정수면 상위 N개.
FINAL_PICK_LIMIT = {
    "A1_volatility_breakout": 1, "S8_lw_volatility_breakout": 1,
    "S13_nr7_breakout": 1, "S17_fibonacci_retracement_bounce": None,
    "S3_darvas_box": 1,
}

# §68 항목4~8의 정확한 결합조건(레짐 AND 시총)을 그대로 반영한 caveat 판정.
# 각 함수는 (regime, tercile) -> 해당 신호가 §68에서 검증한 그 조건에 실제로
# 해당하는지 여부까지 확인 후에만 문구를 붙인다(단일 축만 보고 붙이면 잘못된
# 조건에도 문구가 뜨는 오류가 생김 — 예: S13은 "소형+중형"일 때만 강한데
# 대형주 신호에도 문구가 붙는 버그가 초기 버전에 있었음, 수정함).
NOT_BEAR = {"bull", "sideways"}
SMALL_MID = {"소형(하위1/3)", "중형(중위1/3)"}


def caveats_for(name: str, regime: str, tercile: str | None) -> list[dict]:
    out = []
    if name == "S8_lw_volatility_breakout" and regime == "bear":
        out.append({"kind": "warn", "label": "태깅방식 민감(§68)", "text":
            "이 전략의 약세장 조건부 결과(+7.1%)는 재스크리닝시점/진입시점 태깅 방식에 따라 "
            "유일하게 ±2%p 기준을 넘겨(§68 섹션3, 표본도 n≈300로 작음) 신뢰도를 한 단계 낮춰서 볼 것."})
    if name == "A1_volatility_breakout" and regime in NOT_BEAR and tercile == "소형(하위1/3)":
        out.append({"kind": "warn", "label": "소형주 약점(§68 항목4)", "text":
            "이 전략은 소형주 국한 시 연환산 +3.3%로 헤드라인(+10.8%) 대비 크게 약해짐(§68 항목4) — "
            "엣지가 중형/대형주 쪽에 더 실려있어 이 신호는 상대적으로 약하게 취급."})
    if name == "S3_darvas_box" and regime in NOT_BEAR and tercile == "소형(하위1/3)":
        out.append({"kind": "warn", "label": "소형주 약점(§68 항목8)", "text":
            "이 전략은 소형주 국한 시 연환산 +3.2%로 헤드라인(+8.1%) 대비 크게 약해짐(§68 항목8) — "
            "엣지가 중형/대형주 쪽에 더 실려있어 이 신호는 상대적으로 약하게 취급."})
    if name == "S13_nr7_breakout" and regime in NOT_BEAR and tercile in SMALL_MID:
        out.append({"kind": "good", "label": "강한 조건(§68 항목6)", "text":
            "이 신호는 §68이 검증한 '유니버스를 넓게(소형+중형) 가져갈 때' 조건에 해당 — "
            "헤드라인(+13.5%)보다 오히려 강한 연환산 +21.5%(항목6) 조건이라 신뢰도 높게 취급."})
    if name == "S17_fibonacci_retracement_bounce" and tercile in SMALL_MID:
        out.append({"kind": "good", "label": "강한 조건(§68 항목7)", "text":
            "이 신호는 §68이 검증한 '레짐 제한 없이 소형+중형' 조건에 해당 — "
            "5개 전략 중 최고 연환산 +25.8%(항목7) 조건이라 신뢰도 높게 취급."})
    return out


def _current_mktcap(mc_panel: pd.DataFrame, symbol: str, as_of: pd.Timestamp) -> float:
    """build_rescreen_cadence_full16y.mc_lookup과 동일 패턴(가장 최근 이전
    가용일로 폴백)."""
    if symbol not in mc_panel.columns:
        return float("nan")
    col = mc_panel[symbol]
    if as_of not in col.index:
        pos = col.index.searchsorted(as_of)
        if pos == 0:
            return float("nan")
        as_of = col.index[pos - 1]
    v = col.get(as_of, float("nan"))
    return float(v) if pd.notna(v) else float("nan")


def _extremity_score(row: dict) -> float:
    """capacity_grid_lib.default_extremity_score와 동일 공식(스탑거리%가
    좁을수록 고득점) — row엔 이미 entry_price/stop_price가 있어 Trade 객체
    재구성 없이 바로 계산 가능."""
    if row["stop_pct"] is None:
        return float("-inf")
    lo, hi = eng.MIN_STOP_DIST_PCT, 0.30
    clipped = min(max(row["stop_pct"], lo), hi)
    return 1.0 - (clipped - lo) / (hi - lo)


def prioritize_rows(rows: list[dict], mc_panel: pd.DataFrame, as_of: pd.Timestamp) -> None:
    """전략별 rotation 규칙으로 오늘의 후보 전체(보유중+신규)에 우선순위를
    매겨 `priority_rank`(1=가장 안전)/`priority_metric_label`/
    `within_capacity`(상위 capacity개 이내인지)를 각 row에 채워넣는다(제자리
    수정)."""
    costs = dt.MARKET_COSTS["US"]
    by_strategy: dict[str, list[dict]] = {}
    for r in rows:
        by_strategy.setdefault(r["strategy"], []).append(r)

    for name, strat_rows in by_strategy.items():
        rot_key = ROT_LABEL_TO_KEY.get(strat_rows[0]["rotation"])
        cap = strat_rows[0]["capacity"]

        if rot_key == "mktcap_desc":
            def metric(r):
                mc = _current_mktcap(mc_panel, r["symbol"], as_of)
                return -mc if pd.notna(mc) else float("-inf")
            label = "시가총액 작은 순(큰 종목부터 방출)"
        elif rot_key == "mktcap_asc":
            def metric(r):
                mc = _current_mktcap(mc_panel, r["symbol"], as_of)
                return mc if pd.notna(mc) else float("-inf")
            label = "시가총액 큰 순(작은 종목부터 방출)"
        elif rot_key in ("pnl", "return"):
            mode = rot_key
            def metric(r, mode=mode):
                if r["stop_price"] is None:
                    return float("-inf")
                v = cgl.mark_to_market(r["entry_price"], r["stop_price"], r["close"], mode, costs)
                return v if pd.notna(v) else float("-inf")
            label = "현재 수익률/손익비 좋은 순(최악부터 방출)"
        elif rot_key == "time":
            metric = lambda r: r["entry_date"]  # 문자열 ISO 날짜, 최근일수록 큼 -> 안전
            label = "최근 진입 순(오래 보유한 것부터 방출)"
        elif rot_key == "extreme":
            metric = _extremity_score
            label = "진입신호 강도 순(약한 신호부터 방출)"
        else:
            metric = lambda r: 0.0
            label = "규칙 불명(우선순위 미산정)"

        ranked = sorted(strat_rows, key=lambda r: metric(r), reverse=True)
        for i, r in enumerate(ranked, start=1):
            r["priority_rank"] = i
            r["priority_metric_label"] = label
            r["within_capacity"] = i <= cap


def main():
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    configs = winning_configs()
    mc_panel = pd.read_pickle("new_strategies_market_cap_panel.pkl")
    avg_mc = mc_panel.mean(axis=0, skipna=True).dropna()
    sym_to_tercile = pd.qcut(avg_mc, 3, labels=TIERS).to_dict()

    # tour.build_candidate_pool()은 US만 필요해도 KOSPI/KOSDAQ까지 항상 같이
    # 가져오다 FDR 레이트리밋(HTTP 429)에 걸린 적이 있어 US만 직접 구성.
    sp500 = dt.get_index_constituents("S&P500")
    us_pool = sorted(set(sp500))

    uni = load_or_screen_universe(today, us_pool)
    universe_today, as_of, as_of_str = uni["universe"], uni["as_of"], uni["as_of_str"]
    if uni["rescreened"]:
        print(f"재스크리닝 실행(as_of={as_of_str}): top-{tour.TOP_N['US']} {len(universe_today)}종목 확보 — "
             f"다음 재스크리닝까지 {RESCREEN_CADENCE_DAYS}거래일 유지됨", flush=True)
    else:
        print(f"재스크리닝 생략(마지막 스크리닝 {uni['screen_date']}로부터 {uni['days_since_screen']}거래일 경과, "
             f"{RESCREEN_CADENCE_DAYS}거래일 미만) — 저장된 유니버스 {len(universe_today)}종목 재사용, "
             f"신호만 오늘({as_of_str}) 기준으로 재계산. 다음 재스크리닝까지 {uni['days_until_next_rescreen']}거래일 남음",
             flush=True)

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=as_of_str, use_cache=True)
    regime_df = dt.classify_regime(us500, confirm_days=5)
    current_regime = regime_df["trend_label"].loc[:as_of].iloc[-1]
    print(f"현재 레짐(as_of={as_of_str}): {current_regime}", flush=True)

    rows = []
    for name in TOP5:
        cap, rot_label = configs[(name, "US")]
        rr = UPDATED_RR[name]
        atr_mult = tour.SURVIVOR_PARAMS[name][1]
        rr_note = ("§68 종합결론 반영: canonical RR=3 대신 RR=2 적용(월간스크리닝 하 점수 우위)"
                  if name == "S13_nr7_breakout" else "canonical RR 유지")
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            for sym, df in universe_today.items():
                sig = fn(df)
                if as_of not in sig.index:
                    continue
                last = sig.loc[as_of]
                fresh_signal_today = last.get("entry", 0) == 1
                # 버그 수정(2026-08-18, 사용자 지적 "기존에 추천받았던 net,
                # hpe, acn은 어떻게 된거야?"): 원래는 오늘 새 진입신호(entry==1)가
                # 있을 때만 find_open_position을 확인했다 — 그러면 이미 보유
                # 중인 포지션(예: HPE가 8/12~13에 진입해 아직 스탑/목표가에
                # 안 닿았지만 8/17엔 새 돌파신호가 안 뜬 경우)이 오늘 목록에서
                # 통째로 빠져버려, 실제로는 열려있는(수익 중인) 포지션이 마치
                # 청산된 것처럼 보이는 오류가 있었다. find_open_position은
                # 오늘 신호 여부와 무관하게 항상 확인하고, 오늘 신규신호가
                # 있거나 보유 중인 포지션이 있으면(둘 중 하나라도) 표시한다.
                open_pos = find_open_position(df, sig, as_of, rr, False)
                if not fresh_signal_today and open_pos is None:
                    continue
                close_px = df.loc[as_of, "close"]

                if open_pos is not None:
                    basis_px = open_pos["entry_price"]
                    stop_px = open_pos["stop_price"]
                    target_px = open_pos["target_price"]
                else:
                    basis_px = close_px
                    stop_px = last.get("stop_price", float("nan"))
                    stop_dist0 = basis_px - stop_px if pd.notna(stop_px) else float("nan")
                    target_px = basis_px + rr * stop_dist0 if pd.notna(stop_dist0) else float("nan")

                stop_dist = basis_px - stop_px if pd.notna(stop_px) else float("nan")
                stop_pct = stop_dist / basis_px if pd.notna(stop_dist) and basis_px else float("nan")

                risk_dollars = INITIAL_CAPITAL * RISK_PCT
                shares = int(min(risk_dollars / stop_dist, INITIAL_CAPITAL / basis_px)) if pd.notna(stop_dist) and stop_dist > 0 else 0
                capital_committed = shares * basis_px
                actual_risk_dollars = shares * stop_dist if pd.notna(stop_dist) else float("nan")

                tercile = sym_to_tercile.get(sym)
                caveats = caveats_for(name, current_regime, tercile)

                entry_date = open_pos["entry_date"] if open_pos is not None else as_of

                rows.append({
                    "strategy": name, "symbol": sym, "signal_date": as_of_str,
                    "close": float(close_px), "entry_price": float(basis_px),
                    "stop_price": float(stop_px) if pd.notna(stop_px) else None,
                    "stop_pct": float(stop_pct) if pd.notna(stop_pct) else None,
                    "target_price": float(target_px) if pd.notna(target_px) else None,
                    "rr": rr, "rr_note": rr_note, "capacity": cap, "rotation": rot_label,
                    "example_shares": shares, "example_capital_committed_usd": float(capital_committed),
                    "example_risk_usd": float(actual_risk_dollars) if pd.notna(actual_risk_dollars) else None,
                    "is_fresh_entry": open_pos is None,
                    "open_since": open_pos["entry_date"].strftime("%Y-%m-%d") if open_pos is not None else None,
                    "entry_date": entry_date.strftime("%Y-%m-%d"),
                    "current_regime": current_regime, "mktcap_tercile": tercile,
                    "caveats": caveats,
                })
        strat_rows = [r for r in rows if r["strategy"] == name]
        n_fresh = sum(1 for r in strat_rows if r["is_fresh_entry"])
        print(f"{name}(RR={rr}): 신호 {len(strat_rows)}건(신규 {n_fresh}/보유연장 {len(strat_rows)-n_fresh}) "
             f"capacity={cap} {rot_label}", flush=True)

    # 사용자 지적(2026-08-18) "capacity를 보통 5~15로 제한했잖아. 우선순위가
    # 있지 않았어?" — 맞다, 있다: 백테스트 엔진(capacity_grid_lib.simulate)은
    # 전략마다 정해진 rotation 규칙으로 동시보유 슬롯이 다 찼을 때 무엇을
    # 내보낼지 정한다. 지금까지의 목록은 이 우선순위를 전혀 반영 안 하고
    # capacity를 초과하는 신호까지 전부 나열만 했다 — 그래서 각 행에 그
    # 전략의 실제 rotation 규칙으로 우선순위를 매겨 상위 capacity개만
    # "지금 실제로 보유 가능"임을 표시한다. (참고: 이건 스냅샷 기준 근사다 —
    # 실제 시뮬레이션은 하루에 최대 1건만 교체하며 매일 누적되므로, 오늘
    # 하루치 우선순위가 실제 포트폴리오 진화와 100% 같지는 않다. 그래도
    # "지금 이 순간 5~15개 중 뭘 우선해야 하는가"에는 정확한 답을 준다.)
    prioritize_rows(rows, mc_panel, as_of)

    # 사용자 지시(2026-08-18) "전체 합쳐서 총 5종목 보유하려고 하는데" -> 이후
    # 같은 날 "피보나치 추천종목은 모두 넣어줘" — FINAL_PICK_LIMIT(§73 주석 참고)에
    # 따라 전략별 최종 채택 수를 정한다: S17은 within_capacity 전체, 나머지는 1위만.
    for r in rows:
        limit = FINAL_PICK_LIMIT[r["strategy"]]
        r["is_final_pick"] = r["within_capacity"] if limit is None else r["priority_rank"] <= limit

    final_pick_rows = [r for r in rows if r["is_final_pick"]]
    n_final = len(final_pick_rows)
    # 종목당 투입금액 상한 = 총자본 / 최종 채택 종목 수(가변 — S17이 모두 채택되면
    # 늘어남). 리스크금액은 종목 수와 무관하게 총자본 기준 1%로 고정(N=R/s 원칙).
    slot_capital = INITIAL_CAPITAL / n_final if n_final > 0 else INITIAL_CAPITAL
    risk_dollars_g = INITIAL_CAPITAL * RISK_PCT
    for r in final_pick_rows:
        stop_dist_g = (r["entry_price"] - r["stop_price"]) if r["stop_price"] is not None else None
        if stop_dist_g is not None and stop_dist_g > 0:
            g_shares = int(min(risk_dollars_g / stop_dist_g, slot_capital / r["entry_price"]))
        else:
            g_shares = 0
        r["global_shares"] = g_shares
        r["global_capital_committed_usd"] = g_shares * r["entry_price"]
        r["global_risk_usd"] = g_shares * stop_dist_g if stop_dist_g is not None else None

    global_portfolio = []
    for name in TOP5:
        picks = sorted((r for r in final_pick_rows if r["strategy"] == name), key=lambda r: r["priority_rank"])
        if not picks:
            global_portfolio.append({
                "strategy": name, "has_signal": False, "symbol": None,
                "note": "오늘 이 전략의 신호(신규진입/보유연장) 없음 — 이 슬롯은 비움",
            })
            continue
        for pick in picks:
            # 계좌 규모(원금 500만원)x리스크1%=~3.6만원 리스크예산을 스탑폭(달러)이
            # 넘어서면 N=R/s가 1주 미만으로 내림돼 0주가 나올 수 있다 — 이건 버그가
            # 아니라 "이 계좌 규모로는 이 종목을 리스크 규칙대로 살 수 없다"는 실제
            # 신호이므로 숨기지 않고 그대로 노출한다(사용자가 계좌를 키우거나 리스크%를
            # 조정할지 판단할 근거).
            sizing_warning = (
                "현재 계좌 규모(원금 500만원)와 리스크 1% 규칙으로는 이 종목을 리스크 "
                "사이징대로 매수할 수 없음(스탑폭이 넓어 1주당 손실액이 리스크 예산을 "
                "초과) — 계좌를 키우거나 리스크%를 높이지 않는 한 이 슬롯은 매수 보류."
            ) if pick["global_shares"] == 0 else None
            global_portfolio.append({
                "strategy": name, "has_signal": True, "symbol": pick["symbol"],
                "priority_rank": pick["priority_rank"], "n_picks_this_strategy": len(picks),
                "is_fresh_entry": pick["is_fresh_entry"], "open_since": pick["open_since"],
                "close": pick["close"], "entry_price": pick["entry_price"], "stop_price": pick["stop_price"],
                "stop_pct": pick["stop_pct"], "target_price": pick["target_price"],
                "rr": pick["rr"], "shares": pick["global_shares"],
                "capital_committed_usd": pick["global_capital_committed_usd"],
                "risk_usd": pick["global_risk_usd"],
                "current_regime": pick["current_regime"], "mktcap_tercile": pick["mktcap_tercile"],
                "caveats": pick["caveats"], "priority_metric_label": pick["priority_metric_label"],
                "sizing_warning": sizing_warning,
            })

    priority_label_by_strategy = {r["strategy"]: r.get("priority_metric_label", "") for r in rows}
    rules = []
    for name in TOP5:
        cap, rot_label = configs[(name, "US")]
        rules.append({
            "strategy": name, "rr": UPDATED_RR[name],
            "rr_note": ("canonical RR=3 -> RR=2로 갱신(§68)" if name == "S13_nr7_breakout" else "canonical 유지"),
            "capacity": cap, "rotation": rot_label,
            "rescreen_cadence_days": RESCREEN_CADENCE_DAYS,
            "condition": PLAIN_RULE[name]["condition"], "stop_rule": PLAIN_RULE[name]["stop_rule"],
            "priority_metric_label": priority_label_by_strategy.get(name, ""),
        })

    out = {
        "as_of": as_of_str, "generated_at": today, "current_regime": current_regime,
        "rescreen_cadence_days": RESCREEN_CADENCE_DAYS,
        "screening_status": "rescreened" if uni["rescreened"] else "reused",
        "screen_date": uni["screen_date"], "days_since_screen": uni["days_since_screen"],
        "days_until_next_rescreen": uni["days_until_next_rescreen"],
        "note": "이 스크립트는 매일 실행해도 안전함 — 유니버스 재스크리닝(40종목 재선정)은 "
                f"저장된 상태({UNIVERSE_STATE_PATH})를 확인해 마지막 재스크리닝으로부터 "
                f"{RESCREEN_CADENCE_DAYS}거래일이 지났을 때만 자동으로 실행되고, 그 전에는 "
                "저장된 유니버스를 그대로 재사용하면서 신호(entry 조건 충족 여부)만 매일 새로 "
                "계산함 — §68이 검증한 '월간 재스크리닝, 그 사이엔 유니버스 고정' 방식 그대로. "
                "screening_status가 'reused'면 위 규칙대로 정상 동작 중인 것이고, 'rescreened'면 "
                "이번 실행에서 유니버스가 갱신된 것(40종목이 바뀌었을 수 있음). "
                "신호는 as_of 종가 기준, 체결은 다음 거래일 시가 원칙(룩어헤드 금지). "
                "S13은 §68 종합결론에 따라 RR을 canonical 3.0 대신 2.0으로 적용(다른 4개는 canonical 유지). "
                "is_fresh_entry=false(open_since 있음)는 최초 신호일 기준값을 그대로 유지(신규 매수가 아니라 계속 보유). "
                "example_shares 등은 원금 500만원, 리스크 1% 규칙, 이 포지션 하나만 새로 연다는 가정의 예시. "
                "실전 포트폴리오 배분: 전략별 capacity(5~15)를 합치면 45종목이라 한 계좌로 비현실적이고, "
                "교차전략 rotation 지표는 단위가 달라 백테스트로 검증된 비교기준이 없으므로, 기본적으로 "
                "전략당 1위 후보만 채택한다 — 단 S17(피보나치 되돌림 반등)은 §68 항목7에서 5개 전략 중 "
                "최고 연환산(+25.8%, 레짐 무관)으로 검증됐고 사용자 지시(2026-08-18)에 따라 그 전략의 "
                "capacity 이내 '추천종목'(우선순위표 초록 배지) 전체를 채택한다. 신호 없는 전략은 슬롯을 "
                "비움(다른 전략에 재배정 안 함). global_shares/global_capital_committed_usd는 종목당 "
                "투입금액을 (총자본 / 오늘 최종 채택 종목 수)로 상한 둔 사이징 — 채택 종목 수가 매일 달라질 "
                "수 있으므로 슬롯 자본도 그에 따라 가변.",
        "final_pick_limit_note": "A1/S8/S13/S3=priority_rank 1위만, S17=within_capacity 전체(capacity 이내 전부)",
        "n_final_picks": n_final,
        "global_portfolio": global_portfolio,
        "rules": rules,
        "rows": rows,
    }
    Path("artifact_build_top5/top5_live_signals.json").write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\n총 {len(rows)}건 저장 -> artifact_build_top5/top5_live_signals.json", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
