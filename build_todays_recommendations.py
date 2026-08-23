"""
build_todays_recommendations.py — 2026-08-13, 사용자 지시 "상위 4개 전략의
종목 스크리닝을 현재 기준으로 진행해줘"(§57 top10 갱신 후속 — top10 1~4위가
A1/S8/S13/S17b로 바뀌어서 재실행).

상위 4개 전략(A1, S8, S13, S17b)을 오늘 시점까지의 데이터로 재스크리닝한
현재 유니버스에 그대로 적용해, 가장 최근 거래일 종가 기준으로 진입신호가 켜진
종목을 뽑는다. CLAUDE.md 룩어헤드 금지 규칙(신호는 t종가, 체결은 t+1시가)에
따라 여기 나온 종목은 "다음 거래일 시가에 매수"가 원칙이다.

S17b는 균일 RR 목표가 대신 §53에서 만든 맞춤청산(exit_signal: 스윙고점 재도전
익절 / 61.8%선 이탈 즉시청산)을 쓰므로, target_price를 rr배수로 계산하지 않고
그 시점의 실제 스윙고점/61.8%선을 그대로 노출한다(exit_type="dynamic").

동시보유 capacity는 참고 정보로만 표시(무보유 가정, §11 기존 로직과 동일).

산출물: artifact_build_all/todays_recommendations.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import data as dt
import strategies as strat
import tournament as tour

TOP4 = ["A1_volatility_breakout", "S8_lw_volatility_breakout", "S13_nr7_breakout",
       "S17b_fibonacci_bounce_custom_exit"]

# S17b는 §53에서 신규 추가돼 all_strategies_summary.csv(원본 배치 CSV)에는
# 없고 unified_krw5m.json/unified_summary.json에만 있음(merge_reversion_exp_into_ranking.py)
# — 그 3개는 하드코딩(§57 top10_guide.json에서 그대로 가져온 값).
HARDCODED_CONFIG = {
    "S17b_fibonacci_bounce_custom_exit": (15, "시가총액(큰 종목 방출)"),
}


def winning_configs():
    summ = pd.read_csv("all_strategies_summary.csv")
    vmap = {(r.strategy, r.market): r.verdict for r in summ.itertuples()}
    krw = pd.read_json("artifact_build_all/unified_krw5m.json")
    krw["verdict"] = krw.apply(lambda r: vmap.get((r.strategy, r.market)), axis=1)
    surv = krw[krw["verdict"].astype(str).str.startswith("생존", na=False)].copy()
    surv["score"] = surv.cagr / surv.mdd.abs().clip(lower=0.01)
    best = surv.loc[surv.groupby(["strategy", "market"])["score"].idxmax()]
    out = {(r.strategy, r.market): (int(r.capacity), r.rotation) for r in best.itertuples()}
    for name, cfg in HARDCODED_CONFIG.items():
        out[(name, "US")] = cfg
    return out


KRW_PER_USD = 1_380.0
INITIAL_CAPITAL = 5_000_000.0 / KRW_PER_USD
RISK_PCT = 0.01
SWING_LOOKBACK, FIB_HIGH = 50, 0.618
LOOKBACK_DAYS = 90  # "이미 보유 중인지" 판정용 과거 조회 범위


def find_open_position(df: pd.DataFrame, sig: pd.DataFrame, as_of: pd.Timestamp, rr, is_dynamic_exit) -> dict | None:
    """사용자 지적(2026-08-13) — "HPE가 오늘도 신호가 왔지만 8/10에도 왔다.
    최초 신호일부터 유지하는 게 맞지 않냐" 대응. 실제 engine.py의 backtest_
    portfolio/single_name은 이미 "포지션이 열려있는 동안 재진입 신호 무시"
    로 정확히 처리하지만(flat_before_today 체크), 이 "오늘의 추천" 스크립트는
    매번 무보유 가정으로 계산해서 같은 종목을 반복 추천하는 문제가 있었다.

    as_of 이전 가장 최근 entry=1 신호를 찾아, 그 시점 이후 지금까지 스탑/목표가/
    청산조건에 한 번도 안 닿았으면(아직 안 팔렸으면) 그 포지션의 **원래(1차 신호
    기준) 진입가/스탑가/목표가**를 반환한다 — 사용자 후속 지적(2026-08-13,
    "보유연장 기준대상이면 1차신호 기준으로 한거야?") 대응: 오늘 종가로 다시
    계산한 값이 아니라 실제로 그 포지션을 열 때 확정됐던 값을 그대로 보여줘야
    한다. None이면 최근 90일 내 아직 안 청산된 이전 진입이 없다는 뜻(=오늘이
    정말 신규 진입 신호)."""
    idx = df.index
    pos_asof = idx.get_loc(as_of)
    entry_col = sig["entry"]
    has_exit_signal = "exit_signal" in sig.columns
    for j in range(pos_asof - 1, max(pos_asof - LOOKBACK_DAYS, -1), -1):
        if entry_col.iloc[j] != 1:
            continue
        stop_level = sig["stop_price"].iloc[j]
        if pd.isna(stop_level):
            continue
        entry_price = df["close"].iloc[j]  # 근사(실제 체결은 j+1 시가, project convention)
        stop_dist = entry_price - stop_level
        target_level = None if is_dynamic_exit else entry_price + rr * stop_dist
        closed = False
        for k in range(j + 1, pos_asof):
            bar = df.iloc[k]
            if bar["low"] <= stop_level:
                closed = True
                break
            if (not is_dynamic_exit) and target_level is not None and bar["high"] >= target_level:
                closed = True
                break
            if is_dynamic_exit and has_exit_signal and k >= 1 and bool(sig["exit_signal"].iloc[k - 1]):
                closed = True
                break
        if closed:
            return None
        result = {"entry_date": idx[j], "entry_price": float(entry_price), "stop_price": float(stop_level)}
        if is_dynamic_exit:
            swing_high = df["high"].rolling(SWING_LOOKBACK).max().iloc[j]
            swing_low = df["low"].rolling(SWING_LOOKBACK).min().iloc[j]
            level_618 = swing_high - FIB_HIGH * (swing_high - swing_low)
            result["target_price"] = float(swing_high)
            result["level_618"] = float(level_618)
        else:
            result["target_price"] = float(target_level)
        return result
    return None


def main():
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    configs = winning_configs()

    pools = tour.build_candidate_pool()
    candidate_data = dt.fetch_universe(pools["US"], "2006-09-01", today, use_cache=True)
    as_of = max(df.index.max() for df in candidate_data.values() if len(df))
    as_of_str = as_of.strftime("%Y-%m-%d")
    print(f"요청일 {today}, 실제 데이터 최신 거래일 {as_of_str}, 후보 {len(candidate_data)}종목", flush=True)

    ranked = dt.screen_surge_universe(
        None, "US", start="2006-09-01", end=as_of_str,
        lookback=tour.SCREEN_LOOKBACK, top_n=tour.TOP_N["US"],
        min_avg_dollar_vol=tour.MIN_DOLLAR_VOL["US"], universe=candidate_data)
    universe_today = {s: candidate_data[s] for s in ranked.index}
    print(f"오늘 스크리닝 top-{tour.TOP_N['US']} 확보", flush=True)

    rows = []
    for name in TOP4:
        cap, rot_label = configs[(name, "US")]
        is_dynamic_exit = name == "S17b_fibonacci_bounce_custom_exit"
        rr, atr_mult = (None, None) if is_dynamic_exit else tour.SURVIVOR_PARAMS[name]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            for sym, df in universe_today.items():
                sig = fn(df)
                if as_of not in sig.index:
                    continue
                last = sig.loc[as_of]
                if last.get("entry", 0) != 1:
                    continue
                open_pos = find_open_position(df, sig, as_of, rr, is_dynamic_exit)
                close_px = df.loc[as_of, "close"]  # 오늘 현재가(참고용, 아래 계산 기준과는 별개)

                # 사용자 지적(2026-08-13) — "보유연장 기준대상이면 1차신호
                # 기준으로 한거야?": 기존보유연장(open_pos 있음)이면 그 포지션이
                # 실제로 열렸던 1차 신호일의 진입가/스탑가/목표가를 그대로 쓴다
                # — 오늘 종가로 다시 계산하지 않는다. 신규진입(open_pos=None)만
                # 오늘 신호를 기준으로 계산.
                if open_pos is not None:
                    basis_px = open_pos["entry_price"]
                    stop_px = open_pos["stop_price"]
                    target_px = open_pos["target_price"]
                else:
                    basis_px = close_px
                    stop_px = last.get("stop_price", float("nan"))
                    target_px = None  # 아래에서 계산

                stop_dist = basis_px - stop_px if pd.notna(stop_px) else float("nan")
                stop_pct = stop_dist / basis_px if pd.notna(stop_dist) and basis_px else float("nan")

                if is_dynamic_exit:
                    if open_pos is not None:
                        level_618 = open_pos["level_618"]
                    else:
                        swing_high = df["high"].rolling(SWING_LOOKBACK).max().loc[as_of]
                        swing_low = df["low"].rolling(SWING_LOOKBACK).min().loc[as_of]
                        level_618 = swing_high - FIB_HIGH * (swing_high - swing_low)
                        target_px = float(swing_high)
                    exit_note = f"동적청산: 스윙고점(${target_px:.2f}) 재도전 시 익절, 61.8%선(${level_618:.2f}) 이탈 시 즉시청산"
                else:
                    if target_px is None:
                        target_px = basis_px + rr * stop_dist if pd.notna(stop_dist) else float("nan")
                    exit_note = f"고정 손익비 1:{rr:.1f}"

                # 예시 사이징도 "그 포지션을 열 때(1차 신호일) 얼마를 샀을지" 기준
                # — 기존보유연장이면 오늘 얼마를 더 살지가 아니라 이미 산 걸 그대로 표시.
                risk_dollars = INITIAL_CAPITAL * RISK_PCT
                shares = int(min(risk_dollars / stop_dist, INITIAL_CAPITAL / basis_px)) if pd.notna(stop_dist) and stop_dist > 0 else 0
                capital_committed = shares * basis_px
                actual_risk_dollars = shares * stop_dist if pd.notna(stop_dist) else float("nan")
                rows.append({
                    "strategy": name, "symbol": sym, "signal_date": as_of_str,
                    "close": float(close_px), "entry_price": float(basis_px),
                    "stop_price": float(stop_px) if pd.notna(stop_px) else None,
                    "stop_pct": float(stop_pct) if pd.notna(stop_pct) else None,
                    "target_price": float(target_px) if pd.notna(target_px) else None,
                    "exit_note": exit_note,
                    "rr": rr, "capacity": cap, "rotation": rot_label,
                    "example_shares": shares, "example_capital_committed_usd": float(capital_committed),
                    "example_risk_usd": float(actual_risk_dollars) if pd.notna(actual_risk_dollars) else None,
                    "is_fresh_entry": open_pos is None,
                    "open_since": open_pos["entry_date"].strftime("%Y-%m-%d") if open_pos is not None else None,
                })
        strat_rows = [r for r in rows if r["strategy"] == name]
        n_fresh = sum(1 for r in strat_rows if r["is_fresh_entry"])
        print(f"{name}: 신호 {len(strat_rows)}건 (신규 {n_fresh} / 기존보유연장 {len(strat_rows)-n_fresh}) (capacity={cap}, {rot_label})", flush=True)

    out = {
        "as_of": as_of_str, "generated_at": today,
        "note": "신호는 as_of 종가 기준, 체결은 다음 거래일 시가 원칙(룩어헤드 금지). "
                "capacity는 그 전략의 원금500만원 섹션 우승 조합 기준 최대 동시보유 한도(참고용, 현재 보유 미반영). "
                f"example_shares/example_capital_committed_usd/example_risk_usd는 원금 {INITIAL_CAPITAL:.0f}달러(500만원), "
                f"리스크 {RISK_PCT:.0%} 규칙으로 '이 포지션 하나만 새로 연다면'을 가정한 예시 사이징이다. "
                "S17b는 §53 맞춤청산(exit_signal) 전략이라 target_price가 고정 손익비가 아니라 그 시점의 "
                "스윙고점(동적으로 매일 갱신됨) — exit_note에 상세 설명. "
                "is_fresh_entry=false(open_since에 날짜 있음)는 그 종목이 오늘 처음 신호가 뜬 게 아니라 "
                "open_since일에 이미 진입 신호가 떴고 그 뒤로 스탑/목표가/청산조건에 한 번도 안 닿아 "
                "아직 그 포지션이 열려있을 가능성이 높다는 뜻(사용자 지적, 2026-08-13) — "
                "실제 backtest 엔진은 이 경우 재진입하지 않으므로, 이미 그 종목을 처음 신호일에 샀다면 "
                "오늘은 '매수'가 아니라 '계속 보유'가 맞다. "
                "후속 지적(2026-08-13, '보유연장 기준대상이면 1차신호 기준으로 한거야?'): "
                "is_fresh_entry=false 행의 entry_price/stop_price/target_price/example_shares 등은 "
                "오늘 종가로 다시 계산한 값이 아니라 open_since일(1차 신호일)에 실제로 확정됐던 값을 "
                "그대로 씀 — close만 오늘 현재가(참고용)이고 나머지는 전부 그 포지션이 열릴 때 기준.",
        "rows": rows,
    }
    Path("artifact_build_all/todays_recommendations.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"\n총 {len(rows)}건 저장 -> artifact_build_all/todays_recommendations.json", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
