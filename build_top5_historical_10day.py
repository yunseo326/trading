"""
build_top5_historical_10day.py — 2026-08-20, 사용자 지시 "최근 과거 10일
기준으로 각각 하루마다 종목을 추천해줘. 마찬가지로 피보나치는 하루에 모두
포함해줘. 이탈하는게 있다면 언제 이탈했는지도 알려줘".

build_top5_live_playbook.py의 "오늘 시점" 로직을 최근 10거래일 각각에 대해
반복 실행한다(룩어헤드 없음 — find_open_position/전략 신호는 그 시점까지의
데이터만 인과적으로 사용). 유니버스는 top5_universe_state.json에 저장된 현재
고정 유니버스(2026-08-17 재스크리닝, 40종목)를 10일 구간 전체에 소급 적용한다
— §68이 검증한 "재스크리닝 주기(21거래일)보다 짧은 구간에서는 유니버스가
고정" 원칙과 일치하고, 이 시스템 자체가 2026-08-17에 처음 가동돼(최초
재스크리닝) 그 이전 시점의 "실제 라이브 유니버스"는 애초에 존재하지 않으므로
불가피한 근사다(이 스크립트/출력에 명시).

각 날짜의 전략별 "실전 채택"(FINAL_PICK_LIMIT: A1/S8/S13/S3=1위만,
S17=within_capacity 전체) 목록을 비교해, 하루 전날엔 채택됐다가 다음날
빠진 종목(이탈)을 찾아 원인을 구분한다:
  - "포지션 종료": 그 전략의 신호 자체가 사라짐(스탑/목표가 도달로 청산) —
    이탈 전날의 실제 저가/고가를 스탑/목표가와 대조해 원인 표시.
  - "우선순위 이탈": 신호(포지션)는 여전히 열려있지만 그 전략의 실전 배분
    순위(priority_rank)에서 밀려 채택 목록에서만 빠짐(S17처럼 capacity>1인
    전략에서만 발생 가능).

산출물: artifact_build_top5/top5_historical_10day.json + stdout 요약.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import data as dt
import strategies as strat
import tournament as tour
from build_todays_recommendations import find_open_position
from build_top5_live_playbook import (
    TOP5, UPDATED_RR, FINAL_PICK_LIMIT, PLAIN_RULE,
    KRW_PER_USD, INITIAL_CAPITAL, RISK_PCT,
    caveats_for, prioritize_rows, winning_configs,
)
from build_top5_regime_tercile_breakdown import TIERS

N_DAYS = 10
UNIVERSE_STATE_PATH = Path("top5_universe_state.json")


def compute_day_rows(as_of, universe_today, configs, regime_df, mc_panel, sym_to_tercile):
    current_regime = regime_df["trend_label"].loc[:as_of].iloc[-1]
    rows = []
    for name in TOP5:
        cap, rot_label = configs[(name, "US")]
        rr = UPDATED_RR[name]
        atr_mult = tour.SURVIVOR_PARAMS[name][1]
        fn = strat.SINGLE_NAME[name]
        with strat.stop_width_override(atr_mult=atr_mult):
            for sym, df in universe_today.items():
                sig = fn(df)
                if as_of not in sig.index:
                    continue
                last = sig.loc[as_of]
                fresh_signal_today = last.get("entry", 0) == 1
                open_pos = find_open_position(df, sig, as_of, rr, False)
                if not fresh_signal_today and open_pos is None:
                    continue
                close_px = df.loc[as_of, "close"]

                if open_pos is not None:
                    basis_px, stop_px, target_px = (
                        open_pos["entry_price"], open_pos["stop_price"], open_pos["target_price"])
                else:
                    basis_px = close_px
                    stop_px = last.get("stop_price", float("nan"))
                    stop_dist0 = basis_px - stop_px if pd.notna(stop_px) else float("nan")
                    target_px = basis_px + rr * stop_dist0 if pd.notna(stop_dist0) else float("nan")

                stop_dist = basis_px - stop_px if pd.notna(stop_px) else float("nan")
                stop_pct = stop_dist / basis_px if pd.notna(stop_dist) and basis_px else float("nan")
                tercile = sym_to_tercile.get(sym)
                caveats = caveats_for(name, current_regime, tercile)
                entry_date = open_pos["entry_date"] if open_pos is not None else as_of

                rows.append({
                    "strategy": name, "symbol": sym,
                    "close": float(close_px), "entry_price": float(basis_px),
                    "stop_price": float(stop_px) if pd.notna(stop_px) else None,
                    "stop_pct": float(stop_pct) if pd.notna(stop_pct) else None,
                    "target_price": float(target_px) if pd.notna(target_px) else None,
                    "rr": rr, "capacity": cap, "rotation": rot_label,
                    "is_fresh_entry": open_pos is None,
                    "open_since": open_pos["entry_date"].strftime("%Y-%m-%d") if open_pos is not None else None,
                    "entry_date": entry_date.strftime("%Y-%m-%d"),
                    "current_regime": current_regime, "mktcap_tercile": tercile,
                    "caveats": caveats,
                })
    prioritize_rows(rows, mc_panel, as_of)
    for r in rows:
        limit = FINAL_PICK_LIMIT[r["strategy"]]
        r["is_final_pick"] = r["within_capacity"] if limit is None else r["priority_rank"] <= limit
    return rows


def main():
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    configs = winning_configs()
    mc_panel = pd.read_pickle("new_strategies_market_cap_panel.pkl")
    avg_mc = mc_panel.mean(axis=0, skipna=True).dropna()
    sym_to_tercile = pd.qcut(avg_mc, 3, labels=TIERS).to_dict()

    state = json.loads(UNIVERSE_STATE_PATH.read_text())
    symbols, screen_date = state["symbols"], state["screen_date"]
    universe_today = dt.fetch_universe(symbols, "2006-09-01", today, use_cache=True)

    us500 = dt.fetch_ohlcv("US500", start="2007-01-01", end=today, use_cache=True)
    regime_df = dt.classify_regime(us500, confirm_days=5)
    as_of_days = list(us500.index[-N_DAYS:])

    print(f"유니버스: {screen_date} 재스크리닝 고정({len(symbols)}종목), "
         f"이 유니버스를 최근 {N_DAYS}거래일({as_of_days[0].date()}~{as_of_days[-1].date()}) 전체에 소급 적용", flush=True)
    n_before = sum(1 for d in as_of_days if d.strftime("%Y-%m-%d") < screen_date)
    if n_before:
        print(f"주의: {n_before}일은 실제 재스크리닝일({screen_date}) 이전 — 이 시스템이 그때 아직 "
             f"가동 전이었으므로 '실제 라이브 유니버스'가 존재하지 않아, 현재 유니버스를 소급 근사로 사용함", flush=True)

    daily = {}
    for as_of in as_of_days:
        rows = compute_day_rows(as_of, universe_today, configs, regime_df, mc_panel, sym_to_tercile)
        daily[as_of.strftime("%Y-%m-%d")] = rows
        n_final = sum(1 for r in rows if r["is_final_pick"])
        print(f"{as_of.date()}: 신호 {len(rows)}건, 실전채택 {n_final}건", flush=True)

    dates = sorted(daily.keys())

    # 이탈(dropout) 탐지: 연속된 두 날짜 사이, 전략별 실전채택 목록 대조.
    transitions = []
    for i in range(1, len(dates)):
        d0, d1 = dates[i - 1], dates[i]
        rows0, rows1 = daily[d0], daily[d1]
        for name in TOP5:
            picks0 = {r["symbol"] for r in rows0 if r["strategy"] == name and r["is_final_pick"]}
            picks1 = {r["symbol"] for r in rows1 if r["strategy"] == name and r["is_final_pick"]}
            all_syms1 = {r["symbol"] for r in rows1 if r["strategy"] == name}
            new_entries = picks1 - picks0
            dropouts = picks0 - picks1
            for sym in sorted(dropouts):
                r0 = next(r for r in rows0 if r["strategy"] == name and r["symbol"] == sym)
                if sym in all_syms1:
                    reason, detail = "우선순위 이탈", "포지션(신호)은 유지되나 이 전략의 실전 배분 순위에서 밀려 채택 목록에서만 빠짐"
                    data_anomaly = None
                else:
                    df = universe_today[sym]
                    data_anomaly = None
                    if pd.Timestamp(d1) not in df.index:
                        # 데이터 이상 탐지(2026-08-20, 사용자 지시 "이탈하는게 있다면
                        # 언제 이탈했는지도 알려줘" 대응 중 발견): 유니버스 캘린더(US500
                        # 기준)엔 이 날짜가 거래일인데 이 심볼 개별 데이터엔 그 날짜
                        # 바(bar) 자체가 없는 경우 — 실제 청산이 아니라 그 심볼만의
                        # 데이터 결측(개별 휴장/캐시 결함 등)일 가능성이 높다.
                        reason, detail = "신호 소멸(원인 확인 필요)", f"{d1} 이 심볼의 가격 데이터 자체가 없음(유니버스 캘린더엔 거래일)"
                        data_anomaly = f"{d1} 데이터 결측 — 진짜 청산이 아니라 이 심볼만의 데이터 공백일 수 있음(직접 확인 권장)"
                    else:
                        bar0 = df.loc[pd.Timestamp(d0)]
                        stop_px, target_px = r0["stop_price"], r0["target_price"]
                        if stop_px is not None and bar0["low"] <= stop_px:
                            reason, detail = "포지션 종료(스탑 히트)", f"{d0} 저가 {bar0['low']:.2f} <= 스탑가 {stop_px:.2f}"
                        elif target_px is not None and bar0["high"] >= target_px:
                            reason, detail = "포지션 종료(목표가 도달)", f"{d0} 고가 {bar0['high']:.2f} >= 목표가 {target_px:.2f}"
                        else:
                            reason, detail = "포지션 종료(원인 불명확)", "스탑/목표가 모두 미도달 — 청산조건 재확인 필요"

                        # 하루만에 종가 대비 저가가 반토막나는 등(무조정 액면분할 의심)
                        # 급격한 가격 변동이 있으면 "진짜 손절"이 아닐 수 있다고 표시.
                        prior_idx = df.index[df.index < pd.Timestamp(d0)]
                        if len(prior_idx):
                            prev_close = df.loc[prior_idx[-1], "close"]
                            drop_ratio = bar0["low"] / prev_close if prev_close else 1.0
                            if drop_ratio < 0.6 or drop_ratio > 1.6:
                                data_anomaly = (f"전일({prior_idx[-1].date()}) 종가 {prev_close:.2f} 대비 하루 만에 "
                                    f"{(drop_ratio-1)*100:+.0f}% 변동 — 무조정 액면분할 등 데이터 이상 의심, 실제 손절이 "
                                    "아닐 수 있음(직접 확인 권장)")
                transitions.append({
                    "strategy": name, "symbol": sym, "exit_detected_on": d1,
                    "exit_actual_date": d0, "reason": reason, "detail": detail,
                    "data_anomaly": data_anomaly,
                })
            for sym in sorted(new_entries):
                transitions.append({
                    "strategy": name, "symbol": sym, "entry_detected_on": d1, "event": "신규 실전채택",
                })

    # 아티팩트 임베드용 경량화 — 전체 신호(하루 100~140건 x 10일)까지 다 실을 필요는
    # 없고, 표시에 실제로 쓰는 건 "그날의 실전채택" 행뿐이라 그것만 남긴다(용량/파싱
    # 비용 절감, stdout에는 이미 전체 건수를 출력했으므로 원본은 그쪽 로그로 남음).
    KEEP_FIELDS = ["strategy", "symbol", "is_fresh_entry", "open_since", "priority_rank",
                  "entry_price", "stop_price", "stop_pct", "target_price", "rr",
                  "current_regime", "mktcap_tercile", "caveats"]
    daily_final_only = {
        d: [{k: r[k] for k in KEEP_FIELDS} for r in rows if r["is_final_pick"]]
        for d, rows in daily.items()
    }

    out = {
        "as_of_days": dates, "universe_screen_date": screen_date, "universe_symbols": symbols,
        "n_days_before_screen": n_before,
        "note": "유니버스는 top5_universe_state.json의 현재 고정 유니버스를 10일 전체에 소급 적용(근사) — "
                "재스크리닝일 이전 구간은 이 시스템이 아직 가동 전이었으므로 '실제 라이브 유니버스'가 없어 불가피한 근사. "
                "daily의 각 항목은 그날의 실전 채택 종목만(A1/S8/S13/S3=1위, S17=within_capacity 전체) — "
                "capacity 이내지만 채택 안 된 대기 신호는 제외(용량 절감, 전체는 실행 로그 참고). "
                "transitions는 연속된 두 거래일 사이 전략별 실전채택 목록 대조 결과 — reason이 있으면 실제 "
                "이탈(포지션 종료 또는 우선순위 이탈), event가 있으면 신규 실전채택.",
        "daily": daily_final_only,
        "transitions": transitions,
    }
    Path("artifact_build_top5/top5_historical_10day.json").write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("\nDONE -> artifact_build_top5/top5_historical_10day.json", flush=True)


if __name__ == "__main__":
    main()
