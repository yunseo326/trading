"""
s25_s26_capacity.py — 2026-08-08, 사용자 지시 재확인:
  "s25,26을 사용해 스크리닝하다보면 하루에 여러종목이 나오는데, 그때 1개를 어떻게
   선택할지. 그리고 1종목 선택 이후에도 종목이 계속 스크리닝될텐데, 그 종목들에
   대해 기존 보유종목과 바꿀지 유지할지 — 바꾼다면 시가총액/손익비/변수의 극단값
   중 어떤 기준으로 할지 백테스트."

`regime_combo_s22_capacity.py`(2026-08-07, 동일한 종류의 "선택기준x교체정책"
질문에 이미 답한 선례)의 프레임(선택=alphabetical/extreme/mktcap, 교체=
none/pnl/... )을 그대로 계승하되, 이번엔 **슬롯이 1개**(사용자의 원래 요청
"하루에 1거래")라 다중슬롯 로테이션 로직(`simulate()`, "가장 나쁜/가장 오래된
보유종목 하나를 교체")을 그대로 재사용할 수 없다 — 슬롯이 1개면 "보유종목 중
가장 나쁜 것"이 항상 그 유일한 보유종목 자신이 되어 교체정책 3개가 전부
"새 신호만 뜨면 무조건 교체"로 퇴화해버린다(직접 확인). 그래서 1슬롯 전용
로직을 새로 짰다 — **교체 여부 자체를 신규후보 vs 보유종목의 기준값 비교로
조건화**한다:
  - none    : 절대 안 바꿈(자연청산까지 보유) — 기존 §12 "하루1거래" baseline
  - mktcap  : 신규후보의 거래대금(시가총액 근사)이 보유종목 진입시점 값보다
              크면 교체
  - pnl     : 보유종목의 "현재" 평가손익(R-multiple, 오늘 종가 기준
              mark-to-market)이 마이너스(손실중)면 교체 — "손절하고 새 신호로
              갈아탄다"는 뜻으로 "손익비" 요청을 해석(RR 자체는 그리드 설정으로
              고정돼 종목마다 다르지 않아 차별화 기준이 될 수 없음 — 대신 그
              시점 실현 손익 상태를 기준으로 삼음, QUESTIONS.md 기록)
  - extreme : 신규후보의 극단값 점수가 보유종목 진입시점 점수보다 크면 교체
              (S25: RSI(14) 위치+MACD 히스토그램/ATR 정규화 합산,
              S26: (30-RSI14)/30 — S21의 (10-RSI2)/10과 동일 패턴)

선택(그날 후보가 여럿이고 슬롯이 비어있을 때 무엇을 담나)은 기존과 동일하게
alphabetical/extreme/mktcap 3개 — 총 3(선택)x4(교체, none 포함) = 12개 시나리오.
캐피털/체결 관례·비용모델은 `regime_combo_s22_capacity.mark_to_market_r`(매도측
슬리피지+수수료+SEC수수료) 그대로 재사용.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import data as dt
import indicators as ind
from regime_combo_s22_capacity import mark_to_market_r, RISK_PCT, INITIAL_CAPITAL

pd.set_option("display.width", 160)

CANONICAL = (0.075, 2.0)


def build_candidates(strategy: str) -> dict[pd.Timestamp, list[dict]]:
    with open("s25_s26_trades.pkl", "rb") as f:
        by_key = pickle.load(f)
    trades = by_key[(strategy, *CANONICAL)]["trades"]

    symbols = sorted({t.symbol for t in trades})
    dfs, rsis, macds, atrs, advs = {}, {}, {}, {}, {}
    for sym in symbols:
        df = dt.fetch_ohlcv(sym, start="2006-09-01", end="2024-12-31")
        dfs[sym] = df
        rsis[sym] = ind.rsi(df, 14)
        macds[sym] = ind.macd(df)
        atrs[sym] = ind.atr(df, 14)
        advs[sym] = ind.dollar_volume_ma(df, period=20)

    candidates_by_day: dict[pd.Timestamp, list[dict]] = {}
    skipped = 0
    for t in trades:
        sym = t.symbol
        df = dfs[sym]
        ed = pd.Timestamp(t.entry_date)
        if ed not in df.index:
            skipped += 1
            continue
        loc = df.index.get_loc(ed)
        sig_i = loc - 1  # signal bar = day before fill (t-signal/t+1-fill convention)
        if sig_i < 0:
            skipped += 1
            continue
        r14 = rsis[sym].iloc[sig_i]
        adv = advs[sym].iloc[sig_i]
        if pd.isna(r14) or pd.isna(adv):
            skipped += 1
            continue
        # 2026-08-08 발견: 신호봉(entry-1) 종가로 계산한 stop_price가 t+1 체결가와
        # 극단적 변동성 구간(예: 2024-08-05 셀오프, 2015-08-24 플래시크래시)에서는
        # 크게 어긋나 스탑거리가 의도한 7.5%가 아니라 0.01~0.2%까지 압축되는 사례가
        # 3건(20,402건 중) 발견됨 — N=R/s 사이징이 그 얇은 거리로 나눠 포지션이
        # 과대해지고 R-multiple이 수백 배로 튐(META 2024-08-05: stop거리 0.01%,
        # R=+588.5). 전체 모집단 평균 E[R]엔 무시할 수준(3/22,871)이지만 이런
        # 소표본 선택정책 비교에선 단독으로 결과를 지배할 수 있어 사전(결과를 보고
        # 정하는 게 아니라 입력 특성만으로) 제외 — QUESTIONS.md 기록.
        stop_dist_pct = (t.entry_price - t.stop_level) / t.entry_price
        if stop_dist_pct < 0.02:
            skipped += 1
            continue
        if strategy == "S25":
            hist = macds[sym]["hist"].iloc[sig_i]
            atr_v = atrs[sym].iloc[sig_i]
            if pd.isna(hist) or pd.isna(atr_v) or atr_v <= 0:
                skipped += 1
                continue
            score = max(0.0, (r14 - 50) / 20) + max(0.0, hist / atr_v)
        else:  # S26
            score = max(0.0, (30 - r14) / 30)
        rec = {
            "symbol": sym, "entry_date": ed, "score": float(score),
            "mktcap_proxy": float(adv),
            "entry_price": t.entry_price, "stop_level": t.stop_level,
            "exit_date_natural": pd.Timestamp(t.exit_date),
            "r_multiple_natural": t.r_multiple,
        }
        candidates_by_day.setdefault(ed, []).append(rec)
    print(f"[{strategy}] 후보 {sum(len(v) for v in candidates_by_day.values())}건 "
         f"(스킵 {skipped}건), 신호일 {len(candidates_by_day)}일")
    return candidates_by_day, dfs


RANK_KEYS = {
    "alphabetical": lambda c: c["symbol"],
    "extreme": lambda c: -c["score"],
    "mktcap": lambda c: -c["mktcap_proxy"],
}


def should_replace(rotation: str, held: dict, best_new: dict, today_close: float) -> bool:
    if rotation == "none":
        return False
    if rotation == "mktcap":
        return best_new["mktcap_proxy"] > held["mktcap_proxy"]
    if rotation == "pnl":
        r_mtm = mark_to_market_r(held["entry_price"], held["stop_level"], today_close)
        return not np.isnan(r_mtm) and r_mtm < 0
    if rotation == "extreme":
        return best_new["score"] > held["score"]
    raise ValueError(rotation)


def simulate_single_slot(candidates_by_day: dict[pd.Timestamp, list[dict]], dfs: dict[str, pd.DataFrame],
                         master_dates: pd.DatetimeIndex, selection: str, rotation: str) -> dict:
    close_cache = {sym: df["close"] for sym, df in dfs.items()}
    capital = INITIAL_CAPITAL
    held: dict | None = None
    trade_log = []

    for date in master_dates:
        if held is not None and held["exit_date_natural"] == date:
            pnl = held["risk_dollars"] * held["r_multiple_natural"]
            capital += pnl
            trade_log.append({"symbol": held["symbol"], "entry_date": held["entry_date"], "exit_date": date,
                              "r_multiple": held["r_multiple_natural"], "exit_reason": "natural"})
            held = None

        cands = candidates_by_day.get(date)
        if not cands:
            continue
        ranked = sorted(cands, key=RANK_KEYS[selection])
        best = next((c for c in ranked if held is None or c["symbol"] != held["symbol"]), None)
        if best is None:
            continue

        if held is None:
            risk_dollars = capital * RISK_PCT
            held = dict(symbol=best["symbol"], entry_date=date, entry_price=best["entry_price"],
                       stop_level=best["stop_level"], exit_date_natural=best["exit_date_natural"],
                       r_multiple_natural=best["r_multiple_natural"], score=best["score"],
                       mktcap_proxy=best["mktcap_proxy"], risk_dollars=risk_dollars)
        else:
            px = close_cache[held["symbol"]].get(date, np.nan)
            if pd.isna(px):
                continue
            if should_replace(rotation, held, best, px):
                r_mtm = mark_to_market_r(held["entry_price"], held["stop_level"], px)
                capital += held["risk_dollars"] * r_mtm
                trade_log.append({"symbol": held["symbol"], "entry_date": held["entry_date"], "exit_date": date,
                                  "r_multiple": r_mtm, "exit_reason": f"rotated_out({rotation})"})
                risk_dollars = capital * RISK_PCT
                held = dict(symbol=best["symbol"], entry_date=date, entry_price=best["entry_price"],
                           stop_level=best["stop_level"], exit_date_natural=best["exit_date_natural"],
                           r_multiple_natural=best["r_multiple_natural"], score=best["score"],
                           mktcap_proxy=best["mktcap_proxy"], risk_dollars=risk_dollars)

    if held is not None:
        pnl = held["risk_dollars"] * held["r_multiple_natural"]
        capital += pnl
        trade_log.append({"symbol": held["symbol"], "entry_date": held["entry_date"],
                          "exit_date": held["exit_date_natural"],
                          "r_multiple": held["r_multiple_natural"], "exit_reason": "natural(end-of-sim)"})

    log_df = pd.DataFrame(trade_log).sort_values("entry_date")
    first, last = log_df["entry_date"].min(), log_df["exit_date"].max()
    years = (last - first).days / 365.25
    cagr = (capital / INITIAL_CAPITAL) ** (1 / years) - 1 if years > 0 else np.nan
    return {
        "n_trades": len(log_df), "years": years, "trades_per_year": len(log_df) / years,
        "avg_r": log_df["r_multiple"].mean(), "win_rate": (log_df["r_multiple"] > 0).mean(),
        "final_capital": capital, "cagr": cagr,
        "n_rotated_out": int(log_df["exit_reason"].str.startswith("rotated_out").sum()),
        "log": log_df,
    }


def main():
    idx = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31")
    master_dates = idx.index

    selections = [("alphabetical", "알파벳순"), ("extreme", "변수극단값"), ("mktcap", "시가총액proxy")]
    rotations = [("none", "교체안함"), ("mktcap", "시가총액기준"), ("pnl", "손익비기준"), ("extreme", "극단값기준")]

    all_rows = []
    for strategy in ["S25", "S26"]:
        candidates_by_day, dfs = build_candidates(strategy)
        for sel_key, sel_label in selections:
            for rot_key, rot_label in rotations:
                r = simulate_single_slot(candidates_by_day, dfs, master_dates, sel_key, rot_key)
                print(f"[{strategy}] 선택={sel_label} x 교체={rot_label}: n={r['n_trades']}, "
                     f"연{r['trades_per_year']:.1f}회, 승률{r['win_rate']:.1%}, "
                     f"평균R{r['avg_r']:+.3f}, CAGR{r['cagr']:+.2%}, 교체{r['n_rotated_out']}건")
                all_rows.append({
                    "strategy": strategy, "selection": sel_label, "rotation": rot_label,
                    "n_trades": r["n_trades"], "trades_per_year": round(r["trades_per_year"], 1),
                    "win_rate": round(r["win_rate"], 3), "avg_r": round(r["avg_r"], 3),
                    "cagr": round(r["cagr"], 4), "final_capital": round(r["final_capital"], 0),
                    "n_rotated_out": r["n_rotated_out"],
                })
                r["log"].to_csv(f"s25_s26_capacity_{strategy}_{sel_key}_{rot_key}.csv", index=False)

    summary = pd.DataFrame(all_rows)
    summary.to_csv("s25_s26_capacity_grid_summary.csv", index=False)
    print("\n=== 전체 12x2 격자 요약 ===")
    print(summary.to_string(index=False))

    print("\n=== 전략별 최고/최저 CAGR ===")
    for strategy, g in summary.groupby("strategy"):
        best = g.loc[g["cagr"].idxmax()]
        worst = g.loc[g["cagr"].idxmin()]
        print(f"{strategy}: 최고 {best['selection']}x{best['rotation']} {best['cagr']:+.2%} | "
             f"최저 {worst['selection']}x{worst['rotation']} {worst['cagr']:+.2%}")

    print("\n완료.")


if __name__ == "__main__":
    main()
