"""
regime_combo_s22_capacity.py — 2026-08-07, 사용자 지시 후속 (§11-1의 "하루 1거래만"
알파벳순 타이브레이크 + 무제한 동시진입 가정에 대한 지적):

  "1. 하루 1거래만 가능한게 문제 — 알파벳순이 아니라 극단값/상위N개로 골라야 함.
   2. 자본은 무한하지 않다 — 3~4개를 이미 샀으면 다음날 종목을 못 살 수도 있음.
      → 극단값 비교, 시간 비교, 손익비 비교, 상위 종목 비교로 하루거래 종목선택과
      보유종목 포기(교체) 여부를 같이 보여달라."

대상은 §11/§11-1과 동일: S22(RSI+ADX+IBS, stop=7.5%·RR=4:1) 중 드로다운+듀얼SMA+HMM
조합(과반수, 동률시 강점=드로다운)이 "sideways"로 판정한 145일에서 나온 후보
트레이드 1,218건. 이번엔 알파벳순/무제한동시진입 대신:

  선택 정책(같은 날 여러 후보 중 무엇을 담나):
    - alphabetical  : §11-1 기존 baseline(재현용, 상한 없이 그날 1개만, 알파벳순)
    - extreme1      : 그날 "가장 극단적인"(RSI/ADX/IBS 문턱 대비 가장 깊이 들어간)
                       단 1개만
    - topN_no_rot   : 슬롯(max_positions)이 남아있는 만큼, 극단값 순으로 채움 —
                       슬롯이 다 차면 그날 남은 후보는 그냥 스킵(교체 없음)
  교체(로테이션) 정책(슬롯이 다 찼는데 새 후보가 있을 때, 보유 종목을 포기할지):
    - none          : 교체 안 함(위 topN_no_rot과 동일)
    - time          : 가장 오래 보유한 종목 1개를 포기하고 그날 최고 후보로 교체
    - pnl           : 그 시점 평가손익(R-multiple 기준)이 가장 나쁜 보유종목 1개를
                       포기하고 그날 최고 후보로 교체
  (하루 최대 1회 교체로 제한 — 같은 날 8종목이 몰려도 포트폴리오를 하루에 다 뒤집는
  건 비현실적이라 판단, 설계상 단순화.)

극단값 점수(entry signal 발동 바로 그 시그널봉 기준, 룩어헤드 없음):
  score = (10-RSI2)/10 + (20-ADX14)/20 + (0.2-IBS)/0.2   (모두 진입조건이 이미
  만족된 후보라 각 항은 0 이상 — 클수록 3개 지표 전부 문턱에서 더 깊이 들어간 것)

캐피털 모델: risk_pct=1%(그 시점 자본 기준), max_positions개 동시보유 상한 —
`engine.backtest_portfolio`의 "가용현금이 곧 자연스러운 동시보유 한도"라는 설계
철학과 같은 방향이나, 여기선 이미 계산된 §11 트레이드의 entry_price/stop_level/
자연 청산결과를 재사용하면서 슬롯 상한 로직만 얹는 경량 시뮬레이션(엔진 자체는
수정하지 않음 — 20여개 기존 전략/테스트에 영향 없도록 별도 스크립트로 격리).
조기 교체(로테이션)시 그날 종가로 마감한다고 가정하고 `data.MARKET_COSTS['US']`
동일 비용모델로 R-multiple을 재계산한다(그 트레이드의 "자연" 청산결과는 버림).
"""
from __future__ import annotations

import pickle
from collections import Counter

import numpy as np
import pandas as pd

import data as dt
import indicators as ind

pd.set_option("display.width", 160)

MIN_SAMPLE = 30
COMBO = ["drawdown", "dual_sma", "hmm"]
PRIMARY = "drawdown"
TARGET_LEVEL = "sideways"
RISK_PCT = 0.01
INITIAL_CAPITAL = 100_000.0
US_COSTS = dt.MARKET_COSTS["US"]


def row_majority(vals: list[str]) -> str | None:
    vals = [v for v in vals if isinstance(v, str) and pd.notna(v)]
    if not vals:
        return None
    counts = Counter(vals)
    label, n = counts.most_common(1)[0]
    return label if n > len(vals) / 2 else None


def mark_to_market_r(entry_price: float, stop_level: float, exit_close: float) -> float:
    """조기(교체) 청산 시 R-multiple 근사 — 오늘 종가에 매도 슬리피지/수수료/SEC수수료
    반영해 체결된다고 가정(engine._fill_price의 매도측 컨벤션과 동일 방향)."""
    exit_fill = exit_close * (1 - US_COSTS["slippage"])
    pnl_per_share = exit_fill * (1 - US_COSTS["commission"] - US_COSTS["sell_tax"]) \
        - entry_price * (1 + US_COSTS["commission"])
    stop_dist = entry_price - stop_level
    return pnl_per_share / stop_dist if stop_dist > 0 else np.nan


def build_candidates() -> tuple[dict[pd.Timestamp, list[dict]], dict[str, pd.DataFrame]]:
    labels = pd.read_csv("regime_alt_labels_US.csv", index_col=0, parse_dates=True)
    label_cols = {"drawdown": "drawdown_20_20_c5", "dual_sma": "dual_sma50_200_c5", "hmm": "hmm3_c5"}
    labels = labels[[label_cols[c] for c in COMBO]].rename(columns={label_cols[c]: c for c in COMBO})
    labels["majority"] = labels[COMBO].apply(lambda r: row_majority(list(r)), axis=1)
    tie_mask = labels["majority"].isna()
    labels.loc[tie_mask, "majority"] = labels.loc[tie_mask, PRIMARY]
    qualifying_dates = set(labels.index[labels["majority"] == TARGET_LEVEL])
    print(f"레짐 조건(드로다운+듀얼SMA+HMM, sideways) 충족일: {len(qualifying_dates)}일")

    print("new_strategies_trades.pkl 로딩 중 (197MB)...")
    with open("new_strategies_trades.pkl", "rb") as f:
        by_key = pickle.load(f)
    trades = by_key[("S22", 0.075, 4.0)]["trades"]

    raw = []
    for t in trades:
        entry_date = pd.Timestamp(t.entry_date)
        ed = entry_date
        if ed not in labels.index:
            prior = labels.index[labels.index <= ed]
            if len(prior) == 0:
                continue
            ed = prior[-1]
        if ed not in qualifying_dates:
            continue
        raw.append(t)
    print(f"후보 트레이드(레짐 필터 통과): {len(raw)}건")

    symbols = sorted({t.symbol for t in raw})
    print(f"관련 종목 {len(symbols)}개 — 캐시된 OHLCV 로딩 + RSI/ADX/IBS/거래대금 계산...")
    dfs: dict[str, pd.DataFrame] = {}
    rsi2s, adx14s, ibss, advs = {}, {}, {}, {}
    for sym in symbols:
        df = dt.fetch_ohlcv(sym, start="2006-09-01", end="2024-12-31")
        dfs[sym] = df
        rsi2s[sym] = ind.rsi(df, 2)
        adx14s[sym] = ind.adx(df, 14)["adx"]
        ibss[sym] = ind.ibs(df)
        # 시가총액 컬럼이 FDR에 없음(swing_screens.py 모듈독스트링에 이미 기록된
        # 문제) — 이 프로젝트의 기존 관례 그대로 거래대금(20일 평균)을 시가총액의
        # 근사치로 사용("시가총액 높은 순" 요청 반영).
        advs[sym] = ind.dollar_volume_ma(df, period=20)

    candidates_by_day: dict[pd.Timestamp, list[dict]] = {}
    skipped = 0
    for t in raw:
        sym = t.symbol
        df = dfs[sym]
        ed = pd.Timestamp(t.entry_date)
        if ed not in df.index:
            skipped += 1
            continue
        loc = df.index.get_loc(ed)
        if loc < 1:
            skipped += 1
            continue
        sig_i = loc - 1
        r2 = rsi2s[sym].iloc[sig_i]
        adx = adx14s[sym].iloc[sig_i]
        ibs_v = ibss[sym].iloc[sig_i]
        adv = advs[sym].iloc[sig_i]
        if pd.isna(r2) or pd.isna(adx) or pd.isna(ibs_v):
            skipped += 1
            continue
        score = max(0, (10 - r2) / 10) + max(0, (20 - adx) / 20) + max(0, (0.2 - ibs_v) / 0.2)
        rec = {
            "symbol": sym, "entry_date": ed, "score": score,
            "mktcap_proxy": 0.0 if pd.isna(adv) else float(adv),
            "entry_price": t.entry_price, "stop_level": t.stop_level,
            "exit_date_natural": pd.Timestamp(t.exit_date),
            "r_multiple_natural": t.r_multiple,
        }
        candidates_by_day.setdefault(ed, []).append(rec)
    print(f"점수 계산 완료 (스킵 {skipped}건, 사용 {sum(len(v) for v in candidates_by_day.values())}건)")
    return candidates_by_day, dfs


RANK_KEYS = {
    "alphabetical": lambda c: c["symbol"],              # ascending
    "extreme": lambda c: -c["score"],                    # descending (best score first)
    "mktcap": lambda c: -c["mktcap_proxy"],               # descending (largest first)
}


def simulate(candidates_by_day: dict[pd.Timestamp, list[dict]], dfs: dict[str, pd.DataFrame],
            master_dates: pd.DatetimeIndex, selection: str, rotation: str | None,
            max_positions: int = 4) -> dict:
    close_cache: dict[str, pd.Series] = {sym: df["close"] for sym, df in dfs.items()}
    capital = INITIAL_CAPITAL
    open_positions: dict[str, dict] = {}  # symbol -> pos dict
    trade_log = []

    for date in master_dates:
        # 1) natural exits due today
        for sym in list(open_positions):
            pos = open_positions[sym]
            if pos["exit_date_natural"] == date:
                pnl = pos["risk_dollars"] * pos["r_multiple_natural"]
                capital += pnl
                trade_log.append({"symbol": sym, "entry_date": pos["entry_date"], "exit_date": date,
                                  "r_multiple": pos["r_multiple_natural"], "exit_reason": "natural"})
                del open_positions[sym]

        cands = candidates_by_day.get(date)
        if not cands:
            continue
        # 모든 선택기준이 동일하게 "그날 열린 슬롯만큼, 이 기준으로 랭킹된 순서대로"
        # 채운다 — 알파벳순/극단값/시가총액 세 기준을 같은 규칙으로 공정 비교.
        take = sorted(cands, key=RANK_KEYS[selection])

        for c in take:
            if c["symbol"] in open_positions:
                continue  # already holding this name
            free_slots = max_positions - len(open_positions)
            if free_slots <= 0:
                if rotation is None:
                    break  # topN_no_rot / no-rotation baselines: just stop taking more today
                # rotation: evict at most once per day
                if not open_positions:
                    break
                if rotation == "time":
                    evict_sym = min(open_positions, key=lambda s: open_positions[s]["entry_date"])
                elif rotation == "pnl":
                    def mtm(s):
                        pos = open_positions[s]
                        px = close_cache[s].get(date, np.nan)
                        if pd.isna(px):
                            return np.inf  # no price today -> don't evict (safe default)
                        return mark_to_market_r(pos["entry_price"], pos["stop_level"], px)
                    evict_sym = min(open_positions, key=mtm)
                else:
                    raise ValueError(rotation)
                epos = open_positions[evict_sym]
                px = close_cache[evict_sym].get(date, np.nan)
                if pd.isna(px):
                    break  # can't mark to market today, skip rotation
                r_mtm = mark_to_market_r(epos["entry_price"], epos["stop_level"], px)
                capital += epos["risk_dollars"] * r_mtm
                trade_log.append({"symbol": evict_sym, "entry_date": epos["entry_date"], "exit_date": date,
                                  "r_multiple": r_mtm, "exit_reason": f"rotated_out({rotation})"})
                del open_positions[evict_sym]
                # 하루 최대 1회 교체로 제한(아래 break) — 새로 슬롯 하나만 열어 채운다
                risk_dollars = capital * RISK_PCT
                open_positions[c["symbol"]] = dict(entry_date=date, entry_price=c["entry_price"],
                                                    stop_level=c["stop_level"],
                                                    exit_date_natural=c["exit_date_natural"],
                                                    r_multiple_natural=c["r_multiple_natural"],
                                                    risk_dollars=risk_dollars)
                break  # one rotation-driven entry per day cap
            else:
                risk_dollars = capital * RISK_PCT
                open_positions[c["symbol"]] = dict(entry_date=date, entry_price=c["entry_price"],
                                                    stop_level=c["stop_level"],
                                                    exit_date_natural=c["exit_date_natural"],
                                                    r_multiple_natural=c["r_multiple_natural"],
                                                    risk_dollars=risk_dollars)

    # close any still-open positions at the end using their natural exit (already known, in-range)
    for sym, pos in open_positions.items():
        pnl = pos["risk_dollars"] * pos["r_multiple_natural"]
        capital += pnl
        trade_log.append({"symbol": sym, "entry_date": pos["entry_date"], "exit_date": pos["exit_date_natural"],
                          "r_multiple": pos["r_multiple_natural"], "exit_reason": "natural(end-of-sim)"})

    log_df = pd.DataFrame(trade_log).sort_values("entry_date")
    first, last = log_df["entry_date"].min(), log_df["exit_date"].max()
    years = (last - first).days / 365.25
    cagr = (capital / INITIAL_CAPITAL) ** (1 / years) - 1 if years > 0 else np.nan
    return {
        "n_trades": len(log_df), "years": years, "trades_per_year": len(log_df) / years,
        "avg_r": log_df["r_multiple"].mean(), "win_rate": (log_df["r_multiple"] > 0).mean(),
        "final_capital": capital, "cagr": cagr,
        "n_rotated_out": (log_df["exit_reason"].str.startswith("rotated_out")).sum(),
        "log": log_df,
    }


def main():
    candidates_by_day, dfs = build_candidates()
    idx = dt.fetch_ohlcv("US500", start="2007-01-01", end="2024-12-31")
    master_dates = idx.index

    # 모든 시나리오 동일하게 max_positions=4(자본 상한). 선택기준 3개(알파벳순/
    # 극단값/시가총액proxy=거래대금) x 교체정책 3개(없음/시간기반/손익비기반) =
    # 3x3 전수 격자 — "상위N개+손익비 로테이션" 조합(=extreme x pnl)과 "시가총액
    # 높은 순"(mktcap) 둘 다 이 격자 안에 명시적으로 들어간다(2026-08-07 사용자 지시).
    selections = [("alphabetical", "알파벳순"), ("extreme", "극단값(상위N)"), ("mktcap", "시가총액proxy(거래대금, 상위N)")]
    rotations = [(None, "없음"), ("time", "시간기반"), ("pnl", "손익비기반")]

    results = {}
    for sel_key, sel_label in selections:
        for rot_key, rot_label in rotations:
            name = f"{sel_label} x {rot_label}"
            r = simulate(candidates_by_day, dfs, master_dates, sel_key, rot_key, max_positions=4)
            results[name] = r
            print(f"\n--- {name} ---")
            print(f"  n={r['n_trades']}, {r['years']:.2f}년, 연 {r['trades_per_year']:.2f}회, "
                  f"승률 {r['win_rate']:.1%}, 평균R {r['avg_r']:+.3f}, "
                  f"교체청산 {r['n_rotated_out']}건")
            print(f"  CAGR {r['cagr']:+.2%}, 최종자본 ${r['final_capital']:,.0f}")
            r["log"].to_csv(f"regime_combo_s22_capacity_{sel_key}_{rot_key}.csv", index=False)

    summary = pd.DataFrame([
        {"selection": sel_label, "rotation": rot_label, "n_trades": r["n_trades"],
         "trades_per_year": r["trades_per_year"], "win_rate": r["win_rate"],
         "avg_r": r["avg_r"], "cagr": r["cagr"], "final_capital": r["final_capital"],
         "n_rotated_out": r["n_rotated_out"]}
        for (sel_key, sel_label) in selections for (rot_key, rot_label) in rotations
        for name, r in [(f"{sel_label} x {rot_label}", results[f"{sel_label} x {rot_label}"])]
    ])
    summary.to_csv("regime_combo_s22_capacity_grid_summary.csv", index=False)
    print("\n=== 3x3 격자 요약 ===")
    print(summary.to_string(index=False))
    print("\n완료.")


if __name__ == "__main__":
    main()
