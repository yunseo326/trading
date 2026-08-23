"""
analyze_day_selection_market_cap.py — 2026-08-08, 사용자 지시 "s21,22,23,24에 대해
하루 1종목 선택 및 변경에서 시가총액 기준을 백테스트해줄 수 있어?"

S25-S27+INSIDER_CLUSTER 배치(§12-1)와 QUALITY/PBR_FSCORE 등 배치(§13)에서 이미 쓴
"하루 1거래만"(`one_trade_per_day` + `day_compound_cagr`, 같은 날 여러 종목 신호가
겹치면 알파벳순 첫 종목만 채택 후 일별 순차복리) 방법론을, S21-S24에는 아직 적용한
적이 없다(§8-1은 무제한 동시보유 실제 포트폴리오 자본곡선 CAGR이었지 하루1거래 제약이
아니었음). 이번엔 그 알파벳순 타이브레이크를 **실제 시가총액**(§8-2가 구축한
`new_strategies_market_cap_panel.pkl`, SEC XBRL point-in-time 발행주식수 × 종가)
기준으로 교체 — 시가총액 큰 순 / 작은 순 두 방향 다 계산해 알파벳순과 비교한다.

**해석 노트(QUESTIONS.md 기록)**: "하루 1종목 선택 및 변경"을 §11-3류의 4슬롯
자본상한+로테이션 프레임(S22 전용, 훨씬 무거운 시뮬레이션)이 아니라, 이미 4개 배치에
걸쳐 쓰인 §12-1의 "하루 1거래" 경량 모델(one_trade_per_day, day_compound_cagr)의
직접 연장으로 해석 — 이 프로젝트에서 그 문구("하루 1거래")가 정확히 이 방법론을
가리키는 용어로 이미 여러 번 쓰였기 때문. 캐노니컬 설정(스탑7.5%·RR2:1, 다른 시총구간
분석과 동일)만 사용 — 12-그리드 전체 대상 아님.

**같은 날 시가총액 데이터가 없는 후보만 있는 경우(그 종목이 XBRL 커버리지 밖)**: 그날은
알파벳순으로 폴백(문서화, 일수는 시나리오 간 동일하게 유지).
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

import engine as eng
from analyze_new_strategies import CANONICAL, trades_df

MC_PANEL = pd.read_pickle("new_strategies_market_cap_panel.pkl")


def _lookup_mc(symbol: str, date: pd.Timestamp) -> float:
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


def one_trade_per_day(trades: pd.DataFrame, rule: str) -> pd.DataFrame:
    """rule: 'alphabetical' | 'mktcap_desc' (큰 시총 우선) | 'mktcap_asc' (작은 시총 우선).
    시총 데이터가 없는 날(그날 후보 전원 NaN)은 알파벳순으로 폴백."""
    out_rows = []
    for date, grp in trades.groupby("entry_date"):
        if rule == "alphabetical" or len(grp) == 1:
            out_rows.append(grp.sort_values("symbol").iloc[0])
            continue
        mc = grp["symbol"].apply(lambda s: _lookup_mc(s, date))
        if mc.notna().sum() == 0:
            out_rows.append(grp.sort_values("symbol").iloc[0])  # fallback
            continue
        grp = grp.assign(_mc=mc.fillna(-np.inf if rule == "mktcap_desc" else np.inf))
        ascending = (rule == "mktcap_asc")
        out_rows.append(grp.sort_values("_mc", ascending=ascending).iloc[0])
    return pd.DataFrame(out_rows).sort_values("entry_date").reset_index(drop=True)


def day_compound_cagr(dates: pd.Series, r_multiples: pd.Series, risk_pct: float) -> dict:
    df = pd.DataFrame({"date": pd.to_datetime(dates), "r": r_multiples}).sort_values("date")
    daily = df.groupby("date")["r"].sum() * risk_pct
    capital = 100_000.0
    curve = []
    for d, ret in daily.items():
        capital *= (1 + ret)
        curve.append((d, capital))
    eq = pd.Series([c for _, c in curve], index=[d for d, _ in curve])
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else float("nan")
    peak = eq.cummax()
    mdd = float(((eq - peak) / peak).min())
    return {"years_span": round(years, 2), "cagr": cagr,
           "total_return": eq.iloc[-1] / eq.iloc[0] - 1, "mdd": mdd, "final_capital": eq.iloc[-1]}


RULES = [("alphabetical", "알파벳순(기존 기준)"),
        ("mktcap_desc", "시가총액 큰 순"),
        ("mktcap_asc", "시가총액 작은 순")]


def main():
    with open("new_strategies_trades.pkl", "rb") as f:
        grid_results = pickle.load(f)

    rows = []
    for strategy in ["S21", "S22", "S23", "S24"]:
        risk_pct = eng.DEFAULT_RISK_PCT if strategy in ("S21", "S22") else 1.0
        canon_key = (strategy, *CANONICAL)
        # 2026-08-08: 사이징버그(QUESTIONS.md §35/§37)를 engine.py에 근본 수정
        # (MIN_STOP_DIST_PCT=2%)했으므로 아래 필터는 이제 회귀점검용 — 정상이라면
        # 0건이어야 한다(0이 아니면 오래된/재실행 안 된 pkl일 가능성, 경고 출력).
        all_trades = grid_results[canon_key]["trades"]
        raw_trades = [t for t in all_trades if (t.entry_price - t.stop_level) / t.entry_price >= eng.MIN_STOP_DIST_PCT]
        n_filtered = len(all_trades) - len(raw_trades)
        if n_filtered:
            print(f"  [경고] {strategy}: stop_dist_pct<{eng.MIN_STOP_DIST_PCT:.0%} {n_filtered}건 "
                 f"— engine.py 수정 미반영 pkl 가능성")
        trades = trades_df(raw_trades)
        n_days_total = trades["entry_date"].nunique()
        n_days_multi = (trades.groupby("entry_date").size() > 1).sum()
        print(f"\n{strategy}: 전체 {len(trades)}건, {n_days_total}개 진입일 "
              f"(그 중 {n_days_multi}일은 같은 날 후보 2개 이상)")

        # S21/S22는 risk_pct(1%)로 사이징된 r_multiple을 그대로 복리(하루 1거래여도
        # 계좌의 1%만 건다 — §12-1과 동일 관례). S23/S24는 "직접 포지션비중" 방식이라
        # r_multiple이 스탑거리로 정규화된 값(risk_pct=1.0을 곱하면 물리적으로 말이 안
        # 되는 -100% 미만 손실이 나옴 — 실측 시 절반가량의 트레이드가 r_multiple<-1,
        # 최소 -11.05R까지 감) — "하루 1종목에 전액 투입"의 실제 하루수익률은 이미
        # return_pct(포지션 자체 수익률, 최소 -83%로 물리적으로 유효)이므로 그걸 그대로
        # 복리한다(risk_pct=1.0은 그때 항등승수).
        day_return_col = "r_multiple" if strategy in ("S21", "S22") else "return_pct"
        for rule_key, rule_label in RULES:
            sub = one_trade_per_day(trades, rule_key)
            years = (sub["exit_date"].max() - sub["entry_date"].min()).days / 365.25
            n = len(sub)
            cagr_stats = day_compound_cagr(sub["entry_date"], sub[day_return_col], risk_pct)
            row = {
                "strategy": strategy, "selection_rule": rule_label, "n_trades": n,
                "years_span": years, "trades_per_year": n / years if years > 0 else np.nan,
                "avg_return_pct_per_trade": float(sub["return_pct"].mean()),
                "win_rate": float(sub["win"].mean()),
                "expected_return_pct_of_principal_per_trade": float(sub[day_return_col].mean()) * (risk_pct if day_return_col == "r_multiple" else 1.0),
                "cagr_day_compound": cagr_stats["cagr"], "total_return": cagr_stats["total_return"],
                "mdd": cagr_stats["mdd"], "final_capital": cagr_stats["final_capital"],
            }
            rows.append(row)
            print(f"  {rule_label:16s}: n={n:6d}, 연{row['trades_per_year']:6.1f}회, "
                  f"승률{row['win_rate']:.1%}, 거래당{row['avg_return_pct_per_trade']:+.3%} "
                  f"-> CAGR {row['cagr_day_compound']:+.2%}, MDD {row['mdd']:.1%}")

    out = pd.DataFrame(rows)
    out.to_csv("new_strategies_day_selection_market_cap.csv", index=False)
    print("\n=== 저장: new_strategies_day_selection_market_cap.csv ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
