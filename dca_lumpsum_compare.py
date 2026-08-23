"""
dca_lumpsum_compare.py — 사용자 후속 질문(2026-07-27): "동일한 금액을 초기에 매수했다면
어땠는지도 추가해줘". `dca_ninesig_run.py`(적립식/9Sig 영구유입)에 대응하는 **일시불(lump
sum) 비교군** — 같은 기간에 걸쳐 매달 나눠 넣는 대신 그 기간 총 적립액을 첫날 한 번에
투입했다면 어땠는지를 계산한다.

방법: 일시불은 전략1(매수보유)/전략5(9Sig, 일시불 버전 — strategy5_nine_sig, 이미 §7에
있음)을 그대로 재사용 — 신규 전략 구현이 필요 없다(둘 다 "1회 투입, 이후 추가 현금흐름
없음"이 이미 그 함수들의 정의). CAGR = XIRR과 정확히 같다(현금흐름이 진입 1회 + 청산 1회
뿐이므로). "총 적립액"은 스케일 불변 지표(CAGR/MOIC)엔 영향이 없으므로 실제 금액 계산 없이
바로 비교 가능 — 월 적립금 1단위 기준 시리즈와 동일한 배율로 그대로 대응된다.

다중검증: `letf_metrics.rolling_window_cagr`가 이미 "롤링 시작일마다 그 구간 lump-sum
CAGR"을 계산하는 함수라 재시뮬레이션 없이 그대로 쓴다(전략12/9Sig처럼 현금흐름 이력이
없어 구간을 그냥 슬라이스해도 되기 때문 — `dca_ninesig_run.py`의 적립식과 달리 계산이
훨씬 가볍다). `dca_ninesig_run.py`와 같은 시작일 집합(TQQQ 상장일부터, step 3/6개월)을
써서 두 CSV를 'start' 기준으로 바로 페어링할 수 있게 한다.

출력: lumpsum_vs_recurring_full_history.csv, lumpsum_rolling_{5,10}y.csv
"""

from __future__ import annotations

import pandas as pd

import letf_data as ld
import letf_engine as eng
import letf_metrics as met
import letf_strategies as st

COST = eng.DEFAULT_ROUNDTRIP_COST


def full_history(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym in ["TQQQ", "QLD", "QQQ"]:
        nav, _ = st.strategy1_buy_hold(panel, sym, cost_pct_roundtrip=COST)
        s = met.summarize(nav, f"Lumpsum_{sym}")
        rows.append(dict(strategy=f"Lumpsum_{sym}", start=s["start"], end=s["end"],
                          xirr=s["cagr"], moic=nav.iloc[-1] / nav.iloc[0], mdd_pct=s["mdd_pct"]))

    nav, _ = st.strategy5_nine_sig(panel, stock_col="TQQQ", bond_col="AGG",
                                    cost_pct_roundtrip=COST)
    s = met.summarize(nav, "Lumpsum_9Sig_TQQQ60_AGG40")
    rows.append(dict(strategy="Lumpsum_9Sig_TQQQ60_AGG40", start=s["start"], end=s["end"],
                      xirr=s["cagr"], moic=nav.iloc[-1] / nav.iloc[0], mdd_pct=s["mdd_pct"]))
    return pd.DataFrame(rows)


def rolling(panel: pd.DataFrame, years: int) -> pd.DataFrame:
    step = 3 if years == 5 else 6
    frames = []

    for sym in ["TQQQ", "QLD", "QQQ"]:
        nav, _ = st.strategy1_buy_hold(panel, sym, start=panel["TQQQ"].dropna().index[0],
                                        cost_pct_roundtrip=COST)
        df = met.rolling_window_cagr(nav, years=years, step_months=step)
        df = df.rename(columns={"cagr": "xirr"})
        df["strategy"] = f"Lumpsum_{sym}"
        frames.append(df)

    nav, _ = st.strategy5_nine_sig(panel, stock_col="TQQQ", bond_col="AGG",
                                    cost_pct_roundtrip=COST)
    df = met.rolling_window_cagr(nav, years=years, step_months=step)
    df = df.rename(columns={"cagr": "xirr"})
    df["strategy"] = "Lumpsum_9Sig_TQQQ60_AGG40"
    frames.append(df)

    return pd.concat(frames, ignore_index=True)


LUMPSUM_TO_RECURRING = {
    "Lumpsum_TQQQ": "DCA_TQQQ", "Lumpsum_QLD": "DCA_QLD", "Lumpsum_QQQ": "DCA_QQQ",
    "Lumpsum_9Sig_TQQQ60_AGG40": "9Sig_TQQQ60_AGG40_scaled",
}


def paired_winrate(years: int) -> pd.DataFrame:
    lump = pd.read_csv(f"lumpsum_rolling_{years}y.csv")
    recur = pd.read_csv(f"dca_ninesig_rolling_{years}y.csv")
    rows = []
    for lump_key, recur_key in LUMPSUM_TO_RECURRING.items():
        l = lump[lump["strategy"] == lump_key][["start", "xirr"]].rename(columns={"xirr": "lump"})
        r = recur[recur["strategy"] == recur_key][["start", "xirr"]].rename(columns={"xirr": "recur"})
        m = l.merge(r, on="start", how="inner")
        if m.empty:
            continue
        diff = m["lump"] - m["recur"]
        rows.append(dict(horizon=f"{years}y", strategy=recur_key, n_windows=len(m),
                          lumpsum_win_rate=(diff > 0).mean(), mean_diff=diff.mean(),
                          median_diff=diff.median(), lump_median=m["lump"].median(),
                          recur_median=m["recur"].median()))
    return pd.DataFrame(rows)


def main():
    panel = ld.build_panel(["TQQQ", "QLD", "QQQ", "AGG"])

    print("[1/2] 전체기간 일시불 실적...")
    full_df = full_history(panel)
    full_df.to_csv("lumpsum_vs_recurring_full_history.csv", index=False)
    print(full_df[["strategy", "start", "end", "xirr", "moic", "mdd_pct"]].to_string(index=False))

    print("[2/2] 롤링 5년/10년 일시불 + 페어링 승률...")
    for years in [5, 10]:
        rdf = rolling(panel, years)
        rdf.to_csv(f"lumpsum_rolling_{years}y.csv", index=False)
        print(f"  {years}년: {len(rdf)}행 저장")

    winrate = pd.concat([paired_winrate(5), paired_winrate(10)], ignore_index=True)
    winrate.to_csv("lumpsum_vs_recurring_winrate.csv", index=False)
    print(winrate.to_string(index=False))

    print("완료: lumpsum_vs_recurring_full_history.csv / lumpsum_rolling_{5,10}y.csv / "
          "lumpsum_vs_recurring_winrate.csv")


if __name__ == "__main__":
    main()
