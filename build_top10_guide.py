"""
build_top10_guide.py — 2026-08-13, 사용자 지시 "추천하는 전략 10개를 뽑아주고
각각의 전략의 특징과 강세장, 약세장, 횡보장, 시가총액에 따른 사용방법을
설명해줘". 추천 top10(CAGR/|MDD| 점수, computeRecommendedCandidates와 동일
로직)을 뽑아 각 전략의 레짐별/시가총액3분위별 실제 backtest E[R]을 붙인다.

§53 신규 변형(S17b/S10b/S21_40screen)은 레짐/시총 breakdown이 아직 없어서
(unified_yearly_regime.json/unified_mktcap_tercile.json은 원본 배치 기준)
진입규칙이 동일한 원본 형제 전략(S17/S10/S21)의 breakdown을 프록시로 쓴다 —
청산 규칙만 다르고 "언제 진입하는가"는 같아서 레짐/시총 민감도는 원본과
거의 같을 것으로 기대하되, 이 가정은 아티팩트에 명시한다.
"""
import json

import pandas as pd

PRINCIPLE = {
    "A1_volatility_breakout": "종가가 최근 20거래일 최고가(전일까지)를 상향 돌파하면 매수하는 고전적 돈치안 채널 돌파(추세추종). 신고가는 새 매수세 유입 신호라는 모멘텀 가설에 기반.",
    "S8_lw_volatility_breakout": "Larry Williams 변동성 돌파 — 오늘 시가+전일 레인지x0.5를 종가가 상향 돌파하면 매수. 한국에서도 '변동성 돌파 전략'으로 널리 알려진 기법.",
    "S13_nr7_breakout": "최근 7일 중 레인지가 가장 좁았던 날(NR7) 다음날, 그 날의 고가를 종가가 돌파하면 매수. 변동성 수축 후 확장 국면을 노림(Toby Crabel).",
    "S17b_fibonacci_bounce_custom_exit": "50일 스윙의 38.2~61.8% 되돌림대(골든포켓)에서 양봉 반등 시 매수. 청산은 스윙고점 재도전 시 익절/61.8%선 이탈 시 즉시청산(§53 맞춤청산).",
    "S3_darvas_box": "20일 박스(다바스 박스) 상단 돌파 매수. 스탑은 박스 하단과 ATR 기반 스탑 중 더 넓은 쪽.",
    "S10b_turtle_soup_custom_exit": "최근 20일 저점을 장중에 살짝 하회했다가 종가는 그 저점 위로 마감하는 '실패한 신저가 돌파'(가짜 돌파 역이용, Linda Raschke). 청산은 되돌림이 레인지 중앙까지 회복하면(§53 맞춤청산).",
    "S17_fibonacci_retracement_bounce": "50일 스윙의 38.2~61.8% 되돌림대(골든포켓)에서 양봉 반등 시 매수 — S17b와 진입규칙 동일, 청산만 원래 균일 ATR스탑/고정RR.",
    "S14_adx_trend_breakout": "ADX>25(추세 확인)이면서 +DI가 -DI를 상향 돌파하면 매수 — Wilder의 추세확인 진입.",
    "S21_rsi2_sma200_connors_exit_40screen": "RSI(2)<5(과매도)이면서 종가>200일선(장기 상승추세)일 때 매수 — Larry Connors 원조 기법. 청산은 5일선 회복 또는 200일선 이탈. 40종목 스크리닝 적용판(§53).",
    "A2_timeseries_momentum": "90일 모멘텀>0 이면서 종가>50일선(추세필터)일 때 매수 — 조건이 처음 참이 되는 시점에만 진입(추세 초입 포착).",
    "S23_momentum_12_1_40screen_rerank": "직전 12개월-최근1개월(12-1 모멘텀) 수익률 상위 종목을 매수하는 월간 리밸런싱 바스켓 — 활발한 40종목 스크리닝 풀 안에서 다시 순위를 매기는 재랭킹 방식 적용판(§64후속, post-filter판보다 MDD가 크게 개선됨).",
}
REGIME_PROXY = {
    "S17b_fibonacci_bounce_custom_exit": "S17_fibonacci_retracement_bounce",
    "S10b_turtle_soup_custom_exit": "S10_turtle_soup_reversal",
    "S21_rsi2_sma200_connors_exit_40screen": "S21",
    "S23_momentum_12_1_40screen_rerank": "S23",
}
IS_PROXY = set(REGIME_PROXY.keys())


def regime_note(bull, bear, side):
    vals = {"강세장": bull, "약세장": bear, "횡보장": side}
    best = max(vals, key=vals.get)
    worst = min(vals, key=vals.get)
    spread = vals[best] - vals[worst]
    if spread < 0.05:
        return "레짐 구분 없이 고르게 작동 — 특정 장세를 가리지 않고 꾸준히 씀."
    return f"{best}에서 가장 강하고(E[R] {vals[best]:+.2f}R) {worst}에서 가장 약함(E[R] {vals[worst]:+.2f}R) — {best}일 때 비중을 늘리고 {worst}에는 신호가 나와도 보수적으로 접근."


def tercile_note(small, mid, large):
    vals = {"소형주": small, "중형주": mid, "대형주": large}
    best = max(vals, key=vals.get)
    worst = min(vals, key=vals.get)
    spread = vals[best] - vals[worst]
    if spread < 0.05:
        return "시가총액 구간을 크게 가리지 않음 — 소형/중형/대형 어디서든 비슷하게 작동."
    return f"{best}에서 가장 잘 통함(E[R] {vals[best]:+.2f}R) — 스크리닝 결과에서 {best} 위주로 신호가 뜬다면 더 신뢰하고, {worst}(E[R] {vals[worst]:+.2f}R)에서 뜬 신호는 상대적으로 약하게 취급."


def main():
    summ = pd.DataFrame(json.load(open("artifact_build_all/unified_summary.json")))
    krw = pd.DataFrame(json.load(open("artifact_build_all/unified_krw5m.json")))
    yr = pd.DataFrame(json.load(open("artifact_build_all/unified_yearly_regime.json")))
    tc = pd.DataFrame(json.load(open("artifact_build_all/unified_mktcap_tercile.json")))

    vmap = {(r.strategy, r.market): r.verdict for r in summ.itertuples()}
    krw = krw.copy()
    krw["verdict"] = krw.apply(lambda r: vmap.get((r.strategy, r.market)), axis=1)
    surv = krw[krw["verdict"].astype(str).str.startswith("생존", na=False)].copy()
    surv["score"] = surv["cagr"] / surv["mdd"].abs().clip(lower=0.01)
    best = surv.loc[surv.groupby(["strategy", "market"])["score"].idxmax()]
    best = best.sort_values("score", ascending=False).head(10)

    out = []
    for rank, r in enumerate(best.itertuples(), 1):
        proxy = REGIME_PROXY.get(r.strategy, r.strategy)
        yrows = yr[(yr.strategy == proxy) & (yr.regime != "all") & (yr.n_trades > 0)]
        regime = {}
        for reg in ["bull", "bear", "sideways"]:
            sub = yrows[yrows.regime == reg]
            n = int(sub.n_trades.sum())
            er = float((sub.expectancy_R * sub.n_trades).sum() / n) if n else None
            regime[reg] = {"er": er, "n": n}
        trows = tc[(tc.strategy == proxy) & (tc.n_trades > 0) & (tc.segment.str.contains("시가총액"))]
        tercile = {}
        seg_map = {"시가총액 소형(하위1/3)": "small", "시가총액 중형(중위1/3)": "mid", "시가총액 대형(상위1/3)": "large"}
        for row in trows.itertuples():
            key = seg_map.get(row.segment)
            if key:
                tercile[key] = {"er": float(row.expectancy_R), "n": int(row.n_trades)}

        rn = regime_note(regime["bull"]["er"] or 0, regime["bear"]["er"] or 0, regime["sideways"]["er"] or 0) if all(regime[k]["n"] for k in regime) else "레짐별 표본이 부족해 판단 보류."
        tn = tercile_note(tercile.get("small", {}).get("er", 0), tercile.get("mid", {}).get("er", 0), tercile.get("large", {}).get("er", 0)) if len(tercile) == 3 else "시가총액별 표본이 부족해 판단 보류."

        out.append({
            "rank": rank, "strategy": r.strategy, "market": r.market,
            "cagr": float(r.cagr), "mdd": float(r.mdd), "score": float(r.score),
            "capacity": int(r.capacity), "rotation": r.rotation,
            "principle": PRINCIPLE.get(r.strategy, ""),
            "is_proxy": r.strategy in IS_PROXY, "proxy_of": proxy if r.strategy in IS_PROXY else None,
            "regime": regime, "tercile": tercile,
            "regime_note": rn, "tercile_note": tn,
        })

    with open("artifact_build_all/top10_guide.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
    print(f"top10_guide.json: {len(out)}개 전략")
    for o in out:
        print(f"  #{o['rank']} {o['strategy']}: CAGR={o['cagr']:+.1%} MDD={o['mdd']:.1%}")


if __name__ == "__main__":
    main()
