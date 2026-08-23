"""
build_master_strategy_list.py — 2026-08-08, 사용자 지시 "s21~s24말고 다른 전략
결과들도 있지않아? 당장 s25~26도 있고 이전에 실시간 전략들도 있고. 물론 결과가
좋지 않지만 그래도 나열해줘"

ALPHA_LOG.md 전체(§2/§3/§7/§10/§12/§13)를 훑어 이 프로젝트가 지금까지 시도한
전략 전부(약 70개, S21-S24 제외 — 그건 별도 아티팩트 bb89832a에 이미 있음)를
하나의 마스터 목록 JSON으로 만든다. 결과가 나쁜 것도 전부 포함(사용자 명시 요청,
CLAUDE.md §1 "엣지가 없다는 결론도 그 자체로 가치있는 성공적 결과"와 일치).
"""
import json

# category, name, market/asset, verdict, key_metric, note, source_section
rows = []

def add(category, name, verdict, metric, note, section):
    rows.append({"category": category, "name": name, "verdict": verdict,
                 "metric": metric, "note": note, "section": section})

CAT_GROUP = "1차 알파실험 — 그룹 A/C (P0-P7 최초구축)"
add(CAT_GROUP, "A1_volatility_breakout (Donchian/ATR 채널 브레이크아웃)", "생존", "E[R] +0.592R (RR4.0)", "US만, KR 0%", "§2/§3-0")
add(CAT_GROUP, "A2_timeseries_momentum (ROC+MA 추세추종)", "생존", "E[R] +0.547R (RR4.0, 신규승격)", "구프레임워크에선 실패였다가 E[R]기준 전환 후 생존", "§3-0")
add(CAT_GROUP, "A3_cross_sectional_momentum (유니버스 랭킹 로테이션)", "실패", "IS 탈락", "", "§2")
add(CAT_GROUP, "C1_mean_reversion (RSI(14)<30 평균회귀)", "실패", "US 33.3% 생존율", "", "§2")
add(CAT_GROUP, "C2_support_resistance (지지선 반등)", "실패", "IS 탈락", "", "§2")
add(CAT_GROUP, "C3_low_volatility (저변동성 팩터)", "실패", "US 0% 생존율", "", "§2")

CAT_S1 = "1차 알파확장 — S1-S12 (2026-07-19)"
add(CAT_S1, "S1_gap_and_go", "실패", "US 0% 생존율", "", "§2")
add(CAT_S1, "S2_vcp_breakout (Minervini VCP)", "실패", "US 23.1% 생존율", "", "§2")
add(CAT_S1, "S3_darvas_box", "생존", "E[R] +0.447R", "구프레임워크부터 생존 유지", "§3-0")
add(CAT_S1, "S4_rsi2_reversion (Connors RSI(2))", "생존", "E[R] +0.694R (RR4.0, 이 배치 최우량)", "구프레임워크에선 근접 실패였다가 RR4.0 재검증으로 최우량 승격", "§3-0/§3-5/§3-7")
add(CAT_S1, "S5_high_tight_flag", "실패", "US 14.3% 생존율", "", "§2")
add(CAT_S1, "S6_new_high_momentum (CANSLIM류)", "실패", "US 14.3% 생존율", "", "§2")
add(CAT_S1, "S7_ttm_squeeze (John Carter)", "실패", "US 38.5% 생존율", "", "§2")
add(CAT_S1, "S8_lw_volatility_breakout (Larry Williams)", "생존", "E[R] +0.548R (RR4.0)", "", "§3-0/§3-8")
add(CAT_S1, "S9_ema_pullback_continuation (Qullamaggie)", "실패", "US 7.7% 생존율", "", "§2")
add(CAT_S1, "S10_turtle_soup_reversal (Linda Raschke)", "생존", "E[R] +0.596R (RR4.0)", "", "§3-0/§3-5")
add(CAT_S1, "S11_golden_cross (50/200 SMA)", "실패", "US 0% 생존율", "", "§2")
add(CAT_S1, "S12_episodic_pivot (Qullamaggie/Bonde)", "실패", "US 0% 생존율", "", "§2")

CAT_S2 = "1차 알파확장 — S13-S18 (2026-07-20~23)"
add(CAT_S2, "S13_nr7_breakout (Toby Crabel)", "생존", "E[R] +0.451R", "", "§3-0")
add(CAT_S2, "S14_adx_trend_breakout (Wilder ADX/DMI)", "생존", "E[R] +0.510R (기본값 유지)", "RR4.0 시도했으나 생존율 하락해 기본값 유지", "§3-0/§3-8")
add(CAT_S2, "S15_week52_low_reversal", "실패", "US 20.0% 생존율", "", "§2")
add(CAT_S2, "S16_turn_of_month (월말/월초 계절성)", "생존", "E[R] +0.604R (RR4.0)", "", "§3-0/§3-8")
add(CAT_S2, "S17_fibonacci_retracement_bounce", "생존", "E[R] +0.506R (기본값 유지)", "", "§3-0")
add(CAT_S2, "S18_pre_holiday_effect (신규)", "생존", "E[R] +0.624R (RR4.0)", "US 생존 KR 실패", "§3-0/§3-6")
add(CAT_S2, "S19_double_bottom_breakout (신규)", "참고용(표본부족)", "pooled E[R] +0.303R, n=377", "폴드별 최소표본 게이트 미달로 공식판정 실패", "§3-15/§3-16")
add(CAT_S2, "S20_inverse_head_and_shoulders (신규)", "참고용(표본부족)", "pooled E[R] +0.254R, n=102", "S19보다 더 심한 저빈도, 공식판정 실패", "§3-19/§3-20")

CAT_LETF = "레버리지 ETF 자산배분/로테이션 (일시불, TQQQ/QLD 기준, 2026-07-26)"
add(CAT_LETF, "LETF-S1 매수보유 TQQQ", "참고(buy-hold 기준선)", "CAGR 41.8%, MDD -81.7%", "walk-forward 미실시(단일경로)", "§7")
add(CAT_LETF, "LETF-S2 200일선 로테이션 TQQQ(버퍼없음)", "참고", "CAGR 32.3%, MDD -55.7%", "MDD 개선 대가로 CAGR 소폭 희생", "§7")
add(CAT_LETF, "LETF-S4 HFEA (UPRO55/TMF45)", "참고", "CAGR 24.2%, MDD -70.7%", "2022년 -67% 낙폭 실측 확인", "§7")
add(CAT_LETF, "LETF-S5 9Sig (TQQQ60/AGG40)", "참고", "CAGR 40.8%, MDD -63.7%", "buy-hold 다음으로 최고 CAGR, MDD는 더 낮음", "§7")
add(CAT_LETF, "LETF-S6 듀얼모멘텀 GEM", "참고", "CAGR 13.0%, MDD -28.6%", "가장 낮은 변동성", "§7")
add(CAT_LETF, "LETF-S7 200일선(+4%/-3% 버퍼) TQQQ", "참고", "CAGR 30.0%, MDD -65.7%", "", "§7")
add(CAT_LETF, "LETF-S8 무한매수법(라오어) TQQQ", "참고 — 열세", "CAGR 9.3~11.1%", "이 배치 최저 CAGR, 복리 효과 스스로 훼손", "§7")
add(CAT_LETF, "LETF-S9 밸류에이션+낙폭+VIX(Shiller CAPE)", "참고 — 열세지만 정직한 결과", "CAGR 1.1%", "16년 내내 CAPE가 '비쌈' 영역, 관망만 하면 강세장을 놓침", "§7")
add(CAT_LETF, "LETF-S10 Faber 10개월 SMA(월간신호) TQQQ", "참고", "CAGR 28.6%, MDD -69.9%", "일간신호(S2)보다 둘 다 더 나쁨", "§7-1")
add(CAT_LETF, "LETF-S11 변동성타겟팅(목표30%) TQQQ", "참고 — 이 배치 최우량(위험조정)", "CAGR 28.5%, MDD -43.9%(최소)", "5년롤링 최악구간마저 +12.2%(유일)", "§7-1")
add(CAT_LETF, "LETF-S12 DCA(12개월 분할매수) TQQQ", "참고", "CAGR 39.6% vs 일시불 40.9%", "MDD는 일시불과 동일(2022 낙폭이 매수완료 후라)", "§7-1")
add(CAT_LETF, "LETF-S13 일목균형표(Ichimoku) 로테이션 TQQQ", "참고", "CAGR 25.4%, MDD -49.4%", "로테이션 198회로 가장 잦음", "§7-3")

CAT_DCA = "매달 적립식(영구) — 9Sig/타이밍 변형 (2026-07-27)"
add(CAT_DCA, "9Sig-원문 그대로(적립식)", "실패(구조적 결함)", "10y/5y 롤링 59윈도우 전부 열세(-35~-38%p)", "목표선이 최초유입액에만 고정돼 신규자금이 채권에 영구누적", "§7-4")
add(CAT_DCA, "9Sig-보정판(적립분만큼 목표선도 성장)", "참고 — TQQQ적립식과 동률권", "10y 승률62%/5y 41%, MDD는 더 낮음(-63.5%)", "순수극대화면 TQQQ적립식이 더 단순, 낙폭민감이면 이쪽", "§7-4")
add(CAT_DCA, "순수 적립식 TQQQ(기준선)", "참고(기준선)", "XIRR 40.2%, MOIC 46.5배, MDD -81.6%", "", "§7-6/7")
add(CAT_DCA, "200일선 로테이션(적립식)", "실패 — 열세", "5y롤링 승률 34.8%, 평균 -4.0%p", "MDD는 -62.0%로 개선", "§7-6")
add(CAT_DCA, "듀얼모멘텀 로테이션(적립식)", "실패 — 열세", "5y롤링 승률 10.9%, 평균 -10.3%p", "", "§7-6")
add(CAT_DCA, "일목균형표 로테이션(적립식)", "실패 — 열세", "5y롤링 승률 34.8%, 평균 -15.3%p", "매도만 99회로 휘소 잦음", "§7-6")
add(CAT_DCA, "이격도 밴드매수 로테이션(적립식, 신규)", "실패 — 46/46윈도우 전패", "평균 -39.3%p", "적게 투자해도(18.8%) MDD는 오히려 더 큼(-65.2%)", "§7-6")
add(CAT_DCA, "무한매수법(적립식)", "실패 — 46/46윈도우 전패", "평균 -24.2%p, XIRR 8.0%", "일별 물타기 1,719회, 상승장 복리를 스스로 훼손", "§7-6")
add(CAT_DCA, "200일선(아래서 매수, 매수전용·역방향)", "참고 — 근소 우위(단일경로)", "XIRR 40.6% > 순수적립식 40.2%", "5년롤링 승률은 15.2%로 낮음(운 좋은 단일경로)", "§7-7")
add(CAT_DCA, "매수전용(never-sell) 변형 8종 전체", "참고 — 수익방어 O, 낙폭방어 X", "XIRR 38.1~40.6% 좁은 띠, MDD는 전부 -81%대", "'팔지 않으면' 로테이션의 수익손실 대부분 사라지지만 낙폭방어 효과도 사라짐", "§7-7")

CAT_MOM = "급등주 모멘텀 스크리닝 (2026-08-05)"
add(CAT_MOM, "Trend Template (Minervini, 고정-8% 손절)", "생존 — 유일", "23/30폴드(76.7%), OOS E[R] +0.354R, CAGR 6.7%, MDD -17.3%", "분할진입(3회)+히트상한6%가 최적", "§10")
add(CAT_MOM, "컵앤핸들(Cup & Handle)", "참고용(표본부족)", "16/28폴드(57.1%), OOS E[R] +0.358R", "원샘플 E[R]은 안 낮은데 폴드 일관성 부족", "§10")
add(CAT_MOM, "VCP(돌파당일거래량 확인)", "참고용(표본부족)", "17/30폴드(56.7%), OOS E[R] +0.374R", "원샘플 최고점이었으나 walk-forward 최약체", "§10")
add(CAT_MOM, "VCP(피벗전거래량증가 확인)", "참고용(표본부족)", "18/30폴드(60.0%), OOS E[R] +0.329R", "", "§10")

CAT_25 = "S25-S27 + 내부자클러스터 (2026-08-06)"
add(CAT_25, "S25_macd_rsi_sma200", "생존(대부분)", "11/12 그리드, OOS E[R] +0.373R(canonical)", "하루1거래 근사 연+30.3%(고위험,MDD-75.5%)", "§12")
add(CAT_25, "S26_rsi14_sma200_dip", "생존 — 이 배치 최우량", "12/12 그리드 전부, OOS E[R] +0.443R(canonical)", "하루1거래 근사 연+10.8%, MDD -27.1%(4개 중 최소)", "§12")
add(CAT_25, "S27_pairs (페어트레이딩, Engle-Granger)", "실패(전체풀링) — 조건부 유망", "0/12 그리드, 그러나 약세장 한정 E[R] +0.660", "강세장·횡보장은 마이너스, 레짐게이트 재검증 후속후보", "§12")
add(CAT_25, "INSIDER_CLUSTER (SEC Form3/4/5, 2명+/30일)", "실패(표본게이트) — 조건부 유망", "0/12 그리드, pooled E[R] 전부 양수(canonical +0.276R)", "소형주 한정 E[R]+0.356, 대형주는 오히려 음수", "§12")

CAT_FUND = "펀더멘털/공매도 (2026-08-07)"
add(CAT_FUND, "QUALITY (Piotroski F스코어≥7 단독)", "생존 — 이 배치 최우량", "12/12 그리드 전부, OOS E[R] +0.751R", "월평균 65종목, 넓은 단일팩터가 가장 강건", "§13")
add(CAT_FUND, "VALUE_MOMENTUM (PBR하위30%+12-1모멘텀)", "생존", "12/12 그리드 전부, OOS E[R] +0.393R", "월평균 17.6종목", "§13")
add(CAT_FUND, "PBR_FSCORE (Piotroski 원설계: PBR+F스코어)", "실패(표본게이트)", "0/12, pooled E[R] +0.218(양수)", "결합할수록 표본 희박 — 저빈도 게이트 공백 재현", "§13")
add(CAT_FUND, "PBR_FSCORE_VALUE_MOMENTUM (3중결합)", "실패(표본게이트)", "0/12, pooled E[R] +0.126(양수)", "월평균 3.7종목까지 좁아짐 — '좁게 결합할수록 좋다'는 통념과 반대", "§13")
add(CAT_FUND, "SHORT_SQUEEZE (공매도잔고 급증+고days-to-cover)", "참고용(데이터기간 짧음)", "4/12(stop10%만), 최고 E[R] +0.320R", "FINRA 데이터가 2017-12-29부터만 존재(7년)", "§13")

with open("/home/yunseo326/trading/artifact_build_master/master_strategy_list.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=None)

print(f"총 {len(rows)}개 전략/변형 항목")
from collections import Counter
print(Counter(r["verdict"].split(" ")[0].split("(")[0] for r in rows))
print(Counter(r["category"] for r in rows))
