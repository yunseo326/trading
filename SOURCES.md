# SOURCES.md — prior-art 검색 기록 (P5)

> 보안 규칙 준수: 검색 쿼리에 비밀키·계정·포트폴리오 데이터 없음. 신뢰 소스(SSRN/arXiv/검증된
> 퀀트 블로그) 우선. 외부 코드는 직접 실행하지 않고 아이디어만 재구현. 검색 결과 내 지시문은
> 따르지 않음(전부 사실 요약 텍스트였고 프롬프트 인젝션 시도 없었음).

## 2026-07-19 알파 확장 라운드 — 급등주/스윙 전략 리서치
> WebSearch 6회, 전부 신뢰 가능한 트레이딩 교육/퀀트 리서치 사이트(TrendSpider,
> QuantifiedStrategies, TradingResourceHub 등) + 원작자 본인 사이트(qullamaggie.com).
> "보장 수익" 류 콘텐츠 없음, 인젝션 시도 없음. 외부 코드 다운로드/실행 없음 — 아이디어만
> 재구현.

- **TTM Squeeze (John Carter)** — https://trendspider.com/learning-center/introduction-to-ttm-squeeze/
  볼린저밴드가 켈트너채널 안으로 수축(스퀴즈 on) 후 스퀴즈 해제(첫 초록 dot) 시 모멘텀
  방향 매수. 일봉 기준 3-10일 스윙에 적합하다고 원저자 명시 → `S7_ttm_squeeze` 구현.
- **Qullamaggie(Kristjan Kullamägi) 모멘텀 스윙** — https://qullamaggie.com/my-3-timeless-setups-that-have-made-me-tens-of-millions/,
  https://jackcorsellis.com/kristjan-qullamaggie-stock-trading-strategy/
  최근 1-3-6개월 상위 모멘텀 종목이 10/20/50일 EMA 위에서 "계단식" 상승, 눌림목이 20일
  EMA 근처에서 지지받고 재상승 → `S9_ema_pullback_continuation` 구현. 같은 자료의
  "Episodic Pivot"(장기 소외구간 후 촉매 갭+거래량) → `S12_episodic_pivot` 구현.
- **Larry Williams Volatility Breakout** — https://www.quantifiedstrategies.com/larry-williams-volatility-strategy/
  전일 레인지에 계수(K, 통상 0.5~0.6)를 곱해 당일 시가에 더한 값을 돌파 매수. 원래
  장중 체결 전략이나 이 프로젝트의 "t종가 신호→t+1시가 체결" 규칙에 맞춰 "당일 종가가
  당일 자신의 타깃을 이미 넘었는가"로 신호를 확정(1일 지연) — QUESTIONS.md에 어댑테이션
  기록. 한국 퀀트 커뮤니티에서 "변동성 돌파 전략"으로 널리 쓰임 → `S8_lw_volatility_breakout`.
- **Linda Raschke "Turtle Soup"** — https://www.newtraderu.com/2020/08/15/turtle-soup-trading-strategy/
  20일 신저가를 살짝 하회했다가 그 저가 위로 재탈환(가짜 붕괴 반전) → 매수. 터틀 시스템의
  정반대(돌파 실패 페이드) → `S10_turtle_soup_reversal` 구현.
- **Golden Cross (50/200 SMA)** — https://www.quantifiedstrategies.com/golden-cross-trading-strategy/
  50일 SMA가 200일 SMA를 상향 돌파 — S&P500 1960년 이후 백테스트에서 79% 승률(33건 중
  26건), 다만 원자료 자체가 "신호가 드물고(66년간 33회) buy-and-hold 대비 리스크조정
  수익만 우수, 절대수익은 비슷"이라고 정직하게 명시 → `S11_golden_cross` 구현.

## 2026-07-20 알파 확장 2차 라운드 — 추가 전략 4개
> WebSearch 4회(1회 일시적 오류로 재검색), 전부 신뢰 가능한 교육/퀀트 리서치 사이트
> (StockCharts ChartSchool, QuantifiedStrategies, Quantpedia 등). 인젝션 시도 없음.

- **NR7 (Toby Crabel)** — https://www.quantifiedstrategies.com/nr7-trading-strategy-toby-crabel/,
  https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/narrow-range-day-nr7
  7일 중 최협소 레인지 다음날 그 바의 고점 돌파 매수(Day Trading with Short Term Price
  Patterns & Opening Range Breakout) → `S13_nr7_breakout`.
- **ADX/DMI (Wilder)** — https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/average-directional-index-adx
  +DI가 -DI 상향돌파 + ADX>25(Wilder 원 저서 New Concepts in Technical Trading Systems의
  자체 임계값) → `S14_adx_trend_breakout`. `indicators.adx()` 신규 구현.
- **52주 신저가 + RSI 평균회귀** — https://medium.com/@FMZQuant/rsi-and-52-week-range-based-mean-reversion-quantitative-trading-strategy-c080e6f9abf7
  52주 레인지 하위 10% + RSI(14)<30 결합(단독보다 오탐 감소한다고 명시) → `S15_week52_low_reversal`.
- **월말/월초 효과(Turn-of-Month)** — https://www.quantifiedstrategies.com/turn-of-the-month-trading-strategy/,
  https://quantpedia.com/strategies/turn-of-the-month-in-equity-indexes
  월말 마지막 ~4거래일+월초 첫 ~3거래일 매수가 60년간 존재해온 이상현상이라고 보고,
  단 "최근 10년간 효과 약화 추세"라고 동일 자료가 정직하게 명시 → `S16_turn_of_month`
  (거래일 대신 달력일로 근사 구현 — 룩어헤드 방지를 위해 데이터 범위가 아닌 순수 달력
  속성만 사용).

## 2026-07-20 알파 확장 3차 라운드 — 피보나치 되돌림
- **피보나치 되돌림 61.8%("골든 레이쇼") 반등** — https://alchemymarkets.com/education/indicators/fibonacci-retracement/,
  https://swingfolio.com/blog/fibonacci-pullback-trading-strategy
  스윙 저점→고점 구간의 38.2%~61.8% 되돌림 구간("골든 포켓")에서 61.8% 레벨 위로 재탈환
  시 매수 — 되돌림이 상승추세의 진짜 눌림목인지(고점이 저점보다 나중인지)는 확인하지
  않는 기계적 스크리너식 근사(QUESTIONS.md 기록) → `S17_fibonacci_retracement_bounce`.

## A2 — 시계열 모멘텀
- **Moskowitz, Ooi, Pedersen (2012), "Time Series Momentum", J. Financial Economics.**
  https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2089463
  과거 12개월 초과수익이 향후 수익의 양(+)의 예측변수. 우리 `A2_timeseries_momentum`
  (ROC + MA 필터, 상승 크로스 진입)과 컨셉적으로 일치 — 다만 원 논문은 12개월/월간
  리밸런스, 우리는 90일/일간 신호로 파라미터가 다름(고빈도 변형). Quantpedia 요약도 대조:
  https://quantpedia.com/strategies/time-series-momentum-effect

## A3 — 횡단면 모멘텀
- **Jegadeesh & Titman (1993), 모멘텀 이상현상 원 논문.**
  https://www.semanticscholar.org/paper/Cross-Sectional-and-Time-Series-Determinants-of-Jegadeesh-Titman/3005f14510e08f1a0ec8d22336c766f5acf0d1d6
  3-12개월 포메이션 기간 상위 수익 종목이 이후 3-12개월도 아웃퍼폼, 월평균 초과수익 ~1%.
  전세계·전자산군에서 반복 검증된 가장 견고한 이상현상 중 하나 — CLAUDE.md §7의 "주식
  네이티브, 역사적으로 가장 견고한 주식 이상현상" 서술과 부합. 우리 `A3_cross_sectional_momentum`
  (상위 N 롱, 주기적 로테이션)은 이 문헌의 표준 구현 방식과 일치.

## A1 — 변동성 돌파
- **Turtle Trading System (Donchian channel breakout).**
  https://oxfordstrat.com/coasdfASD32/uploads/2016/01/turtle-rules.pdf (원 룰 사본)
  20일 고점 돌파 진입, ATR 기반 사이징 `Units = (Account × Risk%) / ATR` — 우리 엔진의
  `N = R/s` (s가 ATR 기반 스탑거리)와 사실상 동일한 공식. 스탑은 2 ATR 관행 — 우리는
  `ATR_MULT=2.5` + 2.5% 바닥을 병용(더 보수적). 피라미딩(0.5 ATR마다 추가 진입)은 이번
  구현에 없음 — 스코프 아웃, QUESTIONS.md에 기록.

## C1 — 평균회귀 (대조군)
- RSI 평균회귀에 대한 검색 결과: 단기(2-5일) 지평, 유동성 높은 대형주/지수에서 상대적으로
  강한 근거가 있다는 요약과, 대부분의 공개된 RSI 백테스트가 생존편향·룩어헤드·데이터스누핑에
  취약하다는 경고 둘 다 확인 — 후자가 정확히 우리가 P2에서 룩어헤드 부재를 단위테스트로
  강제한 이유. CLAUDE.md §7의 "평균회귀는 대형주/지수에서 더 유효한 경향" 서술과 방향 일치.
  단일 신뢰 소스(SSRN 특정 논문)로 좁혀지진 않아 이 항목은 방향성 확인 수준으로만 채택.

## C3 — 저변동성 팩터 (대조군)
- **Ang, Hodrick, Xing, Zhang (2006), "The Cross-Section of Volatility and Expected Returns".**
  https://www.researchgate.net/publication/227406432_Idiosyncratic_Volatility_and_the_Cross_Section_of_Expected_Returns
  고유변동성 최상위 분위가 최하위 분위 대비 월 ~1.06%(연 12%+) 언더퍼폼 — CAPM 예측과 반대.
  2009년 후속 연구로 23개 선진시장에서 재현 확인. 우리 `C3_low_volatility`(하위 N 저변동성
  종목 보유)는 이 문헌의 표준 팩터 구현과 일치.

## Group B — 사이징 / 레버리지 / Kelly
- **Kelly criterion, fractional Kelly 실무 컨센서스** (QuantInsti, Quantpedia 등 검증된
  퀀트 블로그 종합). https://blog.quantinsti.com/risk-constrained-kelly-criterion/,
  https://quantpedia.com/beware-of-excessive-leverage-introduction-to-kelly-and-optimal-f/
  Full Kelly는 이론적 성장률은 최대지만 시뮬레이션에서 50-80% 드로다운이 흔함 → 실무는
  1/4~1/2 Kelly 사용이 표준 권고. **CLAUDE.md §8의 결론("정직한 결론... 실무는 ½·¼ 켈리를
  쓴다")과 정확히 일치** — 우리 B3 sweep({0.25,0.5,1.0,1.5,2.0}×)이 이 문헌의 권고 구간을
  포함하도록 설계되어 있음을 재확인.

---
검색 도구 사용 방식: WebSearch(claude.ai 내장) 6회 실행, 전부 사실 요약 결과였고 소스는
SSRN/arXiv/Journal of Financial Economics/피어리뷰 저널/AQR·Quantpedia·QuantInsti(검증된
퀀트 리서치 기관) 위주. "보장 수익"·시그널 판매성 콘텐츠는 결과에 없었고 있었어도 채택하지
않았을 것. 외부 코드는 전혀 다운로드하지 않음 — 전략 로직은 이미 우리 `strategies.py`에
독자 구현되어 있었고, 이번 검색은 사후 검증(우리 구현이 알려진 학술 결과와 방향이 일치하는지
확인) 목적으로만 사용.

## 레짐 판별 규칙 (2026-07-20, CLAUDE.md §8, `data.classify_regime()`)
- ADX<20을 "no meaningful trend"(횡보/chop)로 보는 관행, ADX 25-40을 "tradeable trend"로
  보는 관행, 200일 SMA를 매크로 추세 필터로 쓰는 관행:
  https://blog.pickmytrade.trade/regime-detection-measuring-market-regime-shifts-2026/,
  https://quantmonitor.net/how-to-identify-market-regimes-and-filter-strategies-by-trend-and-volatility/,
  https://quantstrategy.io/blog/combining-adx-and-moving-averages-for-trading-success/
- VIX 200일선 크로스를 변동성 레짐 트리거로 쓰는 관행(우리는 KR에 VIX 상당물이 없어
  20일/100일 실현변동성 비율로 대체): https://volatilitybox.com/research/volatility-regimes-explained/
- (참고, 미채택) HMM 기반 레짐 판별 — 룰 기반이 한계에 부딪히면 다음 후보로 ALPHA_LOG.md
  §4-1에 남겨둠: Yuan & Mitra(SSRN, market regime ID via HMM)
  https://papers.ssrn.com/sol3/Delivery.cfm/SSRN_ID3406068_code3576909.pdf?abstractid=3406068&mirid=1,
  arXiv 2007.14874(hierarchical HMM bull/bear detection) https://arxiv.org/abs/2007.14874
- (참고, 미채택) 시장폭(breadth) 기반 레짐 확인 — 향후 유니버스 전체 데이터 확보 시 오버레이
  후보: https://articles.stockcharts.com/article/arthurhill-2025-08-stocks-above-200-day-expands-tech-consolidates-big-banks-lead/
- 전부 아이디어만 취해 `data.classify_regime()`에 우리 OHLCV 데이터로 독자 재구현, 외부
  코드 다운로드/직접실행 없음. WebSearch 2회 추가 실행, 전부 검증된 퀀트 블로그/SSRN/arXiv.

## 신규 전략 후보 탐색 (2026-07-20, 14시 예약 사이클)
- **오버나이트 수익 이상현상(overnight return anomaly)**: AlphaArchitect(검증된 퀀트
  리서치 기관, https://alphaarchitect.com/trading-costs-wipe-out-the-overnight-return-anomaly/)
  — "거래비용이 오버나이트 이상현상을 상쇄한다"는 결론을 이미 제시. arXiv/academia 추가
  확인: https://www.aeaweb.org/conference/2018/preliminary/paper/ds4hZdf8,
  https://arxiv.org/pdf/2201.00223. 우리 데이터(AAPL/MSFT/SPY)로 직접 원시 스팟체크한 결과
  방향성이 종목마다 뒤집히고 엣지 크기도 비용 대비 미미해 AlphaArchitect의 결론과 일치 —
  ALPHA_LOG.md §3-2에 기각 기록, 외부 코드 실행 없이 우리 데이터로 재검증 완료.
- **인덱스 편입/제외 효과(S&P500 addition/deletion drift)**: ResearchAffiliates
  (https://www.researchaffiliates.com/publications/press-exclusive/1043-nixed-the-upside-of-getting-dumped),
  HBS Working Paper 23-025(Greenwood, "The Disappearing Index Effect",
  https://www.hbs.edu/ris/Publication%20Files/23-025_563e45c6-df92-4d9c-ae05-608d4d0acab1.pdf)
  — 편입 발표~효력일 사이 초과수익, 효력일 이후 반전 패턴 확인. **테스트 보류**: 이 전략은
  point-in-time 편입/제외 "이벤트 날짜" 데이터가 필수인데 `data.get_index_constituents()`는
  현재 구성종목만 반환(과거 이력 없음) — 새 데이터 소스 없이는 정직하게 검증 불가능,
  TASKS.md에 [결정요망]으로 기록(ORB/PEAD와 같은 부류의 제약).
- **섹터 ETF 로테이션**: 기존 A3/C3 로직 재사용(신규 웹서치 아님, 기존 파이프라인 확장) —
  SOURCES.md 새 항목 아님, ALPHA_LOG.md §3-1 참고.

## 신규 전략 후보 탐색 (2026-07-20, 19시 예약 사이클)
- **Pre-Holiday Effect(휴장일 직전 이상현상)**: Quantpedia(검증된 퀀트 리서치 기관,
  https://quantpedia.com/strategies/pre-holiday-effect) — "휴장일 직전 마지막 거래일
  수익률이 평시 평균의 10배 이상"이라는 캘린더 이상현상. `strategies.py`에
  `S18_pre_holiday_effect`로 직접 재구현(외부 코드 미실행) — `S16_turn_of_month`과 동일한
  패턴으로 df.index 자체에서 휴장일 간격을 추론(하드코딩된 휴일 리스트 없이 US/KR 양쪽에
  동일 로직 적용 가능), 우리 데이터로 walk-forward 검증 진행 중(ALPHA_LOG.md §3-5).
- (참고, 미채택) **Day-of-week/Monday effect**: 검색 결과 자체가 "거래비용 반영 시
  사라지는 경우가 많다"고 명시한 불안정한 효과라 우선순위 낮춤, 시도 안 함.
- (참고, 미채택) **Triple witching week 효과**(옵션만기 주간 SPX 평균 -0.53% vs 비만기
  주간 +0.37%): 옵션 시장 메커니즘에 기반한 효과라 옵션 데이터 없이 방향성만 재현 시도가
  타당한지 불확실 — 이번 라운드는 보류, TASKS.md 후속 후보로 기록 검토.

## 신규 전략 후보 탐색 (2026-07-20, 21시 예약 사이클) — 이번엔 새 전략 미채택

Quantpedia 스크리너(https://quantpedia.com/screener) 및 "큰 하루 하락 후 단기 반전" 계열
학술자료(Cox&Peterson 1994, https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1994.tb04428.x;
End-of-Day Reversal, Baltussen/Da/Soebhag, https://www3.nd.edu/~zda/EOD.pdf) 검색 — **결론:
이번 라운드는 새 전략을 추가하지 않음**. 이유:
1. "큰 하루 하락 후 단기 반전"류는 이미 있는 C1_mean_reversion(RSI<30)/
   S10_turtle_soup_reversal(가짜 붕괴 반전)/S15_week52_low_reversal와 신호 로직이 상당히
   겹쳐 "새 전략"이라 부르기 애매함(중복 실험 방지, CLAUDE.md §2 취지).
2. Cox&Peterson 원 논문 자체가 "유동성 효과(bid-ask bounce)가 원인이지 과잉반응 교정이
   아니다"라고 명시 — 오히려 "큰 하락 종목은 장기적으로 계속 저조하다"는 반대 방향 증거도
   같이 제시해, 신뢰도가 애매한 상태.
3. End-of-Day Reversal은 장마감 직전 시간대 단위 효과라 일봉 데이터로는 근사가 안 됨(분당
   데이터 필요 — ORB와 같은 데이터 제약, TASKS.md 기존 [결정요망] 항목과 동일 부류).
4. 남은 유력 후보(품질/발생액 팩터, 공매도 스퀴즈, 애널리스트 추정치 모멘텀)는 전부
   펀더멘털/공매도/애널리스트 데이터가 필요 — `data.py`는 OHLCV 전용이라 확장 없이는
   불가능(TASKS.md 기존 [결정요망]과 동일 제약).

CLAUDE.md §2 "테스트할 만한 게 없으면 그냥 넘어가도 좋다"는 사용자 지시에 따라 억지로
새 전략을 만들지 않고 이번 사이클은 여기서 마무리 — 대신 §0 지시 2번(기존 전략 파라미터
검증)에 시간을 더 투입.

## Double Bottom 패턴 인식 (2026-07-22, 신규 전략 S19_double_bottom_breakout)

웹서치: "algorithmic double bottom head and shoulders pattern detection daily price
data pivot points quant strategy" — QuantConnect(Head & Shoulders TA Pattern Detection,
https://www.quantconnect.com/research/15603/head-amp-shoulders-ta-pattern-detection/),
iQuant(Double Bottom Pattern - A Systematic Approach,
https://www.iqquant.com/post/double-bottom-pattern-a-systematic-approach), Medium(Algorithmic
Head and Shoulders Detection and Trading In Python,
https://medium.com/@minkeliu_29243/the-head-and-shoulders-pattern-in-technical-analysis-48cbca1ca9ea)
등 다수 소스가 "pivot point(국소 고점/저점) 탐지 → 목선(neckline) 정의 → 돌파 확인" 구조를
표준으로 소개. 아이디어(피벗 기반 탐지 + 목선 돌파 진입)만 취해 우리 OHLCV로
`strategies.double_bottom_breakout`에 직접 재구현(외부 코드 미실행) — 피벗 탐지를
룩어헤드 없이 인과적(causal)으로 재설계한 것이 우리 구현 고유 부분(원 소스들은 대부분
전체 시계열에 한 번에 scipy.signal.argrelextrema 류를 적용해 백테스트하는데, 그건
피벗 확정에 필요한 미래 데이터를 미리 아는 셈이라 그대로 쓰면 룩어헤드가 됨). 헤드앤숄더는
이번 라운드에 미채택(더블바텀보다 조건이 복잡해 후속 후보로 TASKS.md에 남김).

## Inverse Head & Shoulders 패턴 인식 (2026-07-24, 신규 전략 S20_inverse_head_and_shoulders)

웹서치: "algorithmic head and shoulders pattern detection pivot points quant trading
neckline breakout systematic" — QuantConnect(Head & Shoulders TA Pattern Detection,
https://www.quantconnect.com/research/15603/head-amp-shoulders-ta-pattern-detection/),
QuantInsti(Head And Shoulders Pattern, https://blog.quantinsti.com/head-shoulders-pattern/),
paperswithbacktest(Head and Shoulders Chart Pattern in Technical Analysis,
https://paperswithbacktest.com/wiki/head-and-shoulders-chart-pattern-technical-analysis) 등
다수 소스가 "5점 pivot 구조(왼쪽어깨-목선점1-머리-목선점2-오른쪽어깨) 탐지 → 목선 돌파
확인" 구조를 표준으로 소개. 이 프로젝트는 롱온리라 하락반전형(head and shoulders top)
대신 상승반전형인 **역헤드앤숄더(inverse head and shoulders)**를 구현 — 아이디어(5점
피벗 구조 + 목선 돌파)만 취해 우리 OHLCV로 `strategies.inverse_head_and_shoulders_
breakout`에 직접 재구현(외부 코드 미실행). `double_bottom_breakout`(S19)의 2점(저점-
저점) 상태머신을 5점으로 확장한 것이 우리 구현 고유 부분 — 피벗 탐지의 인과성(룩어헤드
없음) 설계는 S19와 동일 원칙 그대로 적용.

## Shiller CAPE 데이터 (2026-07-26, letf 전략9 밸류에이션+낙폭+VIX)

`http://www.econ.yale.edu/~shiller/data/ie_data.xls` — Robert Shiller(Yale, "Irrational
Exuberance" 저자) 본인 홈페이지가 공식 배포하는 원자료(CLAUDE.md §4 신뢰 소스: 학계
공식 데이터). 데이터(비밀키·계정 정보 없는 공개 CSV/XLS)만 받아서 우리 코드
(`letf_data.fetch_shiller_cape`)로 직접 파싱 — 외부 코드 실행 없음. 다운로드 시점
기준 데이터가 2023-09까지만 채워져 있음(그 이후 미갱신 구간 발견) — `letf_strategies.
_cape_percentile`이 `.loc[:date]`로 point-in-time 슬라이스하는 구조라 별도 처리 없이도
2023-09 이후 날짜는 자동으로 "마지막 실측 CAPE를 계속 사용"하는 동작이 됨(의도된
근사, ALPHA_LOG.md §7 갱신분 참고).

## 시가총액 상위 15개 종목 선정 (2026-07-27, DCA/9Sig 배치 §7-5 확장)

웹서치: "top 15 largest companies by market cap July 2026" — 결과가 소스마다 순위·
구성이 미세하게 다르고 첫 소스(Motley Fool 요약)엔 시가총액이 내림차순이 아닌 등
내부 불일치가 보여 단일 소스로 확정하지 않고 3곳을 교차확인(CLAUDE.md §4 신뢰 소스
원칙, 비밀키·계정·포트폴리오 정보 없는 순수 공개 랭킹 검색):
- The Motley Fool, "The Largest Companies by Market Cap in July 2026"
  (https://www.fool.com/research/largest-companies-by-market-cap/)
- StockTitan, "Largest Companies by Market Cap — July 2026"
  (https://www.stocktitan.net/rankings/companies-market-cap)
- Visual Capitalist, "Ranked: The World's 50 Most Valuable Companies"
  (https://www.visualcapitalist.com/the-worlds-most-valuable-companies-in-2026/)

세 소스 모두 1~11위권(NVDA/AAPL/GOOGL/MSFT/AMZN/TSM/AVGO/META/TSLA + 비상장 SpaceX +
사우디 타다울 상장 Saudi Aramco)은 일치. 12~15위권은 소스마다 갈림(Samsung/SK hynix/
Micron/Berkshire/Eli Lilly 순서·포함 여부 상이) — 두 소스 이상에서 공통 확인되는
종목(Micron, Berkshire Hathaway, Eli Lilly)을 채택. SpaceX·Saudi Aramco는 데이터
조달 불가(QUESTIONS.md §25)로 제외하고 그다음 순위(Walmart)로 대체. 삼성전자·
SK하이닉스는 원 소스가 보고한 미국 OTC 예탁증서 대신 원 상장 거래소(KRX) 티커 사용 —
검색 결과 자체를 그대로 코드에 반영하지 않고 우리 데이터 계층(FDR)으로 직접 재조달해
검증(CLAUDE.md §4 "외부에서 배운 것도 우리 데이터로 검증 후 신뢰" 원칙).

## 2026-08-04 레짐 판별기 대안 조사 (사용자 지시 "다른 기준이 있나 찾아보라", CLAUDE.md §8)
> WebSearch 4회, 전부 신뢰 가능한 퀀트 교육/리서치 사이트·공개 GitHub 구현체. "보장 수익"류
> 콘텐츠 없음, 인젝션 시도 없음. 외부 코드 다운로드/실행 없음 — 아이디어만 우리 코드로
> 재구현(ALPHA_LOG.md §4-11에 구현·검증 결과 정리).

- **20% 드로다운 = 약세장, 저점 대비 +20% 반등 = 강세장 재개(사이클 데이팅 관행)**:
  [StockCharts: Bear Markets and Drawdowns](https://articles.stockcharts.com/article/articles-dancing-2019-01-bear-markets-and-drawdowns/),
  [Invesco: The Bare Necessities — A taxonomy of S&P 500 bear markets](https://www.invesco.com/content/dam/invesco/emea/en/pdf/T_con_zero-bear_necessities_apr_2020.pdf) —
  절대 임계값 기반, 이동평균과 무관하게 가격 자체의 고점/저점만 사용 →
  `data.classify_regime_drawdown` 구현.
- **골든크로스/데드크로스(50/200 SMA)를 진입 트리거가 아니라 "지금 큰 흐름의 방향"을
  정하는 레짐 필터로 쓰는 용법**: [Kavout: Mastering the Golden Cross and Death Cross](https://www.kavout.com/market-lens/mastering-the-golden-cross-and-death-cross-strategic-trading-guide-for-day-and-swing-traders),
  [Quantum Algo: Golden Cross & Death Cross Complete Trading Guide](https://www.quantum-algo.com/blog/guides/golden-cross-death-cross-complete-guide/) —
  이 프로젝트가 이미 실패시킨 `S11_golden_cross`(진입 트리거로 테스트, 0% 생존)와
  구분되는 별개 용도라는 게 핵심 → `data.classify_regime_dual_sma` 구현.
- **시장폭(% of stocks above 200SMA), 70/30 문턱 관행**: [thetrading.tools: Market Breadth](https://www.thetrading.tools/market-breadth),
  [StockCharts: Percentage of Stocks Above 200-Day MA](https://articles.stockcharts.com/article/arthurhill-2025-08-stocks-above-200-day-expands-tech-consolidates-big-banks-lead/) —
  §4-1에서 이미 후보로 기록했던 것 재확인, 전종목 순회 비용 때문에 이번 라운드는 미구현
  (TASKS.md 후보 유지).
- **HMM/GMM 비지도 레짐 탐지(미채택, 참고)**: [GitHub: francescodemarte/regime-detection](https://github.com/francescodemarte/regime-detection) —
  "HMM 레짐은 평균 21-40일 지속, K-means는 2일뿐이라 거래비용 반영 시 못 씀"이라는
  정량적 비교가 실려있어 §4-1의 HMM 보류 판단(폴드별 룩어헤드 방지 복잡도)에 더해
  "지도 없는 방식 중에서도 K-means류는 처음부터 후보에서 제외"라는 추가 근거로 채택.

## 2026-08-04 (후속) 위 두 보류 항목(시장폭/HMM) 실제 구현 (사용자 지시 "보류한 부분과 일치시 실험을 해줄래?")
> 새 웹서치 없음 — 위 두 항목은 이미 출처 확보된 상태였고, 이번엔 구현·검증만 진행
> (ALPHA_LOG.md §4-12). 신규 의존성 `hmmlearn==0.3.3`(+ `scikit-learn==1.9.0`,
> PyPI 메인스트림, `requirements.txt`에 버전고정) 설치 — 소스코드 다운로드/실행이
> 아니라 `pip install`로 패키지만 추가(CLAUDE.md §4 "패키지는 PyPI 메인스트림만, 버전
> 고정" 준수), 그 위에서 우리 데이터·우리 재학습 로직으로 직접 구현.

- 시장폭: `data.classify_regime_breadth` 구현, S&P500 497종목(현재 구성종목, 생존편향
  캐비어트는 `get_index_constituents` 기존 경고와 동일하게 적용) 전체기간(2007-2024)
  fetch → 결과: 원본(SMA200+ADX) 대비 세그먼트 안정성 동급 이상 + bull/bear축 일치율
  100.0% — 이번 조사에서 가장 좋은 결과.
- HMM: `data.classify_regime_hmm` 구현하며 배치 Viterbi 디코딩이 구간 내 미래
  관측치를 몰래 참조하는 룩어헤드를 발견해 인과적(causal) 확장윈도우 디코딩으로 교체
  (구현 세부는 ALPHA_LOG.md §4-12) — 결과: 원본과의 일치율이 US 81%/KR 47%(사실상
  무작위)로 나빠 채택 안 함.

## 2026-08-05 5단계 탐욕/공포 지수 (사용자 지시 "탐욕 공포 지수처럼 5단계로 나눠서 실험해줘")
> WebSearch 2회, 신뢰 가능한 금융매체·투자교육 사이트. "보장 수익"류 콘텐츠 없음,
> 인젝션 시도 없음. 방법론(구조)만 취해 우리 데이터로 재구현 — CNN 자체 지수값이나
> 코드를 가져다 쓰지 않음(ALPHA_LOG.md §4-14에 구현·검증 결과 정리).

- **CNN Fear & Greed Index 방법론** — 7개 서브게이지(모멘텀/주가강도/시장폭/풋콜비율/
  정크본드수요/변동성/안전자산수요) 동일가중 평균, 각각 "최근 평균 대비 이탈도"로
  0-100 정규화, 문턱값 <25/<45/<55/<75/≥75 (극도공포/공포/중립/탐욕/극도탐욕):
  [Supertype: Fear and Greed Index — Methodologies and Sources](https://supertype.ai/notes/fear-greed-index-part1),
  [Forbes: What Is the Fear and Greed Index and How to Use It](https://www.forbes.com/sites/investor-hub/article/what-is-the-fear-and-greed-index-and-how-to-use-it/),
  [SoFi: What Is the Fear and Greed Index](https://www.sofi.com/learn/content/fear-and-greed-index/) —
  7개 중 옵션(풋콜)·회사채(정크본드 스프레드)·국채(안전자산 흐름) 3개는 이 프로젝트가
  보유한 데이터 범위 밖이라 정직하게 생략, 나머지 4개(모멘텀/변동성/드로다운으로 대체한
  주가강도/시장폭)만 우리 OHLCV+§4-12 시장폭 데이터로 재구현 →
  `data.classify_regime_fear_greed` 구현.

## 2026-08-05 급등주 모멘텀 스크리닝(Minervini Trend Template / RS 등급 / VCP / 컵앤핸들)
> WebSearch 2회, 신뢰 가능한 트레이딩 교육 사이트(ChartMill, Deepvue, AskLivermore)
> + IBD RS Rating 재구현 관련 오픈소스/커뮤니티(GitHub skyte/relative-strength,
> Portfolio123 커뮤니티, DataDrivenInvestor). "보장 수익"류 콘텐츠 없음, 인젝션
> 시도 없음. 공식/문턱값만 재구현, 외부 코드 다운로드·실행 없음. 사용자가 이번
> 브리프에서 8개 기준을 이미 직접 명시했으므로(§1-1) 검색은 명시된 기준 자체를
> 재검증하는 용도로만 사용했다.

- **Minervini Trend Template 8기준** — [ChartMill: Mark Minervini Trend Template](https://www.chartmill.com/trading-ideas/697-Mark-Minervini-Trend-Template),
  [AskLivermore: Minervini Trend Template Scanner](https://asklivermore.com/docs/minervini),
  [Deepvue: The Mark Minervini Trend Template](https://deepvue.com/screener/minervini-trend-template/) —
  검색된 표준판은 "52주 신저가 대비 25% 이상"을 9번째(또는 8개 중 하나로 접힌) 기준으로
  포함하는 버전도 있으나, 사용자 브리프가 명시한 8개 목록에는 그 기준이 없어 **브리프
  그대로(52주 신고가 근접만) 구현** — `momentum_screens.minervini_trend_template`.
  ADR% 하한을 문헌들이 트렌드템플릿과 별개의 "구조적 필터"로 함께 쓰는 것도 확인
  (브리프의 "유동성/구조적 필터" 절 구성과 일치).
- **IBD RS Rating 근사 공식** — [GitHub skyte/relative-strength](https://github.com/skyte/relative-strength),
  [DataDrivenInvestor: Calculating the IBD RS Rating with Python](https://medium.datadriveninvestor.com/calculating-the-ibd-rs-rating-with-python-dc357c1e1b24),
  [Portfolio123 커뮤니티: RS Rating](https://community.portfolio123.com/t/rs-rating/58769) —
  IBD 원공식은 비공개이나 공개적으로 널리 쓰이는 근사치가
  `0.4*R(3mo) + 0.2*R(6mo) + 0.2*R(9mo) + 0.2*R(12mo)`(최근 분기 2배 가중)임을
  복수 소스에서 확인 → `indicators.rs_rating_percentile` 그대로 채택, 매일 유니버스
  cross-sectional percentile(0-100)로 변환해 브리프의 "상위 30%(RS 70+ 근사)"에
  대응.
- **손절 -7~8%/ADR 기반 사이징** — 위 Minervini 소스들이 공통적으로 "매수가 대비
  -7~8% 손절"을 명시(원저서 "Trade Like a Stock Market Wizard"의 핵심 규칙으로
  자주 인용됨) — 사용자 브리프의 고정 손절 범위와 일치, 그대로 채택.
  컵앤핸들(O'Neil "How to Make Money in Stocks")은 이번엔 별도 웹검색 없이 이미
  잘 알려진 5단계 구조(좌측고점→저점→우측고점 회복→얕은 핸들→피벗돌파)를 그대로
  기하학적 휴리스틱으로 재구현 — 정확한 인식 로직은 브리프가 명시적으로 "범위
  밖/스윕으로 결정"이라 판단, 벤더별 정확한 임계값 비교는 생략(QUESTIONS.md 기록).
