# ARCHITECTURE.md — 구조 결정 기록

> `CLAUDE.md` §5(2026-07-20 개정)에 따라 아키텍처는 더 이상 고정 규칙이 아니다. 이 파일은
> 지금까지 어떤 구조를 택했고 왜인지, 그리고 구조가 자유로워도 결과가 비교 가능하도록
> 강제하는 공통 스키마를 기록한다.

## 1. 현재 구조 결정: 기존 5-6파일 구조 유지

**결정**: `data.py / indicators.py / strategies.py / engine.py / tournament.py /
walkforward.py` 구조를 그대로 유지한다. 처음부터 다시 설계하지 않는다.

**근거**:
- 이미 128개 유닛테스트가 이 구조를 전제로 통과하고 있고, `walkforward.py`가 21개 전략×
  2시장×14폴드 롤링 검증을 실제로 완주한 실적이 있다 — 검증된 파이프라인을 깨는 리스크
  대비 얻는 이득이 불명확하다.
- 이번 방향 전환(고정값→실험변수, 승률→E[R], 켈리/레버리지 제거)은 전부 **파라미터·판정
  로직 수준의 변경**이지 데이터 흐름 자체를 바꿀 필요가 없다(`data.py`가 표준 스키마로
  넘겨주면 `strategies.py`가 신호를 내고 `engine.py`가 체결·사이징을 시뮬레이션하는 흐름은
  그대로 유효).
- 유일하게 구조적으로 늘어나는 축은 "같은 전략을 스탑폭×RR×베팅비율×진입방식(올인/분할)
  조합별로 여러 번 돌린다"는 것인데, 이는 기존 `engine.backtest_single_name()`을 다른
  파라미터로 여러 번 호출하는 것으로 충분히 수용 가능 — 새 모듈이 필요 없다.

**재검토 조건**: 만약 (a) 분당/시간당 데이터를 실제로 다루게 되거나, (b) 레짐별 전략
스위칭이 여러 데이터 소스(뉴스·이벤트 등)를 실시간으로 합성해야 하는 수준으로 커지면,
그때 별도 모듈 분리를 다시 검토한다 — 지금 시점엔 조기 추상화로 판단해 보류.

## 2. 통일 결과 스키마

구조를 자유롭게 바꾸더라도 아래 필드명은 모든 실험 결과 출력(CSV/로그/`ALPHA_LOG.md`)에서
동일하게 유지한다 — `ALPHA_LOG.md` §0과 동일 정의:

```
strategy, source, market, symbol_or_sector, bar_unit, period, regime,
stop_rule, rr, risk_pct, entry_style, n_oos, expected_return_pct_of_principal,
expected_return_R, min_sample_ok, verdict, notes
```

- `entry_style`: `all_in`(올인) 또는 `scaled`(분할 진입, 몇 회에 걸쳐 나눴는지 `notes`에 기록)
- `expected_return_pct_of_principal`: **주 지표(2026-07-21, 사용자 결정)** — 트레이드 1회당
  기대수익률을 원금 대비 %로 환산(`expected_return_R * risk_pct`). 서로 다른 스탑/RR
  조합이라도 "원금이 몇 % 늘고 줄었는가"로 직접 비교 가능.
- `expected_return_R`: 보조 지표 — 확률가중 평균 R-multiple(risk_pct 무관)
- `verdict`: `생존` / `참고용(표본부족)` / `실패` 세 값만 사용

## 3. 모듈별 역할 (변경 없음, 참고용)

- `data.py` — US/KR OHLCV 통합, 표준 스키마, 캐시, point-in-time 유니버스 스크리닝, 비용 상수.
- `indicators.py` — 순수 함수형 기술지표(룩어헤드 없음).
- `strategies.py` — 신호 생성기(`SINGLE_NAME`/`CROSS_SECTIONAL` 딕셔너리로 등록).
- `engine.py` — 체결 시뮬레이션(비용·스탑·사이징), 지표 계산.
- `tournament.py` — 전략×시장×레짐 3-스냅샷 토너먼트(참고용, 2022-2024).
- `walkforward.py` — 다중폴드 롤링 walk-forward(1차 신뢰 결과), 21개 이상 전략 순회.
- `dashboard.py` — CSV 결과를 읽어 HTML 대시보드 생성.

## 4. 이번 라운드에서 바뀌는 것 (구조는 그대로, 로직만 교체)

- `engine.py`: 판정 로직을 승률-vs-p*+이항검정에서 E[R] 랭킹+최소표본 방어선으로 교체.
  레버리지(B1)/켈리(B3) 사이징 오버레이 제거, 베팅비율 순수 sweep + 올인/분할진입 축 추가.
- `strategies.py`: 스탑폭/RR을 함수 파라미터로 이미 받고 있었으므로(예:
  `_atr_stop_long`, `rr` 인자) 이를 고정 기본값 대신 실험 그리드로 순회하도록 호출부만 확장.
  "더 좋은 기회로 교체" 청산 로직 신규 추가.
- `walkforward.py`: 폴드 생존 판정 함수(`_verdict`)를 E[R] 기준으로 교체, 결과 CSV에
  §2 통일 스키마 필드 추가.

## 5. [2026-07-21, 사용자 지시] 포트폴리오 레벨 공유자본 엔진 — `engine.backtest_portfolio`

**문제**: 기존 파이프라인(`backtest_single_name` + 종목별 트레이드 사후 풀링)은 종목마다
독립된 무제한 계좌를 가진 것처럼 가정한다 — 여러 종목이 동시에 신호를 낼 때 이미 다른
포지션에 묶인 자본을 고려하지 않고 베팅비율(risk_pct)을 계속 총자산 기준으로 계산해왔다.

**해결**: `engine.py`에 `backtest_portfolio(universe, signals, market, ...)` 신규 추가 —
여러 종목의 신호를 날짜순으로 병합해 순회하며 하나의 공유 `cash`(가용 현금) 풀을 관리,
`risk_dollars = cash * risk_pct`로 사이징(총자산이 아니라 그 시점 가용 현금 기준). 기존
`backtest_single_name`(종목별 독립)은 하위호환·단일종목 실험용으로 그대로 유지 — 신규
함수 추가 방식으로 기존 코드/테스트를 깨지 않음.

**구현 시 발견한 버그(중요)**: 첫 구현은 "그날의 모든 청산 처리 → 그날의 모든 신규진입
처리" 순서로 날짜별 루프를 짰는데, 이는 `backtest_single_name`의 while-루프 의미론과
다르다 — 원본은 한 심볼이 "그 bar 시작 시점에 flat"일 때만 진입을 검토하므로, 같은 bar에
청산과 재진입이 동시에 일어날 수 없다. 새 구현은 청산으로 방금 flat이 된 심볼을 같은 날
바로 재진입시켜버려서(single_name이라면 불가능한 타이밍) 트레이드 수·E[R]이 미묘하게
달라지는 버그가 있었다 — 실데이터 스모크테스트(단일종목 backtest_portfolio vs
backtest_single_name 트레이드 목록 diff)로 발견, "그날 시작 시점에 flat이었던 심볼만
진입 후보"로 스냅샷을 떠서 수정. 수정 후 risk_pct가 작아 현금이 실질적으로 제약이 안 되는
케이스(예: 10종목·1% 베팅)에서는 두 엔진이 트레이드 단위로 완전히 일치함을 확인
(`test_portfolio_single_symbol_matches_backtest_single_name` 등, `test_engine.py`).

**파이프라인 반영**: `walkforward.py`의 single-name 폴드 루프와 `tournament.py`의
`run_single_name_cell`(Group A) 둘 다 `backtest_single_name`+`_blend_equity_curves` 조합
에서 `backtest_portfolio` 단일 호출로 교체 완료 — 이제 대시보드 01 엣지 매트릭스와
walk-forward 생존 판정 전부가 공유자본 기준 결과를 반영한다. Group B(사이징 sweep)는
아직 예전 방식(단일 승자 전략의 트레이드를 risk_pct 불변성으로 부트스트랩 재사용)을
유지 — 공유자본 맥락에서는 그 불변성 가정이 근사치가 됨(QUESTIONS.md §16-3), 정밀화는
TASKS.md 후속 항목.

## 6. [2026-07-26, 사용자 지시] `letf_*.py` — 레버리지 ETF 자산배분/로테이션 서브프로젝트 (별도 모듈군)

**배경**: 사용자가 기존 개별종목 스크리닝(S1-S20, R-multiple/스탑 기반) 토너먼트와는
성격이 다른 요청을 함 — TQQQ/QLD/QQQ 등 **레버리지 ETF의 자산배분·로테이션 전략**
(200일선 필터, HFEA, 9Sig, 듀얼모멘텀, 무한매수법 등) 9종. 이들은 개별 트레이드의
스탑/RR이 아니라 **일별 목표비중(weights)이 시간에 따라 바뀌는 연속 포지션**이라
`engine.py`(스탑거리 s, R-multiple, `backtest_single_name`)의 트레이드 단위 모델이
자연스럽게 맞지 않는다.

**결정**: 기존 5-6파일 구조를 억지로 재사용하지 않고 `letf_data.py`(total-return 데이터,
`data.py`와 별도 캐시 — `data.py`는 스탑 시뮬레이션용 배당 미반영 Close가 표준이라
`Adj Close` total return과 섞으면 안 됨) / `letf_engine.py`(일별 weights → NAV,
회전율 기반 거래비용) / `letf_metrics.py`(CAGR/MDD/변동성/연도별수익률/5년 롤링
최악·최선) / `letf_strategies.py`(전략 1,2,4,5,6,7,8,9 구현) / `letf_run.py`(배치
실행 + CSV + 차트) 5개 신규 파일로 분리. `data.py`/`engine.py`/`strategies.py`는
전혀 건드리지 않음 — 기존 179+ 유닛테스트 영향 없음.

**결과 스키마 예외**: `ALPHA_LOG.md` §0의 통일 스키마(`stop_rule`/`rr`/`n_oos`/
`expected_return_R` 등)는 트레이드 단위 전략을 전제로 한다 — 자산배분 전략에는 "1회
트레이드"라는 단위 자체가 없어(로테이션은 몇 년에 한 번 발생) 억지로 끼워 맞추면
의미가 왜곡된다. 대신 사용자가 이 요청에서 직접 지정한 스키마(`전략명 / 기간 / CAGR /
누적수익률 / MDD` + 변동성/5년롤링 등)를 그대로 쓰고, `ALPHA_LOG.md` §7에 별도 표로
기록 — §0 스키마와 병렬로 존재하는 "허용된 예외"로 문서화한다(CLAUDE.md §5의 "결과
스키마 통일" 요구는 같은 성격의 실험끼리 비교 가능해야 한다는 취지이지, 성격이 다른
두 프레임워크를 억지로 같은 표에 넣으라는 뜻은 아니라고 해석 — QUESTIONS.md에 확인
요망으로 기록).

**체결 컨벤션 근사**: 데이터가 종가(Adj Close) 단일가라 "다음날 시가 체결"을 문자
그대로 재현할 수 없어, 신호 확정일 종가 기준으로 다음 거래일 종가~종가 수익률부터
반영하는 방식으로 근사(`letf_engine.py` 헤더 주석 참고, 룩어헤드는 없음). 실제 시가
데이터가 필요해지면 `data.py`의 비조정 OHLC와 결합하는 방향으로 확장 가능.
