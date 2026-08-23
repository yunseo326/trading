"""
momentum_screens.py — 2026-08-05 (사용자 지시): 급등주(모멘텀) 스크리닝 +
ADR 기반 포지션 사이징.

브리프의 3개 축을 구현한다:

  0) 국면 판단 — 지수 vs 200일 SMA (`regime_index_above_sma200`).
  1) 스크리닝 로직 3종, 각각 독립적으로 실험 가능("1-1,1-2,1-3 각각 실험"):
       1-1 Minervini Trend Template (8개 전부 충족 + RS등급 상위 30%)
       1-2 컵앤핸들 (기하학적 휴리스틱)
       1-3 VCP (기존 strategies.vcp_breakout 로직을 독립 스크린으로 재노출,
           거래량 확인 방식 2종 축 추가)
     + 유동성/구조적 필터(거래대금 하한/ADR 상하한/주가 하한)를 위 3개
     스크린 어디에나 공통으로 얹을 수 있는 `liquidity_structural_filter`.
  3) 포지션 사이징 — ADR 기반 동적 손절(stop% = ADR% * k) vs 고정 -7~8%
     손절을 "같은 실행에 섞지 말 것"이라는 사용자 지시에 따라 완전히 분리된
     두 함수(`apply_adr_stop` / `apply_fixed_stop`)로 구현. 단일종목 상한/
     포트폴리오 히트 상한은 engine.backtest_portfolio의
     single_name_cap_pct/portfolio_heat_cap_pct로, 베팅비율/올인·분할진입은
     risk_pct/entry_tranches로 이미 노출되어 있어 이 모듈에서는 신호만
     생성하고 사이징은 엔진 호출부(런너)에서 파라미터로 넘긴다.

설계 원칙(ARCHITECTURE.md §5 연장): 신호 생성기는 strategies.py의
SINGLE_NAME 인터페이스(entry: 0/1, stop_price: NaN-or-float)를 그대로
따르되, "패턴 탐지"와 "손절폭 결정"을 별도 단계로 분리했다 — 사용자가
스탑 규칙을 별도 실험 축으로 명시했기 때문에, 스크린 함수는 stop_price 없이
entry(+진단용 pivot_price)만 반환하고, `apply_adr_stop`/`apply_fixed_stop`이
그 위에 stop_price를 채워 넣어 engine.backtest_portfolio가 바로 소비할 수
있는 완전한 signals 딕셔너리를 만든다.

컵앤핸들 탐지: "정확한 진입 트리거 정의(피벗 돌파 기준가, VCP 패턴 인식
로직)는 의도적으로 범위 밖 — 파라미터 탐색으로 추후 결정"이라는 사용자
브리프에 따라, 여기 구현은 하나의 합리적 파라미터화된 휴리스틱이며 정확한
경계값은 백테스트 스윕으로 결정한다. 전 구간을 파이썬 루프로 스캔하지 않고
rolling min/max(+shift로 구간을 뒤로 이동)만으로 완전히 벡터화했다 — 500개
종목 x 18년 일봉을 여러 파라미터 조합으로 반복 스윕해야 하므로 성능이
스크린 채택 가능성 자체를 좌우한다(순수 파이썬 window-scan은 종목당 O(n x
lookback)로 스윕 규모에서 비현실적).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import data as dt
import indicators as ind

TRADING_DAYS_PER_YEAR = 252


# --------------------------------------------------------------------------- #
# 0. 국면 판단 — 지수 vs 200일 SMA
# --------------------------------------------------------------------------- #

def regime_index_above_sma200(index_df: pd.DataFrame, period: int = 200) -> pd.Series:
    """지수 종가 > 200일 SMA일 때만 True(강세 국면, 진입 허용). 단순 2-상태
    게이트 — data.classify_regime*의 ADX/HMM/breadth 버전과 달리 이 브리프가
    명시적으로 요청한 "지수 vs 200일 이평선" 그 자체만 구현한다."""
    sma = index_df["close"].rolling(period).mean()
    return (index_df["close"] > sma).reindex(index_df.index).fillna(False)


# --------------------------------------------------------------------------- #
# 유동성 / 구조적 필터 (모든 스크린에 공통 적용 가능)
# --------------------------------------------------------------------------- #

def liquidity_structural_filter(
    df: pd.DataFrame,
    min_avg_dollar_vol: float = 20_000_000.0,
    adr_low_pct: float | None = None,
    adr_high_pct: float | None = None,
    price_floor: float = 5.0,
    dollar_vol_lookback: int = 20,
    adr_lookback: int = 20,
) -> pd.Series:
    """일평균 거래대금 하한 + ADR% 상/하한(둘 다 None이면 미적용) + 주가
    하한(페니스톡 제외). 거래대금은 indicators.dollar_volume_ma가 이미
    1바 shift되어 있어(오늘 체결가 결정에 어제까지의 유동성만 사용) 룩어헤드
    없음; ADR%는 당일 자기 바의 H/L까지 포함해 신호 확정 시점(당일 종가)
    기준 정보만 사용(다른 지표들과 동일 관례, 모듈 docstring 참고)."""
    dollar_vol = ind.dollar_volume_ma(df, period=dollar_vol_lookback)
    adr = ind.adr_pct(df, period=adr_lookback)
    ok = (df["close"] >= price_floor) & (dollar_vol >= min_avg_dollar_vol)
    if adr_low_pct is not None:
        ok &= adr >= adr_low_pct
    if adr_high_pct is not None:
        ok &= adr <= adr_high_pct
    return ok.fillna(False)


# --------------------------------------------------------------------------- #
# 1-1. Minervini Trend Template + RS 등급
# --------------------------------------------------------------------------- #

def minervini_trend_template(
    universe: dict[str, pd.DataFrame],
    rs_top_pct: float = 0.30,
    high_52w_max_off_pct: float = 0.25,
    sma_slow_rising_lookback: int = 21,
) -> pd.DataFrame:
    """8개 기준 전부 충족 시 True인 날짜 x 종목 bool 패널:
      1. close > SMA50   2. close > SMA150   3. close > SMA200
      4. SMA50 > SMA150  5. SMA150 > SMA200
      6. SMA200가 `sma_slow_rising_lookback`(기본 21거래일=~1개월) 전보다 상승
      7. 52주(252거래일) 신고가 대비 `high_52w_max_off_pct` 이내
      8. RS 등급 percentile이 상위 `rs_top_pct` 이내 (indicators.rs_rating_percentile,
         "동일 시점 유니버스 전체" 기준 cross-sectional 랭킹 — IBD RS 70+ 근사)
    전부 rolling/shift 기반이라 룩어헤드 없음(각 날짜는 그 시점까지의 데이터만 사용)."""
    close = dt.close_panel(universe)
    sma50 = close.rolling(50).mean()
    sma150 = close.rolling(150).mean()
    sma200 = close.rolling(200).mean()
    sma200_rising = sma200 > sma200.shift(sma_slow_rising_lookback)
    high_252 = close.rolling(252).max()
    off_high_pct = close / high_252 - 1  # <= 0, 0 = 신고가
    rs_pct = ind.rs_rating_percentile(close)
    rs_threshold = 100 - rs_top_pct * 100

    passed = (
        (close > sma50) & (close > sma150) & (close > sma200)
        & (sma50 > sma150) & (sma150 > sma200)
        & sma200_rising
        & (off_high_pct >= -high_52w_max_off_pct)
        & (rs_pct >= rs_threshold)
    )
    return passed.fillna(False)


def minervini_trend_template_entries(
    universe: dict[str, pd.DataFrame],
    rs_top_pct: float = 0.30,
    high_52w_max_off_pct: float = 0.25,
    sma_slow_rising_lookback: int = 21,
    pivot_period: int = 20,
    vol_mult: float = 1.5,
) -> dict[str, pd.DataFrame]:
    """Trend Template 통과 + 피벗 돌파(최근 `pivot_period`일 고가 상향 돌파,
    거래량 `vol_mult`배 이상 — "정확한 피벗 기준가는 스윕으로 결정" 브리프에
    따른 기본 진입 트리거)를 종목별 SINGLE_NAME 스타일 signals 딕셔너리로
    변환. stop_price는 여기서 채우지 않는다(apply_adr_stop/apply_fixed_stop이
    별도 담당 — 모듈 docstring 참고)."""
    passed = minervini_trend_template(universe, rs_top_pct, high_52w_max_off_pct,
                                      sma_slow_rising_lookback)
    out = {}
    for sym, df in universe.items():
        if sym not in passed.columns:
            continue
        template_ok = passed[sym].reindex(df.index).fillna(False)
        pivot_high = df["high"].rolling(pivot_period).max().shift(1)
        avg_vol = df["volume"].rolling(20).mean().shift(1)
        breakout = (df["close"] > pivot_high) & (df["volume"] >= vol_mult * avg_vol)
        entry = (template_ok & breakout).fillna(False).astype(int)
        out[sym] = pd.DataFrame({"entry": entry, "pivot_price": pivot_high}, index=df.index)
    return out


# --------------------------------------------------------------------------- #
# 1-2. 컵앤핸들 (기하학적 휴리스틱, 완전 벡터화)
# --------------------------------------------------------------------------- #

def cup_handle_signals(
    df: pd.DataFrame,
    cup_days: int = 130,
    handle_days: int = 15,
    cup_depth_min: float = 0.12,
    cup_depth_max: float = 0.35,
    handle_depth_max: float = 0.15,
    right_rim_tolerance: float = 0.05,
    vol_mult: float = 1.5,
    avg_vol_period: int = 20,
    require_uptrend: bool = True,
    trend_ma: int = 150,
) -> pd.DataFrame:
    """O'Neil 컵앤핸들의 5단계를 rolling min/max(+shift로 컵 구간을 핸들 구간
    "이전"으로 이동)만으로 근사:

      1. 컵 구간 = [t-cup_days-handle_days, t-handle_days) — `left_peak`은 이
         구간의 고가 최대치(좌측 정점의 근사; 컵 전체 최대치를 좌측 정점으로
         쓰는 단순화, 아래 참고), `trough`는 이 구간의 저가 최소치.
      2. cup_depth = (left_peak-trough)/left_peak 가 [cup_depth_min,
         cup_depth_max] 안에 있어야 함(너무 얕거나 너무 깊은 되돌림 제외).
      3. 핸들 구간 = [t-handle_days, t) — 이 구간의 고가 최대치가 우측 정점
         근사치("recovered"): left_peak * (1-right_rim_tolerance) 이상 회복.
      4. 핸들 저점(handle_low)은 컵 상단 절반 안에 있어야 함(handle_in_upper_half)
         + handle_depth = (handle_high-handle_low)/handle_high <= handle_depth_max
         (핸들은 컵보다 얕은 되돌림).
      5. 돌파 = 오늘 종가 > 핸들 고점(handle_high, 피벗) AND 거래량 >=
         vol_mult * 20일 평균거래량.

    단순화(브리프 §"의도적으로 범위 밖"에 해당): 컵 구간 전체의 최댓값을
    "좌측 정점"으로 쓴다 — 진짜 좌측 정점만 따로 찾으려면 구간 내부를
    스캔해야 해 벡터화가 깨진다(성능상 스윕 규모에서 비현실적, 모듈
    docstring 참고). 실전 U자형 컵에서는 좌측 최댓값이 보통 컵 시작부 근처에
    있어 근사 오차가 크지 않을 것으로 가정 — QUESTIONS.md에 기록.

    `require_uptrend=True`면 `trend_ma`(기본 150일) SMA 위에 있을 때만
    신호를 허용(컵앤핸들은 상승추세 continuation 패턴이라는 원 정의 유지)."""
    total_days = cup_days + handle_days
    left_peak = df["high"].rolling(cup_days).max().shift(handle_days + 1)
    trough = df["low"].rolling(cup_days).min().shift(handle_days + 1)
    cup_depth = (left_peak - trough) / left_peak

    handle_high = df["high"].rolling(handle_days).max().shift(1)
    handle_low = df["low"].rolling(handle_days).min().shift(1)
    handle_depth = (handle_high - handle_low) / handle_high

    recovered = handle_high >= left_peak * (1 - right_rim_tolerance)
    handle_in_upper_half = handle_low >= trough + 0.5 * (left_peak - trough)
    cup_depth_ok = (cup_depth >= cup_depth_min) & (cup_depth <= cup_depth_max)
    handle_depth_ok = handle_depth <= handle_depth_max

    avg_vol = df["volume"].rolling(avg_vol_period).mean().shift(1)
    breakout = (df["close"] > handle_high) & (df["volume"] >= vol_mult * avg_vol)

    entry = cup_depth_ok & handle_depth_ok & recovered & handle_in_upper_half & breakout
    if require_uptrend:
        entry &= df["close"] > df["close"].rolling(trend_ma).mean()
    entry = entry.fillna(False).astype(int)

    return pd.DataFrame({"entry": entry, "pivot_price": handle_high}, index=df.index)


# --------------------------------------------------------------------------- #
# 1-3. VCP — 독립 스크린 + 거래량 확인 방식 2종
# --------------------------------------------------------------------------- #

def vcp_signals(
    df: pd.DataFrame,
    trend_ma_fast: int = 50,
    trend_ma_slow: int = 150,
    contraction_lookback: int = 20,
    pivot_period: int = 10,
    volume_mode: str = "breakout_surge",
    vol_mult: float = 1.5,
    dryup_lookback: int = 10,
    atr_period: int = 14,
) -> pd.DataFrame:
    """strategies.vcp_breakout(S2)와 동일한 추세+변동성수축+피벗돌파 로직을
    독립 스크린으로 재노출(트렌드 템플릿과 별도로 "1-3만" 실험 가능하도록,
    브리프 "1-1,1-2,1-3 각각 실험") + 거래량 확인 방식 2축 추가(브리프
    "추가로 실험하고 싶은것"):

      volume_mode="breakout_surge" (기본): 돌파 당일 거래량이 20일 평균 대비
        `vol_mult`배 이상 — 고전적 VCP 돌파 확인.
      volume_mode="pre_pivot_buildup": 피벗 이전 거래량이 점진적으로
        "증가"하는 패턴(사용자가 명시한 방향 — 고전적 VCP의 "수축 중 거래량
        마름"과는 반대 가설: 기관 매집이 돌파 전에 이미 거래량으로 드러난다는
        대안 가설) — `dryup_lookback`일 평균 거래량이 그 이전
        `dryup_lookback`일 평균보다 큰지로 판정.
    """
    sma_fast = df["close"].rolling(trend_ma_fast).mean()
    sma_slow = df["close"].rolling(trend_ma_slow).mean()
    uptrend = (df["close"] > sma_slow) & (sma_fast > sma_slow)
    atr_pct = ind.atr_pct(df, atr_period)
    contracting = atr_pct < atr_pct.shift(contraction_lookback)
    pivot_high = df["high"].rolling(pivot_period).max().shift(1)

    if volume_mode == "breakout_surge":
        avg_vol = df["volume"].rolling(20).mean().shift(1)
        vol_ok = df["volume"] >= vol_mult * avg_vol
    elif volume_mode == "pre_pivot_buildup":
        recent_vol = df["volume"].rolling(dryup_lookback).mean().shift(1)
        earlier_vol = df["volume"].rolling(dryup_lookback).mean().shift(dryup_lookback + 1)
        vol_ok = recent_vol > earlier_vol
    else:
        raise ValueError(f"unknown volume_mode {volume_mode!r}")

    breakout = (df["close"] > pivot_high) & vol_ok
    entry = (uptrend & contracting & breakout).fillna(False).astype(int)
    return pd.DataFrame({"entry": entry, "pivot_price": pivot_high}, index=df.index)


# --------------------------------------------------------------------------- #
# 3.2 포지션 사이징 — ADR 기반 vs 고정 % 손절 (분리 실험, 섞지 않음)
# --------------------------------------------------------------------------- #

def apply_fixed_stop(entry_df: pd.DataFrame, price_df: pd.DataFrame,
                     stop_pct: float = 0.075) -> pd.DataFrame:
    """고정 -stop_pct% 손절(브리프 "고정 -7~8% 손절 규칙"). 신호 확정일
    (entry==1인 바)의 종가 기준으로 stop_price를 채운다 — engine.py의
    t-신호/t+1-체결 관례와 동일(strategies.py의 _atr_stop_long과 같은
    "신호 바 종가 기준" 컨벤션)."""
    stop_price = price_df["close"] * (1 - stop_pct)
    out = entry_df[["entry"]].copy()
    out["stop_price"] = np.where(entry_df["entry"] == 1, stop_price, np.nan)
    return out


def apply_adr_stop(entry_df: pd.DataFrame, price_df: pd.DataFrame,
                   adr_period: int = 20, k: float = 2.0) -> pd.DataFrame:
    """ADR% 기반 동적 손절: stop% = ADR%(adr_period) * k (브리프 §3.2 공식).
    `k`가 커서 손절폭이 100%를 넘는 극단치를 95%로 clip — 음수/0 이하 가격이
    되어 엔진의 entry_fill<=stop_level 가드에 그냥 걸러지는 것보다 의도를
    명시적으로 드러내는 방어."""
    adr = ind.adr_pct(price_df, period=adr_period)
    stop_dist_pct = (adr * k).clip(upper=0.95)
    stop_price = price_df["close"] * (1 - stop_dist_pct)
    out = entry_df[["entry"]].copy()
    out["stop_price"] = np.where(entry_df["entry"] == 1, stop_price, np.nan)
    return out


# --------------------------------------------------------------------------- #
# 국면 + 유동성 필터를 신호에 AND로 적용
# --------------------------------------------------------------------------- #

def gate_signals(
    signals: dict[str, pd.DataFrame],
    universe: dict[str, pd.DataFrame],
    regime_mask: pd.Series | None = None,
    liquidity_kwargs: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """엔트리 신호에 국면필터(0)와 유동성/구조적 필터를 AND로 적용.
    `regime_mask`는 지수 기준 단일 bool Series(날짜 인덱스)로 모든 종목에
    동일하게 적용(종목별 캘린더에 ffill로 맞춤 — 지수가 휴장이 아닌 날은
    거의 항상 종목 캘린더의 부분집합이므로 결측은 드묾, 결측 시 보수적으로
    False). `liquidity_kwargs`는 liquidity_structural_filter에 그대로
    전달되어 종목별로 독립 계산된다. stop_price를 가진 컬럼도 함께 전달되면
    (entry가 gate에 막힌 자리는) NaN으로 지운다."""
    out = {}
    for sym, sig in signals.items():
        df = universe[sym]
        mask = pd.Series(True, index=sig.index)
        if regime_mask is not None:
            mask &= regime_mask.reindex(sig.index, method="ffill").fillna(False)
        if liquidity_kwargs is not None:
            mask &= liquidity_structural_filter(df, **liquidity_kwargs).reindex(sig.index).fillna(False)
        gated = sig.copy()
        gated["entry"] = np.where(mask, sig["entry"], 0)
        if "stop_price" in gated.columns:
            gated.loc[gated["entry"] == 0, "stop_price"] = np.nan
        out[sym] = gated
    return out
