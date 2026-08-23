"""
regime_overlay.py — 레짐 조건부 온/오프 오버레이 (2026-07-22, 사용자 지시).

기존 engine.py/strategies.py는 건드리지 않는다 — 이 모듈은 그 위에 얇게 얹는 wrapper.
아무 데서도 자동으로 import/적용되지 않으므로 기본값은 항상 "오버레이 없음"(하위호환).

룰(ALPHA_LOG.md §4-5 매트릭스 기준, `build_regime_rules`가 계산):
    레짐별 E[R] <= 0            -> 그 레짐에서 오프(risk_pct=0 취급, 신규 진입 스킵)
    레짐별 E[R] > 0 and n>=30   -> 온(기존 risk_pct 유지)
    n<30                        -> 온 유지 + "판정불확실"(on_uncertain) 플래그

레짐 라벨은 `data.classify_regime(confirm_days=...)`(§4-4에서 도입된 확정방지 옵션,
휩쏘를 줄이기 위해 기본 5일 권장)로 계산 — 이미 열린 포지션은 오프 판정이 나도 강제
청산하지 않는다(§3의 청산규칙 실험과는 별개 축 — 이 오버레이는 "신규 진입만" 제어).
"""

from __future__ import annotations

import pandas as pd

import data as dt
import engine as eng

MIN_SAMPLE = eng.MIN_SAMPLE_OOS
REGIMES = ("bull", "bear", "sideways")


def build_regime_rules(regime_er_matrix: pd.DataFrame, min_sample: int = MIN_SAMPLE) -> dict:
    """
    `regime_er_matrix`: ALPHA_LOG.md §4-5/`regime_er_matrix.csv`와 같은 스키마 —
    행=strategy, 열에 n_bull/er_bull/n_bear/er_bear/n_sideways/er_sideways 포함.
    Returns {strategy: {regime: "on"|"off"|"on_uncertain"}}.
    """
    rules: dict[str, dict[str, str]] = {}
    for _, row in regime_er_matrix.iterrows():
        strategy = row["strategy"]
        rules[strategy] = {}
        for regime in REGIMES:
            n = row.get(f"n_{regime}")
            er = row.get(f"er_{regime}")
            if pd.isna(n) or n < min_sample:
                rules[strategy][regime] = "on_uncertain"
            elif er <= 0:
                rules[strategy][regime] = "off"
            else:
                rules[strategy][regime] = "on"
    return rules


def _off_dates(index_df: pd.DataFrame, strategy_rules: dict[str, str], confirm_days: int) -> set:
    regime = dt.classify_regime(index_df, confirm_days=confirm_days)
    label_series = regime["trend_label"].dropna()
    return {d for d, label in label_series.items() if strategy_rules.get(label, "on_uncertain") == "off"}


def mask_signals(signals: dict[str, pd.DataFrame], index_df: pd.DataFrame, strategy_name: str,
                  rules: dict, confirm_days: int = 5) -> dict[str, pd.DataFrame]:
    """
    각 심볼의 신호 DataFrame을 복사해 "off" 판정이 난 날짜의 `entry`를 0으로 꺼서
    반환한다 — `engine.backtest_portfolio`/`backtest_single_name`이 참조하는 그 날의
    entry 신호가 그대로 꺼지므로 신규 진입만 스킵되고(이미 연 포지션은 원래 청산규칙
    그대로), 원본 `signals` dict는 건드리지 않는다.
    """
    strategy_rules = rules.get(strategy_name, {})
    off = _off_dates(index_df, strategy_rules, confirm_days)
    if not off:
        return {sym: sig.copy() for sym, sig in signals.items()}

    masked = {}
    for sym, sig in signals.items():
        sig = sig.copy()
        if "entry" in sig.columns:
            off_mask = sig.index.isin(off)
            sig.loc[off_mask, "entry"] = 0
        masked[sym] = sig
    return masked


def tilt_signals(universe: dict[str, pd.DataFrame], signals: dict[str, pd.DataFrame],
                 index_df: pd.DataFrame, strategy_name: str, rules: dict,
                 confirm_days: int = 5, reduced_multiplier: float = 0.3) -> dict[str, pd.DataFrame]:
    """
    2026-07-25, TASKS.md P2-2/§4-6 후속("완전 on/off 대신 비중조절형"). `mask_signals()`가
    "off" 판정 난 날짜의 진입을 완전히 끄는 것과 달리, 이 함수는 그 날짜의 스탑폭을
    `1/reduced_multiplier`배로 넓혀서 포지션 크기(N = 리스크금액 / 스탑폭, 고정 규칙 §6)를
    `reduced_multiplier`배로 줄인다 — `risk_pct` 자체를 건드리지 않고 신호(`stop_price`)만
    조작해 engine.py 무수정 원칙을 그대로 유지하면서 "완전 오프" 대신 "비중 축소"를 구현.

    스탑거리 근사: 신호일(t)의 종가를 entry_price의 스탠드인으로 쓴다(`universe[sym]`에서
    조회 — 실제 체결가는 t+1 시가지만, 전략 함수 자체가 stop_price를 t일 종가 기준으로
    계산하므로 이게 그 신호가 "의도한" 스탑거리에 훨씬 가까운 근사치다). 룩어헤드 없음 —
    신호 자신의 날짜(t)까지의 데이터만 사용.

    **한계(반드시 인지)**: 스탑을 넓히면 포지션 크기만 줄어드는 게 아니라 스탑 자체가
    더 멀어져서 그 트레이드가 손절당할 확률·R분포 자체도 달라진다 — "risk_pct를 곱한
    것"과 정확히 같지 않은 근사치. `backtest_with_overlay(..., use_overlay=True)`(완전
    on/off)와 결과를 항상 나란히 비교해서 봐야 한다.
    """
    strategy_rules = rules.get(strategy_name, {})
    off = _off_dates(index_df, strategy_rules, confirm_days)
    if not off or reduced_multiplier >= 1.0:
        return {sym: sig.copy() for sym, sig in signals.items()}

    tilted = {}
    for sym, sig in signals.items():
        sig = sig.copy()
        if "entry" in sig.columns and "stop_price" in sig.columns and sym in universe:
            close = universe[sym]["close"]
            fire_mask = (sig["entry"] == 1) & sig.index.isin(off) & sig["stop_price"].notna()
            if fire_mask.any():
                dates = sig.index[fire_mask]
                entry_proxy = close.reindex(dates)
                old_dist = entry_proxy - sig.loc[dates, "stop_price"]
                new_dist = old_dist / reduced_multiplier
                sig.loc[dates, "stop_price"] = entry_proxy - new_dist
        tilted[sym] = sig
    return tilted


def backtest_with_tilt(
    universe: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    market: str,
    strategy_name: str,
    rules: dict,
    index_df: pd.DataFrame,
    confirm_days: int = 5,
    reduced_multiplier: float = 0.3,
    use_tilt: bool = True,
    **backtest_portfolio_kwargs,
) -> tuple[list[eng.Trade], pd.Series]:
    """`engine.backtest_portfolio`를 비중조절형 오버레이로 감싸는 얇은 wrapper —
    `backtest_with_overlay`(완전 on/off)의 자매 함수. `use_tilt=False`면 순수
    pass-through(기본 아님, opt-in)."""
    if not use_tilt:
        return eng.backtest_portfolio(universe, signals, market=market, **backtest_portfolio_kwargs)
    tilted = tilt_signals(universe, signals, index_df, strategy_name, rules,
                          confirm_days=confirm_days, reduced_multiplier=reduced_multiplier)
    return eng.backtest_portfolio(universe, tilted, market=market, **backtest_portfolio_kwargs)


def backtest_with_overlay(
    universe: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame],
    market: str,
    strategy_name: str,
    rules: dict,
    index_df: pd.DataFrame,
    confirm_days: int = 5,
    use_overlay: bool = True,
    **backtest_portfolio_kwargs,
) -> tuple[list[eng.Trade], pd.Series]:
    """
    `engine.backtest_portfolio`를 오버레이 적용/미적용으로 감싸는 얇은 wrapper.
    `use_overlay=False`(기본 아님, 명시적으로 켜야 함)면 순수 pass-through라
    기존 파이프라인과 완전히 동일 — 오버레이는 opt-in.
    """
    if not use_overlay:
        return eng.backtest_portfolio(universe, signals, market=market, **backtest_portfolio_kwargs)
    masked = mask_signals(signals, index_df, strategy_name, rules, confirm_days=confirm_days)
    return eng.backtest_portfolio(universe, masked, market=market, **backtest_portfolio_kwargs)
