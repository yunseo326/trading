"""
letf_metrics.py — 레버리지 ETF 전략(ALPHA_LOG.md §5) 공통 성과지표.

모든 함수는 순수 함수(NAV 시계열만 입력)로 짜서 어떤 전략의 결과든 동일하게 재사용한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

TRADING_DAYS = 252


def cagr(nav: pd.Series) -> float:
    """연복리 성장률. nav는 첫 값이 1.0(또는 임의 시작값)인 순자산 시계열."""
    nav = nav.dropna()
    if len(nav) < 2:
        return float("nan")
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    total_return = nav.iloc[-1] / nav.iloc[0]
    return total_return ** (1 / years) - 1


def cumulative_return(nav: pd.Series) -> float:
    nav = nav.dropna()
    if len(nav) < 2:
        return float("nan")
    return nav.iloc[-1] / nav.iloc[0] - 1


def annualized_vol(nav: pd.Series) -> float:
    rets = nav.dropna().pct_change().dropna()
    if len(rets) < 2:
        return float("nan")
    return rets.std() * np.sqrt(TRADING_DAYS)


def max_drawdown(nav: pd.Series) -> dict:
    """
    최대낙폭 + 발생(고점)일/저점일/회복일/저점까지 걸린 일수/회복까지 걸린 일수.
    회복 못한 채 시계열이 끝나면 recovery_date=None, recovery_days=None(진행중으로 표기).
    """
    nav = nav.dropna()
    if len(nav) < 2:
        return dict(mdd_pct=float("nan"), peak_date=None, trough_date=None,
                     recovery_date=None, days_to_trough=None, days_to_recover=None)

    running_max = nav.cummax()
    dd = nav / running_max - 1
    trough_date = dd.idxmin()
    mdd_pct = dd.loc[trough_date]

    # 저점 직전 마지막 고점(=피크) 날짜
    peak_date = nav.loc[:trough_date].idxmax()
    days_to_trough = (trough_date - peak_date).days

    # 회복일: 저점 이후 nav가 peak 수준을 다시 넘는 첫 날
    peak_level = nav.loc[peak_date]
    after = nav.loc[trough_date:]
    recovered = after[after >= peak_level]
    if len(recovered) > 0:
        recovery_date = recovered.index[0]
        days_to_recover = (recovery_date - trough_date).days
    else:
        recovery_date = None
        days_to_recover = None

    return dict(
        mdd_pct=mdd_pct,
        peak_date=peak_date,
        trough_date=trough_date,
        recovery_date=recovery_date,
        days_to_trough=days_to_trough,
        days_to_recover=days_to_recover,
    )


def yearly_returns(nav: pd.Series) -> pd.Series:
    """연도별 수익률(그 해 첫 관측치 -> 마지막 관측치)."""
    nav = nav.dropna()
    by_year = nav.groupby(nav.index.year)
    out = {}
    for year, grp in by_year:
        if len(grp) < 2:
            out[year] = float("nan")
        else:
            out[year] = grp.iloc[-1] / grp.iloc[0] - 1
    return pd.Series(out, name="yearly_return")


def rolling_window_cagr(nav: pd.Series, years: int = 5, step_months: int = 1) -> pd.DataFrame:
    """
    롤링 시작일을 step_months 단위로 이동시키며 `years`년 구간 CAGR을 전부 스캔.
    구간 끝이 nav 범위를 넘으면 스킵. 최소 표본(구간이 하나도 없으면) NaN 반환.
    """
    nav = nav.dropna()
    if len(nav) < 2:
        return pd.DataFrame(columns=["start", "end", "cagr"])

    starts = pd.date_range(nav.index[0], nav.index[-1], freq=f"{step_months}MS")
    rows = []
    for start in starts:
        end_target = start + pd.DateOffset(years=years)
        if end_target > nav.index[-1]:
            break
        window = nav.loc[start:end_target]
        if len(window) < 2:
            continue
        rows.append(dict(start=window.index[0], end=window.index[-1], cagr=cagr(window)))
    return pd.DataFrame(rows)


def rolling_best_worst(nav: pd.Series, years: int = 5, step_months: int = 1) -> dict:
    df = rolling_window_cagr(nav, years=years, step_months=step_months)
    if df.empty:
        return dict(best_cagr=float("nan"), best_start=None,
                     worst_cagr=float("nan"), worst_start=None, n_windows=0)
    best = df.loc[df["cagr"].idxmax()]
    worst = df.loc[df["cagr"].idxmin()]
    return dict(
        best_cagr=best["cagr"], best_start=best["start"],
        worst_cagr=worst["cagr"], worst_start=worst["start"],
        n_windows=len(df),
    )


def summarize(nav: pd.Series, label: str, years_rolling: int = 5) -> dict:
    """단일 NAV 시계열에서 CLAUDE.md 통일 표에 쓸 한 줄 요약 dict를 뽑는다."""
    dd = max_drawdown(nav)
    rb = rolling_best_worst(nav, years=years_rolling)
    nav_clean = nav.dropna()
    return dict(
        strategy=label,
        start=nav_clean.index[0] if len(nav_clean) else None,
        end=nav_clean.index[-1] if len(nav_clean) else None,
        n_days=len(nav_clean),
        cagr=cagr(nav),
        cumulative_return=cumulative_return(nav),
        annualized_vol=annualized_vol(nav),
        mdd_pct=dd["mdd_pct"],
        mdd_peak_date=dd["peak_date"],
        mdd_trough_date=dd["trough_date"],
        mdd_recovery_date=dd["recovery_date"],
        mdd_days_to_trough=dd["days_to_trough"],
        mdd_days_to_recover=dd["days_to_recover"],
        rolling5y_best_cagr=rb["best_cagr"],
        rolling5y_worst_cagr=rb["worst_cagr"],
        rolling5y_n_windows=rb["n_windows"],
    )


# ---------------------------------------------------------------------------
# 적립식(신규 자금 유입) 전략 전용 지표 — cagr()은 "시작값 1회 -> 끝값" 가정이라
# 중간에 현금흐름(매달 유입)이 있는 전략엔 그대로 못 쓴다. XIRR(자금가중수익률)로 대체.
# ---------------------------------------------------------------------------

def xirr(cashflows: list[tuple], guess: float = 0.1) -> float:
    """
    cashflows: [(date, amount), ...] — 유출(투자)은 음수, 유입/최종평가액은 양수.
    연 실효수익률 r을 sum(amount / (1+r)^(years_since_first)) = 0 이 되도록 구한다
    (XIRR, 자금가중수익률). scipy.optimize.brentq로 부호가 바뀌는 구간을 찾아 풂 —
    Newton법과 달리 초기값에 민감하지 않고 항상 수렴(구간 안에 근이 있다는 전제하에).
    현금흐름 부호가 전부 같거나(전액 손실/전액 이득 극단) 브래킷 [-0.9999, 100] 안에서
    부호가 안 바뀌면(아주 드문 극단 케이스) NaN을 반환한다.
    """
    cfs = sorted(cashflows, key=lambda x: x[0])
    if len(cfs) < 2:
        return float("nan")
    t0 = pd.Timestamp(cfs[0][0])
    years = np.array([(pd.Timestamp(d) - t0).days / 365.25 for d, _ in cfs])
    amounts = np.array([a for _, a in cfs])
    if np.all(amounts >= 0) or np.all(amounts <= 0):
        return float("nan")

    def npv(rate: float) -> float:
        return float(np.sum(amounts / (1 + rate) ** years))

    for hi in (50.0, 1000.0, 1e6):
        lo = -0.9999
        f_lo, f_hi = npv(lo), npv(hi)
        if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi < 0:
            return brentq(npv, lo, hi, xtol=1e-10, maxiter=200)
    return float("nan")


def moic(cashflows: list[tuple]) -> float:
    """Multiple On Invested Capital = 총유입액 / 총유출액(투자원금). cashflows 부호는 xirr()과 동일."""
    outflows = -sum(a for _, a in cashflows if a < 0)
    inflows = sum(a for _, a in cashflows if a > 0)
    if outflows <= 0:
        return float("nan")
    return inflows / outflows


def summarize_contribution_strategy(nav: pd.Series, cashflows: list[tuple], label: str) -> dict:
    """
    적립식/영구유입 전략용 summarize() 대응판 — cagr 대신 XIRR(자금가중), 누적수익률
    대신 MOIC를 쓴다. nav 마지막 값을 최종 청산 현금흐름(+)으로 붙여 XIRR/MOIC를 계산
    (해당 시점에 전량 매도한다고 가정 — 세전, cost_pct_roundtrip은 이미 각 매수마다
    strategy14/5c 내부에서 반영됨). MDD는 cagr()과 무관하게 nav 자체의 peak-to-trough라
    현금흐름 유무와 상관없이 그대로 유효(max_drawdown() 재사용).
    """
    nav_clean = nav.dropna()
    if len(nav_clean) == 0 or not cashflows:
        return dict(strategy=label, start=None, end=None, n_days=0,
                    xirr=float("nan"), moic=float("nan"), total_contributed=float("nan"),
                    final_value=float("nan"), mdd_pct=float("nan"))

    final_date = nav_clean.index[-1]
    final_value = float(nav_clean.iloc[-1])
    full_cfs = list(cashflows) + [(final_date, final_value)]
    total_contributed = -sum(a for _, a in cashflows if a < 0)
    dd = max_drawdown(nav_clean)

    return dict(
        strategy=label,
        start=nav_clean.index[0], end=final_date, n_days=len(nav_clean),
        xirr=xirr(full_cfs), moic=moic(full_cfs),
        total_contributed=total_contributed, final_value=final_value,
        mdd_pct=dd["mdd_pct"], mdd_peak_date=dd["peak_date"], mdd_trough_date=dd["trough_date"],
    )


def rolling_window_xirr(strategy_fn, full_index: pd.DatetimeIndex, horizon_years: float,
                         step_months: int = 3) -> pd.DataFrame:
    """
    다중검증(CLAUDE.md §1) 핵심 유틸 — full_index 전체 구간에서 시작일을 step_months
    간격으로 옮겨가며, 매 시작일마다 "그날부터 신규로 적립을 시작해 horizon_years년간
    계속했다면"을 완전히 새로 시뮬레이션(strategy_fn(start, end) -> (nav, cashflows))해서
    그 윈도우의 XIRR을 구한다. 전략12/S9류의 "5년 롤링 CAGR 스캔"과 같은 취지이지만,
    적립식은 구간 중간을 그냥 잘라 쓸 수 없다(그 시점까지 쌓인 자본 이력 자체가 시작일에
    의존하므로) — 그래서 윈도우마다 처음부터 다시 돌린다.
    strategy_fn(start_date, end_date) -> (nav: pd.Series, cashflows: list[tuple]) 시그니처.
    """
    starts = pd.date_range(full_index[0], full_index[-1], freq=f"{step_months}MS")
    rows = []
    for start in starts:
        end_target = start + pd.DateOffset(years=horizon_years)
        if end_target > full_index[-1]:
            break
        window_idx = full_index[(full_index >= start) & (full_index <= end_target)]
        if len(window_idx) < 2:
            continue
        nav, cashflows = strategy_fn(window_idx[0], window_idx[-1])
        nav_clean = nav.dropna()
        if len(nav_clean) < 2 or not cashflows:
            continue
        final_cfs = list(cashflows) + [(nav_clean.index[-1], float(nav_clean.iloc[-1]))]
        r = xirr(final_cfs)
        m = moic(final_cfs)
        rows.append(dict(start=window_idx[0], end=window_idx[-1], xirr=r, moic=m))
    return pd.DataFrame(rows)
