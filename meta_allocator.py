"""
meta_allocator.py — 전략 신뢰도 메타레이어 / rolling edge-decay 모니터 (TASKS.md P2-6,
[핵심], 2026-07-22 구현). "롤링 최근성과가 확인된 전략에만 자본 배분하는 적응적
전략선택기" — 토너먼트 위에 얹는 메타 배분층, 새 백테스트 없이 이미 계산된
`walkforward_rolling_detail.csv`(각 전략의 실제 point-in-time OOS 폴드 결과)만 재사용.

핵심 아이디어: 폴드 f를 거래하기 "직전" 시점에, 그 전략의 최근 `window_folds`개 폴드
(f-window_folds..f-1, f 자신은 제외 — 미래 데이터 사용 금지) OOS E[R]이 양(+)이면 그
폴드는 "on"(자본 배분), 아니면 "off"(배분 안 함). 워밍업 구간(직전 폴드가 window_folds
개 안 쌓인 초반)은 기본적으로 "on"(정보가 없을 때 배제하지 않음 — 보수적 기본값).

`rotation_equity_curve()`가 이 on/off 결정을 §3-12(ALPHA_LOG.md)와 같은 방식으로 실제
폴드별 OOS 수익률에 적용해 하나의 블렌디드 자산곡선을 만든다 — 매 폴드, "on"인 전략들만
균등가중(그 폴드에 배분된 자본을 on인 전략 수로 나눔, off된 전략의 몫은 그냥 현금으로
남는다고 가정, 재배분 안 함 — 가장 단순하고 보수적인 가정) 평균 수익률로 그 폴드를
복리에 반영한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _period_return(oos_cagr: float, years: float) -> float:
    if pd.isna(oos_cagr) or years <= 0:
        return 0.0
    return (1 + oos_cagr) ** years - 1


def compute_rolling_decisions(detail: pd.DataFrame, strategies: list[str], market: str = "US",
                              window_folds: int = 3) -> pd.DataFrame:
    """
    `detail`: walkforward_rolling_detail.csv와 같은 스키마(strategy/market/fold/
    oos_start/oos_end/OOS_expectancy_R/OOS_n_trades 포함). Returns one row per
    (strategy, fold) with a boolean `on` decision, computed ONLY from folds
    strictly before `fold` (no lookahead) — the trailing window's OWN OOS
    E[R] average must be > 0 for `on`.
    """
    sub = detail[(detail["market"] == market) & (detail["strategy"].isin(strategies))].copy()
    sub = sub.sort_values(["strategy", "fold"])

    rows = []
    for name, grp in sub.groupby("strategy"):
        grp = grp.sort_values("fold").reset_index(drop=True)
        er = grp["OOS_expectancy_R"].to_numpy()
        for i in range(len(grp)):
            trailing = er[max(0, i - window_folds):i]
            trailing = trailing[~np.isnan(trailing)]
            if len(trailing) == 0:
                on = True  # warmup: no track record yet -> don't exclude
                trailing_er = np.nan
            else:
                trailing_er = float(trailing.mean())
                on = trailing_er > 0
            rows.append({
                "strategy": name, "fold": int(grp.loc[i, "fold"]),
                "oos_start": grp.loc[i, "oos_start"], "oos_end": grp.loc[i, "oos_end"],
                "trailing_er": trailing_er, "on": on,
                "n_trailing_folds": len(trailing),
            })
    return pd.DataFrame(rows)


def rotation_equity_curve(detail: pd.DataFrame, decisions: pd.DataFrame, strategies: list[str],
                          market: str = "US") -> pd.DataFrame:
    """
    Chains fold-by-fold blended returns (§3-12 방식 재사용) two ways for
    comparison: `static_return` (모든 전략 항상 균등가중, 기존 §3-12 베이스라인)
    vs `rotation_return` (그 폴드에 "on"인 전략들만 균등가중, off는 현금
    — 재배분 없음). Returns one row per fold with both cumulative growth
    factors so CAGR/MaxDD can be computed the same way §3-12 did.
    """
    sub = detail[(detail["market"] == market) & (detail["strategy"].isin(strategies))].copy()
    sub["years"] = (pd.to_datetime(sub["oos_end"], format="mixed")
                    - pd.to_datetime(sub["oos_start"], format="mixed")).dt.days / 365.25
    sub["period_return"] = sub.apply(lambda r: _period_return(r["OOS_cagr"], r["years"]), axis=1)

    pivot_returns = sub.pivot(index="fold", columns="strategy", values="period_return")[strategies]
    pivot_on = decisions.pivot(index="fold", columns="strategy", values="on")[strategies]

    rows = []
    for fold in pivot_returns.index:
        rets = pivot_returns.loc[fold]
        on_mask = pivot_on.loc[fold]
        static_ret = rets.mean()
        on_rets = rets[on_mask]
        n_on = int(on_mask.sum())
        # off strategies' capital share sits in cash (0% return) that fold,
        # not reallocated to the "on" strategies -> blended return is the
        # on-strategies' summed return divided by ALL 11 strategies' equal
        # shares (the off shares contribute exactly 0, not reallocated).
        rotation_ret = on_rets.sum() / len(strategies)
        rows.append({"fold": fold, "n_on": n_on, "static_return": static_ret,
                     "rotation_return": rotation_ret})
    out = pd.DataFrame(rows).sort_values("fold")
    out["static_growth"] = (1 + out["static_return"]).cumprod()
    out["rotation_growth"] = (1 + out["rotation_return"]).cumprod()
    return out


def summarize_curve(curve: pd.DataFrame, growth_col: str, return_col: str,
                    fold_meta: pd.DataFrame) -> dict:
    """CAGR + MaxDD (fold-resolution, matching §3-12's methodology) for one growth curve."""
    first_start = pd.to_datetime(fold_meta["oos_start"], format="mixed").min()
    last_end = pd.to_datetime(fold_meta["oos_end"], format="mixed").max()
    years_total = (last_end - first_start).days / 365.25
    final_growth = curve[growth_col].iloc[-1]
    cagr = final_growth ** (1 / years_total) - 1 if years_total > 0 else np.nan

    equity = pd.concat([pd.Series([1.0]), curve[growth_col]]).reset_index(drop=True)
    running_max = equity.cummax()
    dd = equity / running_max - 1
    return {"years_total": years_total, "final_growth": float(final_growth),
           "cagr": float(cagr), "max_drawdown": float(dd.min())}
