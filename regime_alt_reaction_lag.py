"""
regime_alt_reaction_lag.py — 2026-08-04, 사용자 지시("강세장, 약세장 반응 속도 부분은
어떻게 판단해?").

지금까지 "드로다운이 원본보다 반응이 빠르다", "듀얼SMA는 급락에 둔감하다" 같은 말은
알려진 위기 7개 날짜를 육안으로 비교한 것일 뿐, 정식으로 측정한 적이 없었다 — 이 스크립트가
그 공백을 메운다.

방법론: 가격 자체에서(어떤 분류기와도 무관하게) "고점 → -20% 하락 → 저점 → +20% 반등"
에피소드를 전부 찾아낸다(§4-11의 20%/20% 사이클 데이팅 규칙과 같은 임계값, 하지만 이번엔
분류기 산출물이 아니라 순수 가격에서 직접 재계산 — 드로다운 분류기 자신도 공평하게 같은
줄에서 채점받도록). 각 에피소드에 대해 각 분류기(confirm_days=5, 실사용 기준)가:
  - entry_lag_days: 고점일로부터 "bear"를 처음 확정하기까지 몇 거래일 걸렸는가
  - exit_lag_days:  저점일로부터 "bull"을 처음 확정하기까지 몇 거래일 걸렸는가
를 측정 — median/mean으로 집계.

새 백테스트 없음 — 기존 캐시 데이터만 사용.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import data as dt

pd.set_option("display.width", 160)


def find_episodes(close: pd.Series, bear_dd: float = -0.20, bull_recovery: float = 0.20):
    """Pure price-based peak/trough episodes — independent of any classifier's
    output, so `classify_regime_drawdown` itself gets scored on equal footing."""
    values = close.to_numpy(dtype=float)
    dates = close.index
    n = len(values)
    episodes = []
    state = "normal"
    peak, peak_date = values[0], dates[0]
    trough, trough_date = None, None
    ep_peak, ep_peak_date = None, None
    for i in range(n):
        p, d = values[i], dates[i]
        if state == "normal":
            if p > peak:
                peak, peak_date = p, d
            dd = p / peak - 1
            if dd <= bear_dd:
                state = "bear"
                ep_peak, ep_peak_date = peak, peak_date
                trough, trough_date = p, d
        else:
            if p < trough:
                trough, trough_date = p, d
            recovery = p / trough - 1
            if recovery >= bull_recovery:
                episodes.append({"peak_date": ep_peak_date, "trough_date": trough_date,
                                 "recover_date": d, "decline_pct": trough / ep_peak - 1})
                state = "normal"
                peak, peak_date = p, d
    if state == "bear":
        episodes.append({"peak_date": ep_peak_date, "trough_date": trough_date,
                         "recover_date": None, "decline_pct": trough / ep_peak - 1})
    return episodes


def lag_days(label: pd.Series, anchor_date, target_label: str, search_end=None) -> float:
    """Trading days from anchor_date to the first date >= anchor_date where
    label == target_label. NaN if never (within search_end, or end of series)."""
    window = label.loc[anchor_date:search_end] if search_end is not None else label.loc[anchor_date:]
    hit = window[window == target_label]
    if hit.empty:
        return np.nan
    return label.index.get_indexer([hit.index[0]])[0] - label.index.get_indexer([anchor_date])[0]


def run(market: str, symbol: str, start: str, end: str, include_breadth: bool = False):
    print(f"\n{'=' * 70}\n{market} ({symbol})\n{'=' * 70}")
    index_df = dt.fetch_ohlcv(symbol, start=start, end=end)
    close = index_df["close"]

    episodes = find_episodes(close)
    print(f"{len(episodes)}개 -20%/+20% 에피소드 발견:")
    for e in episodes:
        print(f"  peak {e['peak_date'].date()} -> trough {e['trough_date'].date()} "
              f"({e['decline_pct']:.1%}) -> recover {e['recover_date'].date() if e['recover_date'] else 'OPEN(미완결)'}")

    labels = {
        "orig_sma200_adx": dt.classify_regime(index_df, confirm_days=5)["trend_label"],
        "drawdown_20_20": dt.classify_regime_drawdown(index_df, confirm_days=5)["trend_label"],
        "dual_sma50_200": dt.classify_regime_dual_sma(index_df, confirm_days=5)["trend_label"],
        "hmm3": dt.classify_regime_hmm(index_df, confirm_days=5)["trend_label"],
    }
    if include_breadth:
        import pathlib
        panel = pd.read_parquet("breadth_universe_close_panel.parquet")
        universe = {sym: panel[[sym]].rename(columns={sym: "close"}).assign(
            open=panel[sym], high=panel[sym], low=panel[sym], volume=1.0).dropna()
            for sym in panel.columns}
        labels["breadth_sp500"] = dt.classify_regime_breadth(universe, index_df, confirm_days=5)["trend_label"]

    rows = []
    for method, label in labels.items():
        entry_lags, exit_lags = [], []
        for e in episodes:
            entry_lags.append(lag_days(label, e["peak_date"], "bear", search_end=e["trough_date"]))
            if e["recover_date"] is not None:
                exit_lags.append(lag_days(label, e["trough_date"], "bull", search_end=e["recover_date"] + pd.Timedelta(days=90)))
        entry_arr = np.array(entry_lags, dtype=float)
        exit_arr = np.array(exit_lags, dtype=float)
        rows.append({
            "method": method,
            "n_episodes": len(episodes),
            "entry_lag_median": np.nanmedian(entry_arr) if len(entry_arr) else np.nan,
            "entry_lag_mean": np.nanmean(entry_arr) if len(entry_arr) else np.nan,
            "entry_never_pct": 100 * np.isnan(entry_arr).mean() if len(entry_arr) else np.nan,
            "exit_lag_median": np.nanmedian(exit_arr) if len(exit_arr) else np.nan,
            "exit_lag_mean": np.nanmean(exit_arr) if len(exit_arr) else np.nan,
            "exit_never_pct": 100 * np.isnan(exit_arr).mean() if len(exit_arr) else np.nan,
        })
    summary = pd.DataFrame(rows)
    print("\n-- 반응 속도 (진입=고점→bear확정, 청산=저점→bull확정, 단위: 거래일) --")
    print(summary.to_string(index=False))
    summary.to_csv(f"regime_alt_reaction_lag_{market}.csv", index=False)

    # per-episode detail for the writeup
    detail_rows = []
    for e in episodes:
        row = {"peak_date": e["peak_date"], "trough_date": e["trough_date"],
               "decline_pct": e["decline_pct"], "recover_date": e["recover_date"]}
        for method, label in labels.items():
            row[f"{method}_entry_lag"] = lag_days(label, e["peak_date"], "bear", search_end=e["trough_date"])
            if e["recover_date"] is not None:
                row[f"{method}_exit_lag"] = lag_days(label, e["trough_date"], "bull",
                                                      search_end=e["recover_date"] + pd.Timedelta(days=90))
        detail_rows.append(row)
    detail = pd.DataFrame(detail_rows)
    print("\n-- 에피소드별 상세 --")
    print(detail.to_string(index=False))
    detail.to_csv(f"regime_alt_reaction_lag_detail_{market}.csv", index=False)
    return summary, detail


if __name__ == "__main__":
    run("US", "US500", "2007-01-01", "2024-12-31", include_breadth=True)
    run("KR", "KS11", "2010-01-01", "2024-12-31", include_breadth=False)
