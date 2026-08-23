"""
pairs_trading.py — 2026-08-06, 사용자 지시("페어트레이딩" 실험).

왜 별도 모듈인가 (ARCHITECTURE.md §5/§6 letf_*.py, swing_screens.py와 같은 원칙):
strategies.py의 SINGLE_NAME 프레임은 "한 종목의 OHLCV -> 롱 진입/스탑" 신호를
전제한다. 페어트레이딩의 거래 단위는 두 종목의 스프레드(롱 A/숏 B)라 이 프레임에
안 맞는다 — 대신 스프레드의 일별 수익률로 합성 "가격" 시계열을 만들어 그 합성
시계열을 기존 `engine.backtest_single_name`에 그대로 통과시킨다(비용모델·체결관례·
스탑/RR·Trade/compute_metrics 전부 재사용, 새 엔진을 만들지 않음).

방법론:
1. 유니버스: S&P500 현재 구성종목(현재시점 편입만 — 생존편향, data.
   get_index_constituents와 동일한 기존 프로젝트 전역의 한계) x GICS Sector(같은
   섹터 내에서만 페어 후보 — 무관한 두 종목이 장기 공적분 관계를 가질 경제적
   근거가 약하므로 스퓨리어스 페어를 줄이는 표준 관행).
2. 연 1회(매년 1/1 근접 거래일) 페어 재형성 — 그 시점까지의 과거 데이터만 사용
   (룩어헤드 없음). 섹터 내 상관계수(직전 252일 종가 상관, ρ>0.85) 사전필터로
   Engle-Granger 공적분 검정(비용이 큰 연산) 대상을 좁힌 뒤, p<0.05인 페어 중
   섹터당 상위 N개만 채택.
3. 스프레드 합성가격: spread_ret[t] = ret_A[t] - beta*ret_B[t] - borrow_daily
   (beta는 형성일의 로그가격 OLS 헤지비율, borrow_daily는 숏 레그 차입비용 근사
   — 이 프로젝트에 숏 포지션이 처음 등장하므로 신규 가정, QUESTIONS.md 기록).
   양방향(스프레드 저평가->AB 매수, 고평가->BA 매수=반대편 롱) 둘 다 합성해
   장롱 엔진으로 두 방향 모두 잡는다.
4. `strategies.pairs_zscore_reversion` 신호(스프레드 z-score<-entry_z 되면
   진입, z>=exit_z 되면 청산) + 기존 stop_pct/rr sweep 그리드를
   `engine.backtest_single_name(market="US_PAIRS")`로 백테스트.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

import data as dt
import engine as eng
import strategies as strat

FORMATION_LOOKBACK = 252          # trailing days used for beta + coint test
CORR_PREFILTER = 0.85             # within-sector price-level correlation gate
COINT_PVALUE_MAX = 0.05
MAX_PAIRS_PER_SECTOR = 5
BORROW_ANNUAL_PCT = 0.0030        # 0.30%/yr — easy-to-borrow large-cap approximation
BORROW_DAILY = BORROW_ANNUAL_PCT / 252


@dataclass
class PairSpec:
    formation_date: pd.Timestamp
    hold_start: pd.Timestamp
    hold_end: pd.Timestamp
    sym_a: str
    sym_b: str
    beta: float
    pvalue: float
    corr: float
    sector: str


def load_universe(start: str = "2006-09-01", end: str = "2024-12-31") -> tuple[pd.DataFrame, dict[str, str]]:
    """S&P500 현재 구성종목의 close panel + Sector map. 캐시 재사용(신규 fetch
    최소화) — S21-S24가 이미 이 날짜범위로 497종목을 캐시해뒀다(PROGRESS.md
    2026-08-04)."""
    import FinanceDataReader as fdr
    listing = fdr.StockListing("S&P500")
    sector_map = dict(zip(listing["Symbol"].astype(str), listing["Sector"].astype(str)))
    symbols = list(sector_map.keys())
    universe = dt.fetch_universe(symbols, start=start, end=end, use_cache=True)
    sector_map = {s: sector_map[s] for s in universe}
    panel = dt.close_panel(universe)
    return panel, sector_map


def formation_dates(index: pd.DatetimeIndex, start_year: int = 2008, end_year: int = 2024) -> list[pd.Timestamp]:
    out = []
    for y in range(start_year, end_year + 1):
        target = pd.Timestamp(f"{y}-01-02")
        candidates = index[index >= target]
        if len(candidates) == 0:
            continue
        out.append(candidates[0])
    return out


def find_pairs_at(panel: pd.DataFrame, sector_map: dict[str, str], formation_date: pd.Timestamp,
                  lookback: int = FORMATION_LOOKBACK) -> list[PairSpec]:
    """`formation_date` 시점까지의 데이터만 사용(그 이후 컬럼 슬라이스 없음 ->
    룩어헤드 없음). 섹터별로 상관계수 사전필터 후 공적분 검정."""
    hist = panel.loc[:formation_date].tail(lookback)
    hist = hist.dropna(axis=1, thresh=int(lookback * 0.95))
    if hist.shape[0] < lookback * 0.9:
        return []
    log_hist = np.log(hist)

    by_sector: dict[str, list[str]] = {}
    for s in hist.columns:
        by_sector.setdefault(sector_map.get(s, "UNKNOWN"), []).append(s)

    results: list[PairSpec] = []
    for sector, syms in by_sector.items():
        if len(syms) < 2:
            continue
        sub = hist[syms]
        corr = sub.corr()
        candidates = []
        for i, a in enumerate(syms):
            for b in syms[i + 1:]:
                c = corr.loc[a, b]
                if pd.notna(c) and c >= CORR_PREFILTER:
                    candidates.append((a, b, c))
        candidates.sort(key=lambda x: -x[2])
        tested = 0
        sector_hits = []
        for a, b, c in candidates:
            if tested >= MAX_PAIRS_PER_SECTOR * 4:  # cap coint-test calls per sector
                break
            tested += 1
            try:
                _, pval, _ = coint(log_hist[a].values, log_hist[b].values)
            except Exception:
                continue
            if pval < COINT_PVALUE_MAX:
                x = log_hist[b].values
                y = log_hist[a].values
                beta = np.polyfit(x, y, 1)[0]
                sector_hits.append(PairSpec(formation_date, pd.NaT, pd.NaT, a, b, beta, pval, c, sector))
        sector_hits.sort(key=lambda p: p.pvalue)
        results.extend(sector_hits[:MAX_PAIRS_PER_SECTOR])
    return results


def build_spread_df(panel: pd.DataFrame, pair: PairSpec, hold_start: pd.Timestamp,
                    hold_end: pd.Timestamp, direction: str) -> pd.DataFrame | None:
    """direction='AB' -> long sym_a/short sym_b (buy when spread cheap);
    direction='BA' -> mirror (long sym_b/short sym_a). Returns an
    OHLCV-shaped df (open=high=low=close=synthetic NAV) engine.py can
    consume unmodified. Only uses [hold_start, hold_end] price data — no
    lookahead past what a real trader would have during the holding period."""
    sub = panel.loc[hold_start:hold_end, [pair.sym_a, pair.sym_b]].dropna()
    if len(sub) < 20:
        return None
    ret_a = sub[pair.sym_a].pct_change().fillna(0.0)
    ret_b = sub[pair.sym_b].pct_change().fillna(0.0)
    raw = ret_a - pair.beta * ret_b
    spread_ret = raw - BORROW_DAILY if direction == "AB" else (-raw) - BORROW_DAILY
    nav = 100.0 * (1 + spread_ret).cumprod()
    df = pd.DataFrame({"open": nav, "high": nav, "low": nav, "close": nav,
                       "volume": 1_000_000.0}, index=sub.index)
    return df


def run_pair_backtests(panel: pd.DataFrame, sector_map: dict[str, str],
                       stop_pcts=(0.05, 0.075, 0.10), rrs=(1.0, 2.0, 3.0, 4.0),
                       start_year: int = 2008, end_year: int = 2024,
                       zscore_kwargs: dict | None = None) -> pd.DataFrame:
    zscore_kwargs = zscore_kwargs or {}
    f_dates = formation_dates(panel.index, start_year, end_year)
    rows = []
    for i, fdate in enumerate(f_dates):
        hold_start = fdate
        hold_end = f_dates[i + 1] - pd.Timedelta(days=1) if i + 1 < len(f_dates) else panel.index[-1]
        pairs = find_pairs_at(panel, sector_map, fdate)
        for pair in pairs:
            for direction in ("AB", "BA"):
                sdf = build_spread_df(panel, pair, hold_start, hold_end, direction)
                if sdf is None or len(sdf) < 40:
                    continue
                for stop_pct in stop_pcts:
                    for rr in rrs:
                        sig = strat.pairs_zscore_reversion(sdf, stop_pct=stop_pct, **zscore_kwargs)
                        if sig["entry"].sum() == 0:
                            continue
                        trades, _ = eng.backtest_single_name(
                            sdf, sig, market="US_PAIRS", rr=rr,
                            symbol=f"{pair.sym_a}-{pair.sym_b}({direction})",
                        )
                        for t in trades:
                            rows.append({
                                "pair": f"{pair.sym_a}-{pair.sym_b}", "direction": direction,
                                "sector": pair.sector, "formation_date": fdate,
                                "coint_pvalue": pair.pvalue, "corr": pair.corr, "beta": pair.beta,
                                "stop_pct": stop_pct, "rr": rr,
                                "entry_date": t.entry_date, "exit_date": t.exit_date,
                                "r_multiple": t.r_multiple, "pnl": t.pnl,
                                "return_pct": t.exit_price / t.entry_price - 1,
                                "exit_reason": t.exit_reason, "win": t.pnl > 0,
                            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    print("유니버스 로딩...")
    panel, sector_map = load_universe()
    print(f"{panel.shape[1]}종목, {panel.index[0].date()}~{panel.index[-1].date()}, "
         f"{len(set(sector_map.values()))}개 섹터")
    df = run_pair_backtests(panel, sector_map)
    df.to_csv("pairs_trading_trades.csv", index=False)
    print(f"완료: {len(df)}건 트레이드 -> pairs_trading_trades.csv")
