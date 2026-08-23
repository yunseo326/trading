"""
dca_monte_carlo.py — CLAUDE.md §10 필수 산출물("원금 대비 확률분포 몬테카를로 시뮬레이션")을
적립식(전략14)/9Sig(전략5c) 영구유입 전략에 적용.

방법: 블록 부트스트랩(block bootstrap) — TQQQ/QLD/QQQ/AGG의 실제 월별 수익률 이력에서
12개월짜리 연속 블록을 복원추출로 이어붙여 horizon_months(기본 15년=180개월)짜리 가상
경로를 n_sims(기본 3000)개 생성한다. 같은 블록 시작 인덱스를 4개 자산 모두에 동시 적용해
자산간 상관관계(특히 2022년처럼 주식·채권이 같이 빠지는 구간)를 그대로 보존한다 — 자산별로
독립적으로 부트스트랩하면 이 상관관계가 사라져 9Sig의 리스크 프로파일을 왜곡한다.

일별이 아닌 월별 근사인 이유: 전략14/5c의 일별 루프를 3000번 반복하면(각 180*21거래일)
계산량이 너무 크고, 몬테카를로의 목적은 "분포의 모양"이지 일별 정밀도가 아니다 — 9Sig의
분기 리밸런싱도 월별 3개월 배수 시점으로 근사 가능하므로 손실이 크지 않다(QUESTIONS.md 기록).

출력: dca_monte_carlo_summary.csv(전략별 백분위), dca_monte_carlo_draws.json(대시보드
히스토그램용 원시 시뮬레이션 배열, 용량 절약을 위해 draws 자체를 저장).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import letf_data as ld

N_SIMS = 3000
BLOCK_LEN = 12          # months
HORIZON_YEARS = 15
HORIZON_MONTHS = HORIZON_YEARS * 12
CONTRIBUTION = 1.0
COST = 0.0005
HALF_COST = COST / 2
SEED = 20260727


def monthly_returns_panel(panel: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    sub = panel[symbols].dropna(how="any")
    monthly = sub.resample("ME").last()
    return monthly.pct_change().dropna()


def bootstrap_paths(hist_rets: pd.DataFrame, symbols: list[str], n_sims: int,
                     horizon_months: int, block_len: int, rng: np.random.Generator) -> dict:
    n_hist = len(hist_rets)
    n_blocks = -(-horizon_months // block_len)  # ceil
    valid_starts = n_hist - block_len
    block_starts = rng.integers(0, valid_starts + 1, size=(n_sims, n_blocks))
    offsets = np.arange(block_len)
    idx = block_starts[:, :, None] + offsets[None, None, :]
    idx = idx.reshape(n_sims, n_blocks * block_len)[:, :horizon_months]

    paths = {}
    for sym in symbols:
        vals = hist_rets[sym].values
        paths[sym] = vals[idx]  # (n_sims, horizon_months)
    return paths


def simulate_dca(ret_path: np.ndarray, contribution: float = CONTRIBUTION,
                  half_cost: float = HALF_COST) -> np.ndarray:
    n_sims, h = ret_path.shape
    value = np.zeros(n_sims)
    for t in range(h):
        if t > 0:
            value *= (1 + ret_path[:, t])
        value += contribution * (1 - half_cost)
    return value / (h * contribution)  # terminal MOIC


def simulate_nine_sig(stock_ret: np.ndarray, bond_ret: np.ndarray, w_stock: float = 0.6,
                       w_bond: float = 0.4, growth_target_q: float = 0.09,
                       contribution: float = CONTRIBUTION, half_cost: float = HALF_COST,
                       scale_signal_with_contributions: bool = False) -> np.ndarray:
    n_sims, h = stock_ret.shape
    stock_val = np.zeros(n_sims)
    bond_val = np.zeros(n_sims)
    signal_target = np.zeros(n_sims)

    for t in range(h):
        if t > 0:
            stock_val *= (1 + stock_ret[:, t])
            bond_val *= (1 + bond_ret[:, t])

        if t == 0:
            stock_val = np.full(n_sims, contribution * w_stock * (1 - half_cost))
            bond_val = np.full(n_sims, contribution * w_bond)
            signal_target = stock_val.copy()
        else:
            bond_val += contribution
            if scale_signal_with_contributions:
                signal_target += contribution * w_stock

        if t > 0 and (t + 1) % 3 == 0:
            signal_target *= (1 + growth_target_q)
            diff = signal_target - stock_val
            buy = np.where(diff > 0, np.minimum(diff, bond_val), 0.0)
            sell = np.where(diff < 0, np.minimum(-diff, stock_val), 0.0)
            stock_val = stock_val + buy * (1 - half_cost) - sell
            bond_val = bond_val - buy + sell * (1 - half_cost)

    final_value = stock_val + bond_val
    return final_value / (h * contribution)


def main():
    print("[1/2] 데이터 로드 및 월별 수익률 변환...")
    panel = ld.build_panel(["TQQQ", "QLD", "QQQ", "AGG"])
    symbols = ["TQQQ", "QLD", "QQQ", "AGG"]
    hist_rets = monthly_returns_panel(panel, symbols)
    print(f"  공통기간(TQQQ 상장일부터): {hist_rets.index[0].date()} ~ {hist_rets.index[-1].date()}, "
          f"{len(hist_rets)}개월")

    rng = np.random.default_rng(SEED)
    paths = bootstrap_paths(hist_rets, symbols, N_SIMS, HORIZON_MONTHS, BLOCK_LEN, rng)

    print(f"[2/2] 몬테카를로 시뮬레이션({N_SIMS}회 x {HORIZON_YEARS}년)...")
    results = {
        "DCA_TQQQ": simulate_dca(paths["TQQQ"]),
        "DCA_QLD": simulate_dca(paths["QLD"]),
        "DCA_QQQ": simulate_dca(paths["QQQ"]),
        "9Sig_TQQQ_bookliteral": simulate_nine_sig(paths["TQQQ"], paths["AGG"],
                                                    scale_signal_with_contributions=False),
        "9Sig_TQQQ_scaled": simulate_nine_sig(paths["TQQQ"], paths["AGG"],
                                               scale_signal_with_contributions=True),
    }

    pctiles = [5, 10, 25, 50, 75, 90, 95]
    rows = []
    for label, moics in results.items():
        row = dict(strategy=label, mean_moic=float(np.mean(moics)),
                   prob_loss=float(np.mean(moics < 1.0)))
        for p in pctiles:
            row[f"p{p}"] = float(np.percentile(moics, p))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv("dca_monte_carlo_summary.csv", index=False)
    print(summary.to_string(index=False))

    draws = {label: np.round(moics, 4).tolist() for label, moics in results.items()}
    with open("dca_monte_carlo_draws.json", "w") as f:
        json.dump(dict(horizon_years=HORIZON_YEARS, n_sims=N_SIMS, contribution_unit=CONTRIBUTION,
                        draws=draws), f)
    print("완료: dca_monte_carlo_summary.csv / dca_monte_carlo_draws.json")


if __name__ == "__main__":
    main()
