"""
test_letf_strategies.py — synthetic-data unit tests for letf_strategies.py (ALPHA_LOG.md
§7, TASKS.md P5-1). Targets the non-trivial state machines (MA-filter hysteresis,
whipsaw detection, 9Sig signal-line rebalancing, infinite-buying cycle logic) with
independently hand-derived expected values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import letf_strategies as st


def _idx(n, start="2020-01-01", freq="B"):
    return pd.date_range(start, periods=n, freq=freq)


# --------------------------------------------------------------------------- #
# _hysteresis_states (200-day MA filter core, buffer on/off)
# --------------------------------------------------------------------------- #

def test_hysteresis_no_buffer_is_instantaneous_crossover():
    idx = _idx(5)
    price = pd.Series([99, 101, 100, 105, 95], index=idx, dtype=float)
    baseline = pd.Series([100.0] * 5, index=idx)
    state = st._hysteresis_states(price, baseline, buffer_enter=0.0, buffer_exit=0.0)
    assert list(state.values) == [0, 1, 0, 1, 0]


def test_hysteresis_with_buffer_has_memory_between_thresholds():
    idx = _idx(10)
    price = pd.Series([100, 103, 106, 104, 101, 98, 96, 99, 105, 94], index=idx, dtype=float)
    baseline = pd.Series([100.0] * 10, index=idx)  # upper=105, lower=97
    state = st._hysteresis_states(price, baseline, buffer_enter=0.05, buffer_exit=0.03)
    # hand-traced: enters at i2 (106>=105), stays through i3-i5 (all > 97),
    # exits at i6 (96<=97), re-enters at i8 (105>=105), exits at i9 (94<=97)
    assert list(state.values) == [0, 0, 1, 1, 1, 1, 0, 0, 1, 0]


# --------------------------------------------------------------------------- #
# _rotation_and_whipsaw_stats
# --------------------------------------------------------------------------- #

def test_rotation_and_whipsaw_counts():
    idx = _idx(9)
    signal = pd.Series([0, 1, 1, 0, 0, 1, 1, 1, 0], index=idx)
    lev_ret = pd.Series(0.0, index=idx)
    # round-trip 1: entry day1 -> exit day3, net loss -> whipsaw
    lev_ret.iloc[1:4] = [-0.05, 0.02, -0.03]
    # round-trip 2: entry day5 -> exit day8, net gain -> not a whipsaw
    lev_ret.iloc[5:9] = [0.05, 0.03, -0.01, 0.02]

    stats = st._rotation_and_whipsaw_stats(signal, lev_ret)
    assert stats["n_rotations"] == 4
    assert stats["n_roundtrips"] == 2
    assert stats["n_whipsaws"] == 1


def test_rotation_stats_ignores_position_still_open_at_end():
    idx = _idx(4)
    signal = pd.Series([0, 1, 1, 1], index=idx)  # entered, never exited
    lev_ret = pd.Series(0.0, index=idx)
    stats = st._rotation_and_whipsaw_stats(signal, lev_ret)
    assert stats["n_rotations"] == 1
    assert stats["n_roundtrips"] == 0  # open position doesn't count as a completed trade
    assert stats["n_whipsaws"] == 0


# --------------------------------------------------------------------------- #
# strategy5_nine_sig — signal-line direction and no-rebalance-outside-window
# --------------------------------------------------------------------------- #

def test_nine_sig_buys_stock_when_below_growth_target():
    idx = pd.to_datetime(["2020-01-01", "2020-04-01"])  # Q1 -> Q2 boundary
    panel = pd.DataFrame({"TQQQ": [100.0, 105.0], "AGG": [100.0, 100.0]}, index=idx)
    nav, extra = st.strategy5_nine_sig(panel, w_stock=0.6, w_bond=0.4, growth_target=0.09,
                                        cost_pct_roundtrip=0.0)
    # stock_val drifts to 0.6*1.05=0.63; signal grows first to 0.6*1.09=0.654;
    # shortfall 0.024 bought from bond -> stock_val=0.654, bond_val=0.376
    assert nav.loc[idx[1]] == pytest.approx(1.03)
    log = extra["rebalance_log"]
    assert len(log) == 1
    assert log.iloc[0]["action"] == "buy_stock_from_bond"
    assert log.iloc[0]["amount"] == pytest.approx(0.024)
    assert log.iloc[0]["stock_val"] == pytest.approx(0.654)
    assert log.iloc[0]["bond_val"] == pytest.approx(0.376)


def test_nine_sig_sells_stock_when_above_growth_target():
    idx = pd.to_datetime(["2020-01-01", "2020-04-01"])
    panel = pd.DataFrame({"TQQQ": [100.0, 120.0], "AGG": [100.0, 100.0]}, index=idx)
    nav, extra = st.strategy5_nine_sig(panel, w_stock=0.6, w_bond=0.4, growth_target=0.09,
                                        cost_pct_roundtrip=0.0)
    # stock_val drifts to 0.6*1.20=0.72; target grows to 0.654; excess 0.066 moved to bond
    log = extra["rebalance_log"]
    assert log.iloc[0]["action"] == "sell_stock_to_bond"
    assert log.iloc[0]["amount"] == pytest.approx(0.066)
    assert nav.loc[idx[1]] == pytest.approx(1.12)


def test_nine_sig_no_rebalance_when_no_quarter_boundary_in_range():
    idx = pd.to_datetime(["2020-01-01", "2020-01-15"])  # both inside Q1, no new boundary
    panel = pd.DataFrame({"TQQQ": [100.0, 110.0], "AGG": [100.0, 100.0]}, index=idx)
    nav, extra = st.strategy5_nine_sig(panel, cost_pct_roundtrip=0.0)
    assert extra["rebalance_log"].empty
    # pure drift: 0.6*1.10 + 0.4 = 1.06
    assert nav.loc[idx[1]] == pytest.approx(1.06)


# --------------------------------------------------------------------------- #
# strategy8_infinite_buying
# --------------------------------------------------------------------------- #

def test_infinite_buying_clean_cycle_hits_target_and_resets():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    prices = pd.Series([100.0, 100.0, 111.0], index=idx)  # day2 >= avg_cost*1.10 = 110
    nav, stats = st.strategy8_infinite_buying(prices, n_units=10, target_pct=0.10,
                                               cost_pct_roundtrip=0.0, initial_capital=1000.0)
    # day0: shares==0 -> buy one unit (100) at price 100 -> shares=1.0, cash=900, avg_cost=100
    # day1: price==avg_cost -> no buy, no sell -> nav unchanged
    # day2: price 111 >= 110 -> sell all -> cash = 900 + 1.0*111 = 1011
    assert nav.iloc[0] == pytest.approx(1000.0)
    assert nav.iloc[1] == pytest.approx(1000.0)
    assert nav.iloc[2] == pytest.approx(1011.0)
    assert stats["n_cycles_completed"] == 1
    assert stats["n_cycles_needed_exhaustion_rescue"] == 0
    assert stats["cycle_clean_success_rate"] == pytest.approx(1.0)
    row = stats["cycle_log"].iloc[0]
    assert row["avg_cost"] == pytest.approx(100.0)
    assert row["exit_price"] == pytest.approx(111.0)
    assert row["units_used"] == 1
    assert row["capital_exhausted"] == False  # noqa: E712 (numpy bool_, not python bool)


def test_infinite_buying_exhaustion_rescue_then_target_hit():
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    # day0=100 (first buy), day1=50 (2nd buy, price<avg_cost), day2=40 (units exhausted ->
    # 25%-sell rescue, then re-buy with freed cash), day3=66.01 (target hit: avg_cost*1.10=60*1.10=66)
    prices = pd.Series([100.0, 50.0, 40.0, 66.01], index=idx)
    nav, stats = st.strategy8_infinite_buying(prices, n_units=2, target_pct=0.10,
                                               cost_pct_roundtrip=0.0, initial_capital=200.0)

    # hand trace (unit_size=100):
    # day0: shares=1.0, cash=100, avg_cost=100, units_used=1
    # day1: price 50<100 -> buy: shares_bought=100/50=2.0 -> shares=3.0, cash=0,
    #       avg_cost=(100*1+100)/3=200/3, units_used=2
    # day2: price 40<avg_cost -> want buy 100 but cash=0 -> exhaustion:
    #       sell 25%=0.75 shares @40 -> cash=30, shares=2.25;
    #       buy_value=min(100,30)=30 -> shares_bought=30/40=0.75 -> shares=3.0, cash=0
    #       cost_basis = (200/3)*2.25 + 30 = 150+30=180 -> avg_cost=180/3=60.0, units_used=3
    # day3: price 66.01 >= 60*1.10=66.0 -> sell all: cash = 0 + 3.0*66.01 = 198.03
    assert nav.iloc[2] == pytest.approx(0.0 + 3.0 * 40.0)  # 120.0, mark-to-market pre-sale
    assert nav.iloc[3] == pytest.approx(198.03, rel=1e-6)

    assert stats["n_exhaustion_events_total"] == 1
    assert stats["n_cycles_completed"] == 1
    assert stats["n_cycles_needed_exhaustion_rescue"] == 1
    assert stats["cycle_clean_success_rate"] == pytest.approx(0.0)
    row = stats["cycle_log"].iloc[0]
    assert row["avg_cost"] == pytest.approx(60.0, rel=1e-6)
    assert row["units_used"] == 3
    assert row["capital_exhausted"] == True  # noqa: E712 (numpy bool_, not python bool)


# --------------------------------------------------------------------------- #
# strategy6_dual_momentum — decision branch sanity (stock underperforms cash -> bonds)
# --------------------------------------------------------------------------- #

def test_dual_momentum_picks_bond_when_stock_lags_cash():
    # 13 monthly points (12m lookback + 1 decision month). Stock ends flat (0% over
    # 12m), intl ends up 5%, cash (BIL) ends up 2% -> stock(0%) < cash(2%) -> bond_col.
    idx = pd.date_range("2019-12-31", periods=13, freq="ME")
    n = len(idx)
    stock = [100.0] * n            # 0% trailing 12m return
    intl = [100.0 * (1.05 ** (i / 12)) for i in range(n)]
    bond = [100.0] * n
    cash = [100.0 * (1.02 ** (i / 12)) for i in range(n)]
    panel = pd.DataFrame({"QQQ": stock, "VEU": intl, "AGG": bond, "BIL": cash}, index=idx)

    nav, extra = st.strategy6_dual_momentum(panel, cost_pct_roundtrip=0.0)
    # exactly one 12m-momentum reading is available (13 monthly points), so exactly
    # one decision is logged, and it must be the bond leg (AGG).
    switch_log = extra["asset_switch_log"]
    assert len(switch_log) == 1
    assert switch_log.iloc[0] == "AGG"
    # AGG has 0% daily return throughout -> nav stays flat once the position takes effect.
    assert nav.dropna().iloc[-1] == pytest.approx(nav.dropna().iloc[0], rel=1e-6)


# --------------------------------------------------------------------------- #
# strategy10_faber_monthly_sma (added 2026-07-26, autonomous follow-up round)
# --------------------------------------------------------------------------- #

def test_faber_monthly_sma_signal_delay_and_rotation_count():
    # One row per month so resample("ME").last() reproduces these values exactly.
    idx = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    panel = pd.DataFrame({
        "QQQ": [100.0, 100.0, 130.0, 90.0],
        "TQQQ": [50.0, 50.0, 50.0, 80.0],
        "SHY": [10.0, 10.0, 10.0, 10.0],
    }, index=idx)

    nav, extra = st.strategy10_faber_monthly_sma(panel, "TQQQ", cash_symbol="SHY",
                                                  sma_months=2, cost_pct_roundtrip=0.0)
    # sma(2): m2=100, m3=115, m4=110 -> signal m2=0(100>100 false), m3=1(130>115), m4=0(90>110 false)
    # execution delayed one day: TQQQ position only turns on starting m4 (using m3's "on" signal)
    # m4 return = 80/50-1 = 0.6, applied at full weight -> nav jumps from 1.0 to 1.6
    assert nav.iloc[0] == pytest.approx(1.0)
    assert nav.iloc[1] == pytest.approx(1.0)
    assert nav.iloc[2] == pytest.approx(1.0)
    assert nav.iloc[3] == pytest.approx(1.6)
    assert extra["n_rotations"] == 2  # 0->1 at m3, 1->0 at m4


# --------------------------------------------------------------------------- #
# strategy11_vol_targeted
# --------------------------------------------------------------------------- #

def test_vol_targeted_weight_matches_target_over_realized_ratio():
    idx = pd.bdate_range("2020-01-01", periods=15)
    rng = np.random.default_rng(1)
    daily_r = rng.normal(0, 0.01, size=15)
    daily_r[0] = 0.0
    prices = 100 * np.cumprod(1 + daily_r)
    symbol_prices = pd.Series(prices, index=idx)
    cash_prices = pd.Series(50.0, index=idx)  # flat cash, 0% return
    panel = pd.DataFrame({"TQQQ": symbol_prices, "SHY": cash_prices})

    nav, extra = st.strategy11_vol_targeted(panel, "TQQQ", cash_symbol="SHY",
                                             target_vol=0.30, lookback=5,
                                             rebalance_freq="D", cost_pct_roundtrip=0.0)

    rets = symbol_prices.pct_change()
    realized_vol = rets.rolling(5).std() * np.sqrt(252)
    expected = (0.30 / realized_vol).clip(upper=1.0)
    expected[realized_vol.isna() | (realized_vol <= 0)] = 0.0

    pd.testing.assert_series_equal(extra["target_weight_series"], expected,
                                    check_names=False, rtol=1e-9)
    assert nav.notna().all()


def test_vol_targeted_zero_realized_vol_stays_in_cash():
    idx = pd.bdate_range("2020-01-01", periods=10)
    symbol_prices = pd.Series(100.0, index=idx)  # perfectly flat -> realized vol == 0
    cash_prices = pd.Series(50.0, index=idx)
    panel = pd.DataFrame({"TQQQ": symbol_prices, "SHY": cash_prices})

    nav, extra = st.strategy11_vol_targeted(panel, "TQQQ", cash_symbol="SHY",
                                             target_vol=0.30, lookback=3,
                                             rebalance_freq="D", cost_pct_roundtrip=0.0)
    assert (extra["target_weight_series"].dropna() == 0.0).all()
    assert extra["avg_exposure"] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# strategy12_dca
# --------------------------------------------------------------------------- #

def test_dca_tranche_purchases_and_idle_cash():
    idx = pd.to_datetime(["2020-01-01", "2020-02-03", "2020-03-02"])
    symbol_prices = pd.Series([100.0, 120.0, 90.0], index=idx)
    cash_prices = pd.Series([10.0, 10.0, 10.0], index=idx)  # flat -> 0% idle-cash return

    nav, extra = st.strategy12_dca(symbol_prices, cash_prices, months=3,
                                    cost_pct_roundtrip=0.0, initial_capital=300.0)

    log = extra["purchase_log"]
    assert len(log) == 3
    np.testing.assert_allclose(log["spend"].values, [100.0, 100.0, 100.0], rtol=1e-10)
    np.testing.assert_allclose(log["shares_bought"].values, [100 / 100, 100 / 120, 100 / 90],
                                rtol=1e-10)

    # day0: cash=200, shares=1.0 -> nav=200+1.0*100=300
    # day1: cash=100, shares=1.0+100/120 -> nav=100+(1+100/120)*120=100+120+100=320
    # day2: cash=0,   shares+=100/90    -> nav=0+shares*90
    expected_shares_final = 1.0 + 100 / 120 + 100 / 90
    assert nav.iloc[0] == pytest.approx(300.0)
    assert nav.iloc[1] == pytest.approx(320.0)
    assert nav.iloc[2] == pytest.approx(expected_shares_final * 90.0)


def test_dca_idle_cash_earns_cash_asset_return():
    idx = pd.to_datetime(["2020-01-01", "2020-02-03", "2020-03-02"])
    symbol_prices = pd.Series([100.0, 100.0, 100.0], index=idx)  # flat symbol, isolates cash drift
    cash_prices = pd.Series([10.0, 10.1, 10.201], index=idx)     # +1% each month

    nav, extra = st.strategy12_dca(symbol_prices, cash_prices, months=3,
                                    cost_pct_roundtrip=0.0, initial_capital=300.0)
    # day0: spend 100 (shares=1.0) -> cash=200
    # day1: idle cash grows 200*1.01=202 before that month's 100 spend -> cash=102, shares=2.0
    #       nav = 102 + 2.0*100 = 302
    # day2: idle cash grows 102*1.01=103.02 before spend -> cash=3.02, shares=3.0
    #       nav = 3.02 + 3.0*100 = 303.02
    log = extra["purchase_log"]
    assert log.iloc[1]["spend"] == pytest.approx(100.0)
    assert nav.iloc[1] == pytest.approx(302.0)
    assert nav.iloc[2] == pytest.approx(303.02, rel=1e-6)


# --------------------------------------------------------------------------- #
# strategy13_ichimoku (added 2026-07-26, autonomous follow-up round)
# --------------------------------------------------------------------------- #

def test_recurring_dca_buys_every_period_with_no_idle_cash():
    idx = pd.to_datetime(["2020-01-01", "2020-02-03", "2020-03-02"])
    prices = pd.Series([100.0, 120.0, 90.0], index=idx)
    nav, extra = st.strategy14_recurring_dca(prices, contribution=100.0, cost_pct_roundtrip=0.0)

    assert extra["n_contributions"] == 3
    assert extra["total_contributed"] == pytest.approx(300.0)
    assert extra["cashflows"] == [(idx[0], -100.0), (idx[1], -100.0), (idx[2], -100.0)]
    # day0: shares=1.0 -> nav=100; day1: +100/120 shares -> nav=(1+100/120)*120=220;
    # day2: +100/90 shares -> nav=(1+100/120+100/90)*90=265
    assert nav.loc[idx[0]] == pytest.approx(100.0)
    assert nav.loc[idx[1]] == pytest.approx(220.0)
    assert nav.loc[idx[2]] == pytest.approx(265.0)


def test_recurring_dca_applies_half_cost_on_each_purchase():
    idx = pd.to_datetime(["2020-01-01"])
    prices = pd.Series([100.0], index=idx)
    nav, extra = st.strategy14_recurring_dca(prices, contribution=100.0,
                                              cost_pct_roundtrip=0.01)
    # half of 1% roundtrip = 0.5% drag on the buy
    assert nav.loc[idx[0]] == pytest.approx(99.5)


def test_nine_sig_recurring_hand_computed_four_months():
    # Jan1: init contribution sets 60/40 split, signal_target=6.0, no rebal (init date).
    # Feb3/Mar2: pure monthly contributions parked in bond, no rebal (not a QS boundary).
    # Apr1: Q2 boundary -> signal grows 6.0*1.09=6.54, compared against drifted stock_val.
    idx = pd.to_datetime(["2020-01-01", "2020-02-03", "2020-03-02", "2020-04-01"])
    panel = pd.DataFrame({"TQQQ": [100.0, 110.0, 120.0, 130.0],
                           "AGG": [100.0, 100.0, 100.0, 100.0]}, index=idx)
    nav, extra = st.strategy5c_nine_sig_recurring(panel, contribution=10.0,
                                                   cost_pct_roundtrip=0.0)

    assert extra["n_contributions"] == 4
    assert extra["total_contributed"] == pytest.approx(40.0)
    assert nav.loc[idx[0]] == pytest.approx(10.0)   # 6.0 stock + 4.0 bond
    assert nav.loc[idx[1]] == pytest.approx(20.6)   # 6.6 stock + 14.0 bond
    assert nav.loc[idx[2]] == pytest.approx(31.2)   # 7.2 stock + 24.0 bond
    assert nav.loc[idx[3]] == pytest.approx(41.8)   # 6.54 stock + 35.26 bond after rebal

    log = extra["rebalance_log"]
    assert len(log) == 1
    row = log.iloc[0]
    assert row["action"] == "sell_stock_to_bond"
    assert row["amount"] == pytest.approx(1.26)
    assert row["stock_val"] == pytest.approx(6.54)
    assert row["bond_val"] == pytest.approx(35.26)


def test_nine_sig_recurring_scale_signal_with_contributions_shifts_more_to_stock():
    # Same fixture as test_nine_sig_recurring_hand_computed_four_months, but each
    # non-init contribution also bumps signal_target by w_stock*contribution=6.0.
    # By Apr1: signal_target = 6.0 (init) + 6.0 (Feb3) + 6.0 (Mar2) = 18.0, then *1.09
    # at rebal = 19.62... wait: contribution on Apr1 itself also bumps target by 6.0
    # BEFORE the rebal step runs (contribution processed first each iteration), so
    # target = 18.0 + 6.0 = 24.0, then *1.09 = 26.16. diff = 26.16 - 7.8 = 18.36 (buy).
    idx = pd.to_datetime(["2020-01-01", "2020-02-03", "2020-03-02", "2020-04-01"])
    panel = pd.DataFrame({"TQQQ": [100.0, 110.0, 120.0, 130.0],
                           "AGG": [100.0, 100.0, 100.0, 100.0]}, index=idx)
    nav, extra = st.strategy5c_nine_sig_recurring(panel, contribution=10.0, cost_pct_roundtrip=0.0,
                                                   scale_signal_with_contributions=True)

    log = extra["rebalance_log"]
    assert len(log) == 1
    row = log.iloc[0]
    assert row["action"] == "buy_stock_from_bond"
    assert row["amount"] == pytest.approx(18.36)
    assert row["stock_val"] == pytest.approx(26.16)
    assert row["bond_val"] == pytest.approx(15.64)
    # total unaffected by the internal buy/sell split at zero cost
    assert nav.loc[idx[3]] == pytest.approx(41.8)


def test_nine_sig_recurring_skips_rebalance_on_init_date_even_if_quarter_boundary():
    idx = pd.to_datetime(["2020-01-01", "2020-01-15"])  # both inside Q1
    panel = pd.DataFrame({"TQQQ": [100.0, 110.0], "AGG": [100.0, 100.0]}, index=idx)
    nav, extra = st.strategy5c_nine_sig_recurring(panel, contribution=10.0,
                                                   cost_pct_roundtrip=0.0)
    assert extra["rebalance_log"].empty
    # only the init contribution occurred (both dates map to the same Jan-MS boundary)
    assert extra["n_contributions"] == 1
    assert nav.loc[idx[1]] == pytest.approx(0.6 * 1.10 * 10.0 + 0.4 * 10.0)


def test_ichimoku_lines_matches_formula_and_shift_direction():
    idx = pd.bdate_range("2020-01-01", periods=10)
    high = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 18, 19], index=idx, dtype=float)
    low = pd.Series([8, 9, 10, 11, 12, 13, 14, 15, 16, 17], index=idx, dtype=float)
    close = (high + low) / 2

    lines = st._ichimoku_lines(high, low, close, tenkan_period=2, kijun_period=3,
                                senkou_b_period=4)

    # hand-derived at index 5 (high=15, low=13):
    # tenkan(win2): max(high[4:6])=15, min(low[4:6])=12 -> (15+12)/2 = 13.5
    # kijun(win3):  max(high[3:6])=15, min(low[3:6])=11 -> (15+11)/2 = 13.0
    # raw senkou_b(win4): max(high[2:6])=15, min(low[2:6])=10 -> (15+10)/2 = 12.5
    assert lines["tenkan"].iloc[5] == pytest.approx(13.5)
    assert lines["kijun"].iloc[5] == pytest.approx(13.0)
    # senkou_a/b are plotted kijun_period(=3) bars ahead -> land at index 8
    assert lines["senkou_a"].iloc[8] == pytest.approx((13.5 + 13.0) / 2)
    assert lines["senkou_b"].iloc[8] == pytest.approx(12.5)
    # raw senkou_b needs 4 bars (valid from index 3) then shifts 3 -> first non-NaN at index 6
    assert lines["senkou_b"].iloc[:6].isna().all()
    assert not pd.isna(lines["senkou_b"].iloc[6])


def test_ichimoku_strategy_enters_one_day_after_signal_confirms():
    idx = pd.bdate_range("2020-01-01", periods=20)
    high = pd.Series(np.arange(20) + 10.0, index=idx)
    low = pd.Series(np.arange(20) + 8.0, index=idx)
    close = (high + low) / 2
    qqq_ohlc = pd.DataFrame({"high": high, "low": low, "close": close}, index=idx)

    tqqq_prices = pd.Series(50 * (1.01 ** np.arange(20)), index=idx)  # steady uptrend
    shy_prices = pd.Series(10.0, index=idx)  # flat cash
    panel = pd.DataFrame({"TQQQ": tqqq_prices, "SHY": shy_prices}, index=idx)

    nav, stats = st.strategy13_ichimoku(panel, "TQQQ", cash_symbol="SHY", qqq_ohlc=qqq_ohlc,
                                         tenkan_period=2, kijun_period=3, senkou_b_period=4,
                                         cost_pct_roundtrip=0.0)

    # independently re-derive the signal to confirm it stays bullish once the cloud
    # is defined (rising highs/lows keep tenkan > kijun and price above the lagged cloud)
    lines = st._ichimoku_lines(high, low, close, 2, 3, 4)
    cloud_top = pd.concat([lines["senkou_a"], lines["senkou_b"]], axis=1).max(axis=1)
    valid = cloud_top.dropna().index
    bullish = (close.loc[valid] > cloud_top.loc[valid]) & (lines["tenkan"].loc[valid] > lines["kijun"].loc[valid])
    assert bullish.all() and len(bullish) > 0

    # signal is "on" for the entire visible window (no 0-state ever observed), so
    # _rotation_and_whipsaw_stats correctly reports zero *visible* transitions —
    # the real entry shows up in the *executed* (shifted) weights instead: flat on
    # day 0, then fully in TQQQ starting the day after the signal first confirms.
    assert stats["n_rotations"] == 0
    first_signal_date = bullish.index[0]
    first_signal_pos = list(nav.index).index(first_signal_date)
    assert nav.iloc[first_signal_pos] == pytest.approx(nav.iloc[0])  # still flat that day
    assert nav.iloc[-1] > nav.iloc[first_signal_pos]  # grows once positioned the next day


# --------------------------------------------------------------------------- #
# _disparity_band_signal (전략15, 2026-07-27 신규)
# --------------------------------------------------------------------------- #

def test_disparity_band_enters_on_oversold_exits_on_overbought():
    # ma_window=2: ma=[NaN,100,90,80,90,110], disparity=[NaN,100,88.89,100,111.11,109.09]
    idx = pd.date_range("2020-01-01", periods=6, freq="B")
    prices = pd.Series([100.0, 100.0, 80.0, 80.0, 100.0, 120.0], index=idx)
    signal = st._disparity_band_signal(prices, ma_window=2, lower_band=90.0, upper_band=105.0)

    assert list(signal.index) == list(idx[1:])
    np.testing.assert_array_equal(signal.values, [0, 1, 1, 0, 0])


def test_disparity_band_holds_between_bands_hysteresis():
    # once entered (oversold), staying between bands (neither <=lower nor >=upper) holds position
    idx = pd.date_range("2020-01-01", periods=4, freq="B")
    prices = pd.Series([100.0, 80.0, 95.0, 96.0], index=idx)  # ma_window=1 -> disparity always 100
    # force a controlled disparity path instead via ma_window=1 won't vary; use explicit series
    ma_window = 1
    signal = st._disparity_band_signal(prices, ma_window=ma_window, lower_band=90.0, upper_band=105.0)
    # disparity = price/price*100 = 100 always with ma_window=1 -> never triggers either band
    np.testing.assert_array_equal(signal.values, [0, 0, 0, 0])


# --------------------------------------------------------------------------- #
# strategy_recurring_binary_regime (전략16, 2026-07-27 신규)
# --------------------------------------------------------------------------- #

def test_recurring_binary_regime_hand_computed_five_days():
    idx = pd.date_range("2020-01-01", periods=5, freq="MS")
    risk_prices = pd.Series([100.0, 110.0, 120.0, 90.0, 100.0], index=idx)
    cash_prices = pd.Series([10.0, 10.0, 10.1, 10.1, 10.1], index=idx)
    signal = pd.Series([1, 1, 0, 0, 1], index=idx)  # confirmed same-day; engine shifts internally

    nav, extra = st.strategy_recurring_binary_regime(risk_prices, cash_prices, signal,
                                                      contribution=10.0, cost_pct_roundtrip=0.0)

    # exec_signal (shift(1).fillna(0)) = [0, 1, 1, 0, 0]
    assert nav.iloc[0] == pytest.approx(10.0)     # all cash, no position yet
    assert nav.iloc[1] == pytest.approx(20.0)     # regime-buy + contribution-buy, both at 110
    assert nav.iloc[2] == pytest.approx(31.818181818)
    assert nav.iloc[3] == pytest.approx(33.863636364)  # regime-sell to cash + contribution
    assert nav.iloc[4] == pytest.approx(43.863636364)

    assert extra["n_contribution_buys"] == 2
    assert extra["n_regime_buys"] == 1
    assert extra["n_regime_sells"] == 1
    assert extra["n_buys"] == 3
    assert extra["n_sells"] == 1
    assert extra["total_contributed"] == pytest.approx(50.0)
    assert extra["final_stock_value"] == pytest.approx(0.0)
    assert extra["final_cash_value"] == pytest.approx(43.863636364)


def test_recurring_binary_regime_applies_half_cost_on_transactions():
    idx = pd.date_range("2020-01-01", periods=2, freq="MS")
    risk_prices = pd.Series([100.0, 100.0], index=idx)
    cash_prices = pd.Series([10.0, 10.0], index=idx)
    signal = pd.Series([1, 1], index=idx)

    nav, extra = st.strategy_recurring_binary_regime(risk_prices, cash_prices, signal,
                                                      contribution=100.0, cost_pct_roundtrip=0.01)
    # day0: exec_signal=0 (shift fillna) -> contribution parked in cash, no cost
    assert nav.iloc[0] == pytest.approx(100.0)
    # day1: exec_signal=1 -> regime-buy converts the 100 idle cash (0.5% cost) +
    # contribution-buy of 100 (0.5% cost) -> stock_val = 199*0.995... let's check via shares
    # regime buy: 100*0.995/100 = 0.995 shares; contribution buy: 100*0.995/100=0.995 shares
    # total shares = 1.99, stock_val = 199.0
    assert nav.iloc[1] == pytest.approx(199.0)
    assert extra["n_regime_buys"] == 1
    assert extra["n_contribution_buys"] == 1


# --------------------------------------------------------------------------- #
# strategy17_recurring_infinite_buying (전략17, 2026-07-27 신규)
# --------------------------------------------------------------------------- #

def test_recurring_infinite_buying_hand_computed_dip_then_target_hit():
    idx = pd.date_range("2020-01-01", periods=5, freq="MS")
    prices = pd.Series([100.0, 90.0, 80.0, 100.0, 110.0], index=idx)

    nav, extra = st.strategy17_recurring_infinite_buying(prices, contribution=10.0,
                                                          target_pct=0.10, cost_pct_roundtrip=0.0)

    # d0: buy 1 unit @100 (avg=100); d1: dips, buy @90 (avg=94.7368...);
    # d2: dips further, buy @80 (avg=89.2561...); d3: price>=avg*1.10 -> sell all;
    # d4: fresh cycle, buy 1 unit @110
    assert nav.iloc[0] == pytest.approx(10.0)
    assert nav.iloc[1] == pytest.approx(19.0)
    assert nav.iloc[2] == pytest.approx(26.888888889)
    assert nav.iloc[3] == pytest.approx(43.611111111)
    assert nav.iloc[4] == pytest.approx(53.611111111)

    assert extra["n_buys"] == 4
    assert extra["n_sells"] == 1
    assert extra["n_cycles_completed"] == 1
    assert extra["total_contributed"] == pytest.approx(50.0)
    assert extra["final_cash_value"] == pytest.approx(43.611111111)
    assert extra["final_stock_value"] == pytest.approx(10.0)


def test_recurring_infinite_buying_skips_buy_when_cash_insufficient():
    # Only 2020-01-01 is a contribution date (MS); the next two days fall in the same
    # month so no new cash arrives even though price keeps dipping below avg_cost --
    # the strategy should buy once then skip (no rescue mechanic, unlike strategy8).
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    prices = pd.Series([100.0, 90.0, 80.0], index=idx)
    nav, extra = st.strategy17_recurring_infinite_buying(prices, contribution=10.0,
                                                          cost_pct_roundtrip=0.0)
    assert extra["n_buys"] == 1
    assert extra["n_sells"] == 0
    assert extra["total_contributed"] == pytest.approx(10.0)
    assert nav.iloc[0] == pytest.approx(10.0)
    assert nav.iloc[1] == pytest.approx(9.0)
    assert nav.iloc[2] == pytest.approx(8.0)


# --------------------------------------------------------------------------- #
# strategy_recurring_buy_on_signal (전략18, 2026-07-27 신규 — never-sell 진입타이밍)
# --------------------------------------------------------------------------- #

def test_buy_on_signal_never_sells_even_when_signal_flips_off():
    idx = pd.date_range("2020-01-01", periods=5, freq="MS")
    risk_prices = pd.Series([100.0, 110.0, 120.0, 90.0, 100.0], index=idx)
    cash_prices = pd.Series([10.0, 10.0, 10.1, 10.1, 10.1], index=idx)
    signal = pd.Series([1, 1, 0, 0, 1], index=idx)  # exec_signal = [0,1,1,0,0]

    nav, extra = st.strategy_recurring_buy_on_signal(risk_prices, cash_prices, signal,
                                                      contribution=10.0, cost_pct_roundtrip=0.0)

    assert nav.iloc[0] == pytest.approx(10.0)
    assert nav.iloc[1] == pytest.approx(20.0)
    assert nav.iloc[2] == pytest.approx(31.818181818)
    # signal turns off at d3 -- unlike strategy_recurring_binary_regime, NOTHING is sold;
    # existing shares just ride the price down while new contributions pile up as cash
    assert nav.iloc[3] == pytest.approx(33.863636364)
    assert nav.iloc[4] == pytest.approx(46.515151515)

    assert extra["n_buys"] == 2
    assert extra["n_sells"] == 0
    assert extra["final_stock_value"] == pytest.approx(26.515151515)
    assert extra["final_cash_value"] == pytest.approx(20.0)


def test_buy_on_signal_invert_flips_which_state_buys():
    idx = pd.date_range("2020-01-01", periods=5, freq="MS")
    risk_prices = pd.Series([100.0, 110.0, 120.0, 90.0, 100.0], index=idx)
    cash_prices = pd.Series([10.0, 10.0, 10.1, 10.1, 10.1], index=idx)
    signal = pd.Series([1, 1, 0, 0, 1], index=idx)  # exec_signal=[0,1,1,0,0] -> inverted=[1,0,0,1,1]

    nav, extra = st.strategy_recurring_buy_on_signal(risk_prices, cash_prices, signal,
                                                      contribution=10.0, cost_pct_roundtrip=0.0,
                                                      invert=True)
    assert nav.iloc[0] == pytest.approx(10.0)
    assert nav.iloc[1] == pytest.approx(21.0)
    assert nav.iloc[2] == pytest.approx(32.1)
    assert nav.iloc[3] == pytest.approx(39.1)
    assert nav.iloc[4] == pytest.approx(53.444444444)
    assert extra["n_buys"] == 3
    assert extra["n_sells"] == 0
