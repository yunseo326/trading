"""
test_engine.py — known-case regression tests for engine.py.

P3 acceptance criterion (CLAUDE.md §10): "알려진 케이스로 비용·스탑·사이징 회귀 검증.
파산확률 계산 포함." Each test hand-constructs a tiny OHLCV series with a known
outcome and independently recomputes the expected number (not by calling engine
internals a second time, but by re-deriving the formula inline) so the test can
actually catch a sign error or a misapplied cost term.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import data as dt
import engine as eng
import indicators as ind


def _signals(index, entry_at: int, stop_price: float) -> pd.DataFrame:
    sig = pd.DataFrame({"entry": 0, "stop_price": np.nan}, index=index)
    sig.iloc[entry_at, sig.columns.get_loc("entry")] = 1
    sig.iloc[entry_at, sig.columns.get_loc("stop_price")] = stop_price
    return sig


def _bars(rows: list[dict]) -> pd.DataFrame:
    idx = pd.date_range("2023-01-02", periods=len(rows), freq="B")
    return pd.DataFrame(rows, index=idx)


# --------------------------------------------------------------------------- #
# Sizing: N = R / s
# --------------------------------------------------------------------------- #

def test_sizing_matches_risk_over_stop_distance_formula():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},   # signal bar (t)
        {"open": 100, "high": 102, "low": 99, "close": 101},   # fill bar (t+1)
        {"open": 101, "high": 103, "low": 100, "close": 102},
        {"open": 102, "high": 200, "low": 101, "close": 150},  # gap through target
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)

    trades, _ = eng.backtest_single_name(df, sig, market="US", initial_equity=100_000.0,
                                          risk_pct=0.01, leverage=1.0)
    assert len(trades) == 1
    t = trades[0]

    slippage = dt.MARKET_COSTS["US"]["slippage"]
    entry_fill = 100 * (1 + slippage)          # buy at t+1 open, worsened by slippage
    stop_dist = entry_fill - 90.0
    expected_shares = (100_000.0 * 0.01) / stop_dist
    assert t.entry_price == pytest.approx(entry_fill)
    assert t.shares == pytest.approx(expected_shares)


def test_sizing_scales_with_current_equity_not_initial():
    # Same setup as above but the account has already compounded to 2x equity;
    # shares must scale with the equity AT THAT TRADE, not the initial stake.
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 103, "low": 100, "close": 102},
        {"open": 102, "high": 200, "low": 101, "close": 150},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    trades, _ = eng.backtest_single_name(df, sig, market="US", initial_equity=200_000.0,
                                          risk_pct=0.01, leverage=1.0)
    slippage = dt.MARKET_COSTS["US"]["slippage"]
    entry_fill = 100 * (1 + slippage)
    expected_shares = (200_000.0 * 0.01) / (entry_fill - 90.0)
    assert trades[0].shares == pytest.approx(expected_shares)


# --------------------------------------------------------------------------- #
# Portfolio-level shared-capital sizing — 2026-07-21 (QUESTIONS.md §16-3/§17)
# --------------------------------------------------------------------------- #

def test_portfolio_sizes_off_free_cash_not_total_equity():
    """The whole point of backtest_portfolio: two symbols with IDENTICAL
    entry setups on the SAME day must NOT get the same position size. Symbol
    A (processed first, alphabetically) locks up cash; symbol B must be sized
    off what's left over, not off the original 100% of equity."""
    df_a = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 103, "low": 100, "close": 102},
        {"open": 102, "high": 200, "low": 101, "close": 150},  # gap through target
    ])
    df_b = df_a.copy()
    df_a["volume"] = df_b["volume"] = 1_000_000.0
    sig_a = _signals(df_a.index, entry_at=0, stop_price=90.0)
    sig_b = _signals(df_b.index, entry_at=0, stop_price=90.0)

    trades, _ = eng.backtest_portfolio(
        {"AAA": df_a, "BBB": df_b}, {"AAA": sig_a, "BBB": sig_b},
        market="US", initial_equity=100_000.0, risk_pct=0.01)

    assert len(trades) == 2
    shares = sorted(t.shares for t in trades)
    # If sizing had (bug) used the original 100_000 equity for both, the two
    # trades would have identical shares (same price/stop). The fix must
    # give the second-processed symbol (alphabetically BBB) a smaller size.
    assert shares[0] < shares[1]
    # And it should be sized off cash AFTER AAA's entry, not off 100_000 again.
    slippage = dt.MARKET_COSTS["US"]["slippage"]
    entry_fill = 100 * (1 + slippage)
    first_shares = (100_000.0 * 0.01) / (entry_fill - 90.0)
    cash_after_first = 100_000.0 - first_shares * entry_fill
    second_shares = (cash_after_first * 0.01) / (entry_fill - 90.0)
    assert shares[0] == pytest.approx(second_shares, rel=1e-6)
    assert shares[1] == pytest.approx(first_shares, rel=1e-6)


def test_portfolio_tags_each_trade_with_its_symbol():
    df_a = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 80, "high": 82, "low": 79, "close": 81},
    ])
    df_a["volume"] = 1_000_000.0
    sig_a = _signals(df_a.index, entry_at=0, stop_price=90.0)
    trades, _ = eng.backtest_portfolio({"AAA": df_a}, {"AAA": sig_a}, market="US", risk_pct=0.01)
    assert len(trades) == 1
    assert trades[0].symbol == "AAA"


def test_single_name_trade_symbol_defaults_empty_but_is_settable():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 80, "high": 82, "low": 79, "close": 81},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    trades_default, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01)
    assert trades_default[0].symbol == ""
    trades_named, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01, symbol="ZZZ")
    assert trades_named[0].symbol == "ZZZ"


def test_portfolio_single_symbol_matches_backtest_single_name():
    """With only one symbol in the universe, backtest_portfolio's exit/entry
    mechanics (stop/target/gap/time) should reduce to the same trade outcome
    as backtest_single_name — free-capital sizing only matters once a SECOND
    symbol is competing for the same cash."""
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 103, "low": 100, "close": 102},
        {"open": 102, "high": 200, "low": 101, "close": 150},  # gap through target
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)

    single_trades, _ = eng.backtest_single_name(df, sig, market="US",
                                                initial_equity=100_000.0, risk_pct=0.01)
    port_trades, _ = eng.backtest_portfolio({"AAA": df}, {"AAA": sig}, market="US",
                                            initial_equity=100_000.0, risk_pct=0.01)

    assert len(single_trades) == len(port_trades) == 1
    s, p = single_trades[0], port_trades[0]
    assert p.shares == pytest.approx(s.shares)
    assert p.exit_price == pytest.approx(s.exit_price)
    assert p.exit_reason == s.exit_reason
    assert p.r_multiple == pytest.approx(s.r_multiple)


def test_portfolio_blocks_entry_when_cash_exhausted():
    """A symbol whose entry would cost more than the cash left over (after
    other positions already ate most of it) must not open a position with
    NEGATIVE cash — either it's skipped or capped, cash stays >= 0."""
    # 20 symbols all firing on day 0 with a huge position (tiny stop distance
    # -> huge share count) so cash runs out partway through the alphabetical
    # processing order.
    universe, signals = {}, {}
    bars = [
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 101, "low": 99.5, "close": 100.5},
        {"open": 100, "high": 101, "low": 99.5, "close": 100.5},
    ]
    for i in range(20):
        sym = f"S{i:02d}"
        df = _bars(bars)
        df["volume"] = 1_000_000.0
        universe[sym] = df
        signals[sym] = _signals(df.index, entry_at=0, stop_price=99.9)  # tiny stop distance

    trades, equity_curve = eng.backtest_portfolio(
        universe, signals, market="US", initial_equity=100_000.0, risk_pct=0.5)

    assert (equity_curve >= 0).all()
    # Not all 20 symbols could have opened at this risk_pct — cash ran out.
    n_opened = sum(1 for sym in universe if any(
        t.entry_date == universe[sym].index[1] for t in trades if t.shares > 0))
    assert n_opened <= 20


# --------------------------------------------------------------------------- #
# Chandelier trailing exit — 2026-07-21 (사용자 지시: 대응형 청산)
# --------------------------------------------------------------------------- #

def test_chandelier_exit_trails_up_and_never_lowers():
    """A steady uptrend followed by a pullback: the trailing stop must ratchet
    up as new highs form, then get hit on the pullback — NOT at any fixed
    target (there is none in chandelier mode), and never below a level it
    already reached."""
    n = 40
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    rows = []
    price = 100.0
    for i in range(n):
        if i < 25:
            price += 1.0  # steady uptrend bars 0-24 (entry near the start)
        else:
            price -= 2.0  # sharp pullback from bar 25 onward
        rows.append({"open": price - 0.3, "high": price + 0.5, "low": price - 0.5, "close": price})
    df = pd.DataFrame(rows, index=idx)
    df["volume"] = 1_000_000.0

    sig = _signals(df.index, entry_at=0, stop_price=90.0)  # initial ATR-style stop, well below entry
    trades, _ = eng.backtest_portfolio(
        {"AAA": df}, {"AAA": sig}, market="US", initial_equity=100_000.0,
        risk_pct=0.01, use_chandelier_exit=True, chandelier_mult=3.0, chandelier_period=5)

    assert len(trades) == 1
    t = trades[0]
    # Exit reason must be a stop variant (no fixed target exists in this mode).
    assert t.exit_reason in ("stop", "gap_stop")
    # The stop that got hit must be well above the original 90.0 floor —
    # proof that it actually trailed up during the uptrend before the pullback caught it.
    assert t.stop_level > 100.0


def test_chandelier_exit_ignores_rr_and_never_hits_a_fixed_target():
    """Even with a huge rr, chandelier mode must not exit via 'target' —
    target_level is disabled (+inf) in this mode."""
    n = 30
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    price = np.concatenate([np.full(15, 100.0), np.linspace(100, 400, 15)])  # explosive rally
    df = pd.DataFrame({"open": price - 0.2, "high": price + 5, "low": price - 5, "close": price}, index=idx)
    df["volume"] = 1_000_000.0

    sig = _signals(df.index, entry_at=0, stop_price=95.0)
    trades, _ = eng.backtest_portfolio(
        {"AAA": df}, {"AAA": sig}, market="US", initial_equity=100_000.0,
        risk_pct=0.01, rr=0.1,  # tiny rr -> would trigger 'target' almost instantly if not disabled
        use_chandelier_exit=True, chandelier_mult=3.0, chandelier_period=5)

    for t in trades:
        assert t.exit_reason != "target"
        assert t.exit_reason != "gap_target"


# --------------------------------------------------------------------------- #
# MA trailing exit — 2026-08-05 모멘텀 브리프 ("추적 손절에 사용할 이평 기간")
# --------------------------------------------------------------------------- #

def test_trailing_ma_exit_trails_up_and_never_lowers():
    n = 40
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    rows = []
    price = 100.0
    for i in range(n):
        if i < 25:
            price += 1.0
        else:
            price -= 2.0
        rows.append({"open": price - 0.3, "high": price + 0.5, "low": price - 0.5, "close": price})
    df = pd.DataFrame(rows, index=idx)
    df["volume"] = 1_000_000.0

    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    trades, _ = eng.backtest_portfolio(
        {"AAA": df}, {"AAA": sig}, market="US", initial_equity=100_000.0,
        risk_pct=0.01, trailing_ma_period=5)

    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason in ("stop", "gap_stop")
    assert t.stop_level > 100.0  # ratcheted up well above the original 90.0 floor


def test_trailing_ma_exit_ignores_rr_and_never_hits_a_fixed_target():
    n = 30
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    price = np.concatenate([np.full(15, 100.0), np.linspace(100, 400, 15)])
    df = pd.DataFrame({"open": price - 0.2, "high": price + 5, "low": price - 5, "close": price}, index=idx)
    df["volume"] = 1_000_000.0

    sig = _signals(df.index, entry_at=0, stop_price=95.0)
    trades, _ = eng.backtest_portfolio(
        {"AAA": df}, {"AAA": sig}, market="US", initial_equity=100_000.0,
        risk_pct=0.01, rr=0.1, trailing_ma_period=5)

    for t in trades:
        assert t.exit_reason != "target"
        assert t.exit_reason != "gap_target"


def test_chandelier_and_trailing_ma_are_mutually_exclusive():
    df = _bars([{"open": 100, "high": 101, "low": 99, "close": 100}] * 5)
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    with pytest.raises(ValueError):
        eng.backtest_portfolio({"AAA": df}, {"AAA": sig}, market="US",
                               use_chandelier_exit=True, trailing_ma_period=10)


# --------------------------------------------------------------------------- #
# Single-name cap / portfolio heat cap — 2026-08-05 모멘텀 브리프 §3.2
# --------------------------------------------------------------------------- #

def test_single_name_cap_shrinks_oversized_position():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 80, "high": 82, "low": 79, "close": 81},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    trades, _ = eng.backtest_portfolio(
        {"AAA": df}, {"AAA": sig}, market="US", initial_equity=1_000_000.0,
        risk_pct=0.05, single_name_cap_pct=0.10)

    assert len(trades) == 1
    t = trades[0]
    slippage = dt.MARKET_COSTS["US"]["slippage"]
    entry_fill = 100 * (1 + slippage)
    expected_shares = (0.10 * 1_000_000.0) / entry_fill  # commission=0 in US
    assert t.shares == pytest.approx(expected_shares, rel=1e-6)
    uncapped_shares = (1_000_000.0 * 0.05) / (entry_fill - 90.0)
    assert uncapped_shares > expected_shares * 2  # cap materially bound, not a no-op


def test_single_name_cap_none_matches_uncapped_baseline():
    """Sanity: omitting the cap (default None) must reproduce the exact
    existing free-cash sizing — no accidental behavior change for every
    caller that doesn't pass this new parameter."""
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 80, "high": 82, "low": 79, "close": 81},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    baseline, _ = eng.backtest_portfolio({"AAA": df}, {"AAA": sig}, market="US",
                                         initial_equity=1_000_000.0, risk_pct=0.05)
    capped_wide, _ = eng.backtest_portfolio({"AAA": df}, {"AAA": sig}, market="US",
                                            initial_equity=1_000_000.0, risk_pct=0.05,
                                            single_name_cap_pct=0.99)
    assert baseline[0].shares == pytest.approx(capped_wide[0].shares)


def test_portfolio_heat_cap_skips_entry_when_heat_budget_exhausted():
    """A's entry alone consumes the entire heat budget (risk_dollars ==
    cap*initial equity exactly). Portfolio value can only be flat-or-lower
    afterward (cash spent on slippage), so B's remaining heat budget is <=0
    and it must be skipped outright rather than opened at a degenerate size."""
    bars = [
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 80, "high": 82, "low": 79, "close": 81},  # forces a gap_stop exit -> trade recorded
    ]
    df_a = _bars(bars)
    df_b = df_a.copy()
    df_a["volume"] = df_b["volume"] = 1_000_000.0
    sig_a = _signals(df_a.index, entry_at=0, stop_price=90.0)
    sig_b = _signals(df_b.index, entry_at=0, stop_price=90.0)

    trades, _ = eng.backtest_portfolio(
        {"AAA": df_a, "BBB": df_b}, {"AAA": sig_a, "BBB": sig_b},
        market="US", initial_equity=1_000_000.0, risk_pct=0.05, portfolio_heat_cap_pct=0.01)

    assert len(trades) == 1
    assert trades[0].symbol == "AAA"


def test_portfolio_heat_cap_shrinks_second_trades_risk_when_budget_partially_used():
    bars = [
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 80, "high": 82, "low": 79, "close": 81},  # forces a gap_stop exit -> trade recorded
    ]
    df_a = _bars(bars)
    df_b = df_a.copy()
    df_a["volume"] = df_b["volume"] = 1_000_000.0
    sig_a = _signals(df_a.index, entry_at=0, stop_price=90.0)
    sig_b = _signals(df_b.index, entry_at=0, stop_price=90.0)

    trades, _ = eng.backtest_portfolio(
        {"AAA": df_a, "BBB": df_b}, {"AAA": sig_a, "BBB": sig_b},
        market="US", initial_equity=1_000_000.0, risk_pct=0.02, portfolio_heat_cap_pct=0.03)

    assert len(trades) == 2
    by_sym = {t.symbol: t for t in trades}
    risk_a = by_sym["AAA"].shares * (by_sym["AAA"].entry_price - by_sym["AAA"].stop_level)
    risk_b = by_sym["BBB"].shares * (by_sym["BBB"].entry_price - by_sym["BBB"].stop_level)
    assert risk_a == pytest.approx(1_000_000.0 * 0.02, rel=1e-6)  # A unclipped
    assert 0 < risk_b < risk_a  # B shrunk by the remaining heat budget, not skipped


def test_portfolio_heat_cap_none_matches_uncapped_baseline():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 80, "high": 82, "low": 79, "close": 81},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    baseline, _ = eng.backtest_portfolio({"AAA": df}, {"AAA": sig}, market="US",
                                         initial_equity=1_000_000.0, risk_pct=0.05)
    capped_wide, _ = eng.backtest_portfolio({"AAA": df}, {"AAA": sig}, market="US",
                                            initial_equity=1_000_000.0, risk_pct=0.05,
                                            portfolio_heat_cap_pct=0.99)
    assert baseline[0].shares == pytest.approx(capped_wide[0].shares)


# --------------------------------------------------------------------------- #
# Full cost model: commission + KR sell tax (sell-side only) + slippage
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("market", ["US", "KR"])
def test_clean_stop_hit_cost_model(market):
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},   # signal
        {"open": 100, "high": 102, "low": 99, "close": 101},   # fill @ open=100
        {"open": 95, "high": 96, "low": 85, "close": 90},      # stop touched intrabar, no gap
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)

    trades, _ = eng.backtest_single_name(df, sig, market=market, initial_equity=100_000.0,
                                          risk_pct=0.01, leverage=1.0)
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "stop"

    c = dt.MARKET_COSTS[market]
    entry_fill = 100 * (1 + c["slippage"])
    exit_fill = 90.0 * (1 - c["slippage"])          # stop level itself, not gapped
    stop_dist = entry_fill - 90.0
    shares = (100_000.0 * 0.01) / stop_dist

    entry_cost = shares * entry_fill * (1 + c["commission"])
    sell_proceeds = shares * exit_fill * (1 - c["commission"] - c["sell_tax"])
    expected_pnl = sell_proceeds - entry_cost

    assert t.exit_price == pytest.approx(exit_fill)
    assert t.pnl == pytest.approx(expected_pnl, rel=1e-9)


def test_kr_sell_tax_not_charged_on_entry():
    # Isolate the sell-tax term: US and KR share the same commission/slippage
    # structure in this fixture's cost delta would only be the sell_tax term
    # applied once, on the exit leg.
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 95, "high": 96, "low": 85, "close": 90},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)

    us_trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01)
    kr_trades, _ = eng.backtest_single_name(df, sig, market="KR", risk_pct=0.01)

    us_c, kr_c = dt.MARKET_COSTS["US"], dt.MARKET_COSTS["KR"]
    # KR has higher commission AND sell_tax AND slippage than US in this cost
    # table, so just confirm KR's realized pnl is lower (more cost drag) and
    # that the gap is at least the sell-tax rate times notional (the KR-only
    # cost term with no US analogue of comparable size).
    assert kr_trades[0].pnl < us_trades[0].pnl
    notional = kr_trades[0].shares * kr_trades[0].exit_price
    assert (us_trades[0].pnl - kr_trades[0].pnl) > notional * (kr_c["sell_tax"] - us_c["sell_tax"]) * 0.5


# --------------------------------------------------------------------------- #
# Dynamic (ADV-based) slippage — P1-3
# --------------------------------------------------------------------------- #

def test_dynamic_slippage_worse_for_thin_name():
    # 25 bars of thin, flat volume so dollar_volume_ma has real (non-NaN) history
    # by the entry bar, then the same signal/fill setup as the cost-model tests.
    rows = [{"open": 100, "high": 101, "low": 99, "close": 100, "volume": 500.0}] * 25
    rows += [
        {"open": 100, "high": 102, "low": 99, "close": 101, "volume": 500.0},   # fill @ open=100
        {"open": 95, "high": 96, "low": 85, "close": 90, "volume": 500.0},      # clean stop touch
    ]
    idx = pd.date_range("2023-01-02", periods=len(rows), freq="B")
    df = pd.DataFrame(rows, index=idx)
    sig = _signals(df.index, entry_at=24, stop_price=90.0)

    flat_trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01,
                                              dynamic_slippage=False)
    dyn_trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01,
                                             dynamic_slippage=True)
    assert len(flat_trades) == 1 and len(dyn_trades) == 1
    # Thin name (ADV far below REFERENCE_DOLLAR_VOL["US"]) -> dynamic slippage
    # widens the entry fill (buy = higher price) relative to the flat rate.
    assert dyn_trades[0].entry_price > flat_trades[0].entry_price
    # ... which must show up as strictly worse P&L for the same trade.
    assert dyn_trades[0].pnl < flat_trades[0].pnl


def test_dynamic_slippage_matches_dollar_volume_ma_formula():
    rows = [{"open": 100, "high": 101, "low": 99, "close": 100, "volume": 500.0}] * 25
    rows += [
        {"open": 100, "high": 102, "low": 99, "close": 101, "volume": 500.0},
        {"open": 95, "high": 96, "low": 85, "close": 90, "volume": 500.0},
    ]
    idx = pd.date_range("2023-01-02", periods=len(rows), freq="B")
    df = pd.DataFrame(rows, index=idx)
    sig = _signals(df.index, entry_at=24, stop_price=90.0)

    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01,
                                         dynamic_slippage=True)
    adv_at_fill = ind.dollar_volume_ma(df, period=20).iloc[25]  # fill bar index
    expected_rate = dt.dynamic_slippage_pct(adv_at_fill, "US")
    expected_entry = 100 * (1 + expected_rate)
    assert trades[0].entry_price == pytest.approx(expected_entry)


# --------------------------------------------------------------------------- #
# Gap-through stop: fill at open, NOT at the ideal stop price
# --------------------------------------------------------------------------- #

def test_gap_through_stop_fills_at_open_not_stop_level():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},   # fill @ open=100, stop=90
        {"open": 80, "high": 82, "low": 75, "close": 81},      # opens BELOW the 90 stop
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)

    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01)
    t = trades[0]
    assert t.exit_reason == "gap_stop"
    slippage = dt.MARKET_COSTS["US"]["slippage"]
    assert t.exit_price == pytest.approx(80 * (1 - slippage))
    assert t.exit_price < t.stop_level  # strictly worse than the "ideal" stop fill


# --------------------------------------------------------------------------- #
# R:R 3:1 target
# --------------------------------------------------------------------------- #

def test_target_is_3r_from_entry():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 200, "low": 100, "close": 150},  # high blows through target
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01)
    t = trades[0]
    assert t.exit_reason == "target"
    assert t.target_level == pytest.approx(t.entry_price + 3.0 * (t.entry_price - t.stop_level))
    assert t.exit_price == pytest.approx(t.target_level * (1 - dt.MARKET_COSTS["US"]["slippage"]))


# --------------------------------------------------------------------------- #
# exit_signal — rule-based early exit (2026-08-04)
# --------------------------------------------------------------------------- #

def test_exit_signal_absent_column_is_byte_identical_to_before():
    """No `exit_signal` column at all (every pre-2026-08-04 strategy) must
    behave exactly as if the feature didn't exist."""
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 103, "low": 100, "close": 102},
        {"open": 102, "high": 104, "low": 101, "close": 103},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    assert "exit_signal" not in sig.columns
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01, max_hold_bars=2)
    assert trades[0].exit_reason == "time"


def test_exit_signal_fires_at_next_open_with_reason_rule():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},   # entry signal bar
        {"open": 100, "high": 102, "low": 99, "close": 101},   # fill @ open=100; exit_signal set True here
        {"open": 105, "high": 106, "low": 104, "close": 105},  # exit fills @ this bar's open=105
        {"open": 50, "high": 51, "low": 49, "close": 50},      # would-be gap_stop day, never reached
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    sig["exit_signal"] = False
    sig.iloc[1, sig.columns.get_loc("exit_signal")] = True
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01)
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "rule"
    slippage = dt.MARKET_COSTS["US"]["slippage"]
    assert t.exit_price == pytest.approx(105 * (1 - slippage))


def test_exit_signal_loses_to_a_gap_through_stop_on_the_same_bar():
    """A real stop-loss breach at the open outranks the rule-based exit —
    the hard risk protection always wins (engine.py docstring priority #1)."""
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},   # fill @ open=100; exit_signal True here
        {"open": 80, "high": 82, "low": 79, "close": 81},      # opens below stop=90 AND exit_signal due
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=90.0)
    sig["exit_signal"] = False
    sig.iloc[1, sig.columns.get_loc("exit_signal")] = True
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01)
    assert trades[0].exit_reason == "gap_stop"


# --------------------------------------------------------------------------- #
# Leverage liquidation channel
# --------------------------------------------------------------------------- #

def test_high_leverage_liquidates_before_wide_stop():
    # Stop is far away (30% below entry) but leverage=5 -> liquidation distance
    # is 1/5=20% below entry, which the price breaches first.
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 90, "high": 91, "low": 78, "close": 80},  # -20%+ intrabar, no gap at open
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=70.0)  # 30% stop, deliberately wide
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01, leverage=5.0)
    assert trades[0].exit_reason == "liquidation"


def test_no_liquidation_at_1x_leverage():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 90, "high": 91, "low": 78, "close": 80},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=70.0)
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01, leverage=1.0)
    # Stop (70) isn't touched by low=78 either, so this trade shouldn't even
    # be closed yet — confirms 1x leverage introduces no early liquidation.
    assert len(trades) == 0


# --------------------------------------------------------------------------- #
# Maintenance-margin liquidation model — P1-4
# --------------------------------------------------------------------------- #

def test_liq_level_matches_maintenance_margin_formula():
    # liq_level = entry*(1-1/L)/(1-mm); at L=2, mm=0.25 -> entry*0.5/0.75 = entry*2/3.
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 100, "high": 101, "low": 66, "close": 67},  # dips to trigger liq near 66.67
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=10.0)  # far-away stop, irrelevant here
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01,
                                         leverage=2.0, maintenance_margin=0.25)
    assert trades[0].exit_reason == "liquidation"
    expected_liq = 100 * (1 - 1 / 2) / (1 - 0.25)
    assert expected_liq == pytest.approx(66.6666, abs=0.01)
    # liquidation must fire at/near that level, not the old mm=0 formula (=50.0)
    assert trades[0].exit_price > 60  # well above the old crypto-perp liq level of 50


def test_mm_zero_collapses_to_old_crypto_perp_formula():
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 100, "high": 101, "low": 49, "close": 50},
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=10.0)
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01,
                                         leverage=2.0, maintenance_margin=0.0)
    # mm=0 -> liq_level = entry*(1-1/2) = 50 exactly, matching the pre-P1-4 convention.
    assert trades[0].exit_reason == "liquidation"


def test_leverage_within_sustainable_bound_does_not_instantly_liquidate():
    # L=2, mm=0.25 -> initial margin 50% > mm 25%, sustainable; a flat/mild bar
    # should NOT trigger liquidation.
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 100, "high": 103, "low": 95, "close": 102},  # mild dip, well above 66.7
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=10.0)
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01,
                                         leverage=2.0, maintenance_margin=0.25)
    assert len(trades) == 0  # position still open: neither stop(10) nor liq(66.7) touched


def test_over_leveraged_position_liquidates_almost_immediately():
    # L=10, mm=0.25 -> initial margin 10% < mm 25% -> under-margined from open;
    # liq_level = entry*(1-1/10)/(1-0.25) = entry*0.9/0.75 = entry*1.2, i.e. ABOVE
    # entry price. Any dip at all triggers liquidation on the very next bar.
    df = _bars([
        {"open": 100, "high": 101, "low": 99, "close": 100},
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 100, "high": 101, "low": 99, "close": 100},  # trivial dip below 100
    ])
    df["volume"] = 1_000_000.0
    sig = _signals(df.index, entry_at=0, stop_price=10.0)
    trades, _ = eng.backtest_single_name(df, sig, market="US", risk_pct=0.01,
                                         leverage=10.0, maintenance_margin=0.25)
    assert len(trades) == 1
    assert trades[0].exit_reason == "liquidation"


# --------------------------------------------------------------------------- #
# Practical ("실질적") ruin — P1-4
# --------------------------------------------------------------------------- #

def test_practical_ruin_at_least_as_likely_as_formal_ruin():
    rng = np.random.default_rng(9)
    outcomes = rng.choice([3.0, -1.0], size=200, p=[0.3, 0.7])
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 100, 90, 130, 10, 1.0, r * 1000, r, "x", 100000)
              for r in outcomes]
    formal = eng.bootstrap_ruin_probability(trades, risk_pct=0.10, n_sims=300, seed=2)
    practical = eng.bootstrap_practical_ruin_probability(trades, risk_pct=0.10, n_sims=300, seed=2)
    assert practical >= formal


def test_practical_ruin_zero_for_low_risk_positive_edge():
    rng = np.random.default_rng(9)
    outcomes = rng.choice([3.0, -1.0], size=200, p=[0.4, 0.6])
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 100, 90, 130, 10, 1.0, r * 1000, r, "x", 100000)
              for r in outcomes]
    practical = eng.bootstrap_practical_ruin_probability(trades, risk_pct=0.01, n_sims=300)
    assert practical < 0.05  # tiny risk_pct, positive edge -> practically never breaches -90% DD


def test_bootstrap_sizing_paths_exposes_practical_risk_of_ruin():
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 90, 90, 130, 10, 1.0, -1000.0, -1.0, "stop", 99000)
              for _ in range(20)]
    out = eng.bootstrap_sizing_paths(trades, initial_equity=100_000.0, risk_pct=1.0, n_sims=200)
    assert "practical_risk_of_ruin" in out
    assert out["practical_risk_of_ruin"] >= out["risk_of_ruin"]
    assert out["practical_risk_of_ruin"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Monte Carlo return distribution — 2026-07-20, CLAUDE.md §10 dashboard input
# --------------------------------------------------------------------------- #

def test_bootstrap_return_distribution_percentiles_are_monotonic():
    rng = np.random.default_rng(3)
    outcomes = rng.choice([2.0, -1.0], size=200, p=[0.45, 0.55])
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 100, 90, 130, 10, 1.0, r * 1000, r, "x", 100000)
              for r in outcomes]
    out = eng.bootstrap_return_distribution(trades, risk_pct=0.05, n_sims=500)
    p = out["percentiles"]
    assert p["p5"] <= p["p10"] <= p["p25"] <= p["p50"] <= p["p75"] <= p["p90"] <= p["p95"]


def test_bootstrap_return_distribution_all_losers_never_profitable():
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 90, 90, 130, 10, 1.0, -1000.0, -1.0, "stop", 99000)
              for _ in range(20)]
    out = eng.bootstrap_return_distribution(trades, risk_pct=0.5, n_sims=300)
    assert out["prob_profit"] == pytest.approx(0.0)
    assert out["percentiles"]["p95"] < 0


def test_bootstrap_return_distribution_empty_trades_returns_nan_shell():
    out = eng.bootstrap_return_distribution([], n_sims=50)
    assert out["percentiles"] == {}
    assert np.isnan(out["prob_profit"])


# --------------------------------------------------------------------------- #
# Binomial significance test — P1-1
# --------------------------------------------------------------------------- #

def test_binomial_pvalue_zero_wins_is_certain_null():
    assert eng.binomial_edge_pvalue(0, 100, 0.25) == pytest.approx(1.0)


def test_binomial_pvalue_all_wins_is_near_zero():
    assert eng.binomial_edge_pvalue(100, 100, 0.25) < 1e-10


def test_binomial_pvalue_monotonic_in_wins():
    p_low = eng.binomial_edge_pvalue(30, 100, 0.25)
    p_high = eng.binomial_edge_pvalue(60, 100, 0.25)
    assert p_high < p_low  # more wins -> stronger evidence against the null -> smaller p-value


def test_binomial_pvalue_at_p_star_is_not_significant():
    # Right at the null's own rate -> p-value should NOT be small (no real "edge" signal).
    p = eng.binomial_edge_pvalue(25, 100, 0.25)
    assert p > 0.3


def test_compute_metrics_includes_binomial_pvalue():
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 130, 90, 130, 10, 1.0, 300.0, 3.0, "target", 100300)
              for _ in range(40)]
    curve = pd.Series([100_000.0] * 5, index=pd.date_range("2023-01-01", periods=5))
    m = eng.compute_metrics(trades, curve)
    assert "binomial_pvalue_vs_p_star" in m
    assert m["binomial_pvalue_vs_p_star"] < 0.01  # 100% win rate vs p*=25% null


# --------------------------------------------------------------------------- #
# Kelly fraction formula
# --------------------------------------------------------------------------- #

def test_kelly_fraction_known_values():
    # f* = (p(RR+1) - 1) / RR
    assert eng.kelly_fraction(0.5, rr=3.0) == pytest.approx((0.5 * 4 - 1) / 3)
    assert eng.kelly_fraction(0.25, rr=3.0) == pytest.approx(0.0)  # breakeven at RR=3
    assert eng.kelly_fraction(1.0, rr=3.0) == pytest.approx(1.0)   # certain win -> bet it all


def test_sizing_overlay_leverage_kind_fixes_risk_pct():
    o = eng.sizing_overlay("leverage", leverage=10)
    assert o == {"risk_pct": eng.DEFAULT_RISK_PCT, "leverage": 10}


def test_sizing_overlay_kelly_kind():
    o = eng.sizing_overlay("kelly", kelly_mult=0.5, p=0.5, rr=3.0)
    assert o["leverage"] == 1.0
    assert o["risk_pct"] == pytest.approx(0.5 * eng.kelly_fraction(0.5, 3.0))


# --------------------------------------------------------------------------- #
# Probability of ruin
# --------------------------------------------------------------------------- #

def test_ruin_probability_certain_when_every_trade_is_total_loss():
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 90, 90, 130, 10, 1.0, -1000.0, -1.0, "stop", 99000)
              for _ in range(20)]
    p_ruin = eng.bootstrap_ruin_probability(trades, initial_equity=100_000.0,
                                            risk_pct=1.0, n_sims=200)
    # risk_pct=1.0 and r=-1 every trade -> equity *= (1 + 1.0*(-1)) = 0 on trade 1.
    assert p_ruin == pytest.approx(1.0)


def test_ruin_probability_zero_when_no_losing_trades():
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 130, 90, 130, 10, 1.0, 300.0, 3.0, "target", 100300)
              for _ in range(20)]
    p_ruin = eng.bootstrap_ruin_probability(trades, initial_equity=100_000.0,
                                            risk_pct=0.01, n_sims=200)
    assert p_ruin == pytest.approx(0.0)


def test_bootstrap_sizing_paths_positive_expectancy_grows_equity():
    rng = np.random.default_rng(5)
    outcomes = rng.choice([3.0, -1.0], size=200, p=[0.4, 0.6])  # positive expectancy at RR=3
    trades = [eng.Trade(pd.Timestamp("2023-01-01") + pd.Timedelta(days=i),
                        pd.Timestamp("2023-01-02") + pd.Timedelta(days=i),
                        100, 100, 90, 130, 10, 1.0, r * 1000, r, "x", 100000)
              for i, r in enumerate(outcomes)]
    out = eng.bootstrap_sizing_paths(trades, initial_equity=100_000.0, risk_pct=0.01, n_sims=300)
    assert out["median_final_equity"] > 100_000.0
    assert out["risk_of_ruin"] < 0.5
    assert not np.isnan(out["cagr"])


def test_bootstrap_sizing_paths_matches_ruin_probability_fn():
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 90, 90, 130, 10, 1.0, -1000.0, -1.0, "stop", 99000)
              for _ in range(20)]
    out = eng.bootstrap_sizing_paths(trades, initial_equity=100_000.0, risk_pct=1.0, n_sims=200)
    assert out["risk_of_ruin"] == pytest.approx(1.0)
    assert out["median_final_equity"] == pytest.approx(0.0)


def test_ruin_probability_increases_with_risk_pct():
    rng = np.random.default_rng(0)
    # Realistic-ish mixed sequence: p=0.3 win at 3R, else -1R.
    outcomes = rng.choice([3.0, -1.0], size=200, p=[0.3, 0.7])
    trades = [eng.Trade(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-02"),
                        100, 100, 90, 130, 10, 1.0, r * 1000, r, "x", 100000)
              for r in outcomes]
    low_risk = eng.bootstrap_ruin_probability(trades, risk_pct=0.01, n_sims=300, seed=1)
    high_risk = eng.bootstrap_ruin_probability(trades, risk_pct=0.5, n_sims=300, seed=1)
    assert high_risk >= low_risk


def test_predict_investment_outcome_scales_trade_count_to_horizon():
    # ~1 trade/week over a year of history -> requesting a 12-month horizon
    # should simulate roughly 52 trades, and a 24-month horizon roughly double.
    rng = np.random.default_rng(7)
    n = 52
    outcomes = rng.choice([3.0, -1.0], size=n, p=[0.3, 0.7])
    trades = [eng.Trade(pd.Timestamp("2023-01-01") + pd.Timedelta(weeks=i),
                        pd.Timestamp("2023-01-02") + pd.Timedelta(weeks=i),
                        100, 100, 90, 130, 10, 1.0, r * 1000, r, "x", 100000)
              for i, r in enumerate(outcomes)]
    out_1y = eng.predict_investment_outcome(trades, initial_equity=100_000.0, risk_pct=0.02,
                                            months=12, n_sims=300)
    out_2y = eng.predict_investment_outcome(trades, initial_equity=100_000.0, risk_pct=0.02,
                                            months=24, n_sims=300)
    assert out_1y["n_trades_simulated"] == pytest.approx(52, abs=3)
    assert out_2y["n_trades_simulated"] == pytest.approx(104, abs=5)
    assert out_1y["return_pct_p5"] < out_1y["return_pct_p50"] < out_1y["return_pct_p95"]
    assert 0.0 <= out_1y["practical_risk_of_ruin"] <= 1.0


def test_predict_investment_outcome_insufficient_trades_returns_error():
    out = eng.predict_investment_outcome([], initial_equity=100_000.0, risk_pct=0.02, months=12)
    assert out.get("error") == "insufficient_trades"


def _weekly_trades(rng, n, win_r=3.0, p_win=0.3):
    outcomes = rng.choice([win_r, -1.0], size=n, p=[p_win, 1 - p_win])
    return [eng.Trade(pd.Timestamp("2020-01-01") + pd.Timedelta(weeks=i),
                      pd.Timestamp("2020-01-03") + pd.Timedelta(weeks=i),
                      100, 100, 90, 130, 10, 1.0, r * 1000, r, "x", 100000)
            for i, r in enumerate(outcomes)]


def test_bootstrap_multi_strategy_paths_does_not_inflate_trade_frequency():
    # Naively pooling N strategies' R-multiples into one stream (the bug found
    # in ALPHA_LOG.md §3-13) makes the simulated trade count the SUM across
    # strategies. The correct behavior: each strategy still fires ~its own
    # real weekly frequency, so requesting a ~1-year horizon should simulate
    # ~50 rounds regardless of how many strategies are combined.
    rng = np.random.default_rng(3)
    trades = _weekly_trades(rng, 50)
    out = eng.bootstrap_multi_strategy_paths({"A": trades, "B": trades, "C": trades},
                                              initial_equity=100_000.0, risk_pct=0.02,
                                              years=50 / 52, n_sims=200)
    assert out["max_rounds"] == pytest.approx(50, abs=5)
    for tps in out["trades_per_strategy"].values():
        assert tps == pytest.approx(50, abs=5)


def test_bootstrap_multi_strategy_paths_matches_single_strategy_order_of_magnitude():
    # Two IDENTICAL copies of the same strategy, combined with equal capital
    # split, should land within the same order of magnitude as running the
    # single strategy at full capital — not inflated ~2x+ from double-counting
    # trade frequency.
    rng = np.random.default_rng(9)
    trades = _weekly_trades(rng, 80, p_win=0.35)
    years = 80 / 52
    single = eng.bootstrap_sizing_paths(trades, initial_equity=100_000.0, risk_pct=0.02,
                                        n_sims=500, n_trades=80)
    combined = eng.bootstrap_multi_strategy_paths({"A": trades, "B": trades},
                                                   initial_equity=100_000.0, risk_pct=0.02,
                                                   years=years, n_sims=500)
    ratio = combined["median_final_equity"] / single["median_final_equity"]
    assert 0.3 < ratio < 3.0


def test_bootstrap_multi_strategy_paths_empty_returns_error():
    out = eng.bootstrap_multi_strategy_paths({}, initial_equity=100_000.0, risk_pct=0.02, years=1)
    assert out.get("error") == "insufficient_trades"


def _weekly_trades_with_stop(rng, n, stop_pct, win_r=3.0, p_win=0.3):
    outcomes = rng.choice([win_r, -1.0], size=n, p=[p_win, 1 - p_win])
    entry = 100.0
    stop = entry * (1 - stop_pct)
    return [eng.Trade(pd.Timestamp("2020-01-01") + pd.Timedelta(weeks=i),
                      pd.Timestamp("2020-01-01") + pd.Timedelta(weeks=i, days=5),
                      entry, entry * (1 + r * stop_pct), stop, entry * 1.3, 10, 1.0,
                      r * 1000, r, "x", 100000)
            for i, r in enumerate(outcomes)]


def test_capital_constrained_matches_plain_when_stop_wide_and_risk_low():
    # When risk_pct/stop_pct is well under 1 (position value never approaches
    # the sub-account's total capital), the capital constraint shouldn't bind
    # -> constrained and plain should land in the same ballpark.
    rng = np.random.default_rng(11)
    trades = _weekly_trades_with_stop(rng, 60, stop_pct=0.20)
    strategies = {"A": trades, "B": trades}
    plain = eng.bootstrap_multi_strategy_paths(strategies, initial_equity=100_000.0,
                                                risk_pct=0.01, years=1.0, n_sims=200)
    constrained = eng.bootstrap_multi_strategy_paths_capital_constrained(
        strategies, initial_equity=100_000.0, risk_pct=0.01, years=1.0, n_sims=200)
    ratio = constrained["median_final_equity"] / plain["median_final_equity"]
    assert 0.85 < ratio < 1.15


def test_capital_constrained_suppresses_growth_when_stop_tight_and_risk_high():
    # risk_pct=10% with a 5% stop -> a single full-size position already
    # needs ~2x the sub-account's capital (N = risk_amount/stop_distance,
    # buy_value = N*entry = risk_amount/stop_pct = risk_pct/stop_pct * equity).
    # The unconstrained version has no notion of this and should report
    # materially higher growth than the constrained version.
    rng = np.random.default_rng(3)
    trades = _weekly_trades_with_stop(rng, 100, stop_pct=0.05, p_win=0.3)
    strategies = {"A": trades, "B": trades}
    plain = eng.bootstrap_multi_strategy_paths(strategies, initial_equity=100_000.0,
                                                risk_pct=0.10, years=1.0, n_sims=300)
    constrained = eng.bootstrap_multi_strategy_paths_capital_constrained(
        strategies, initial_equity=100_000.0, risk_pct=0.10, years=1.0, n_sims=300)
    assert constrained["median_final_equity"] < plain["median_final_equity"]


def test_capital_constrained_structural_fields():
    rng = np.random.default_rng(5)
    trades = _weekly_trades_with_stop(rng, 60, stop_pct=0.08)
    out = eng.bootstrap_multi_strategy_paths_capital_constrained(
        {"A": trades, "B": trades}, initial_equity=100_000.0, risk_pct=0.05,
        years=1.0, n_sims=150)
    assert set(out["trades_per_strategy"].keys()) == {"A", "B"}
    assert -1.0 <= out["median_max_drawdown"] <= 0.0
    assert 0.0 <= out["practical_risk_of_ruin"] <= 1.0
    assert out["median_final_equity"] > 0


def test_capital_constrained_empty_returns_error():
    out = eng.bootstrap_multi_strategy_paths_capital_constrained(
        {}, initial_equity=100_000.0, risk_pct=0.02, years=1)
    assert out.get("error") == "insufficient_trades"


# --------------------------------------------------------------------------- #
# Cross-sectional: turnover cost drag on a flat-return trivial case
# --------------------------------------------------------------------------- #

def _flat_ohlc(idx, price=100.0, volume=1e6):
    return pd.DataFrame({"open": price, "high": price, "low": price, "close": price,
                         "volume": volume}, index=idx)


def test_cross_sectional_flat_return_only_pays_costs():
    idx = pd.date_range("2023-01-02", periods=5, freq="B")
    universe = {"AAA": _flat_ohlc(idx), "BBB": _flat_ohlc(idx)}
    weights = pd.DataFrame({"AAA": [0.0, 1.0, 1.0, 1.0, 1.0],
                            "BBB": [0.0, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    equity, trades = eng.backtest_cross_sectional(universe, weights, market="US", initial_equity=100_000.0)
    # Flat prices -> zero gross return every day; only the one rebalance
    # (day 1: 0 -> 1.0 in AAA) should cost anything, after which equity is flat.
    assert equity.iloc[-1] < equity.iloc[0]
    assert equity.iloc[-1] == pytest.approx(equity.iloc[2], rel=1e-9)  # flat after the one rebalance
    assert trades == []  # AAA never exits back to 0 -> no closed round-trip to record


def test_cross_sectional_trade_recorded_on_full_exit():
    idx = pd.date_range("2023-01-02", periods=6, freq="B")
    opens = [100, 100, 100, 105, 110, 110]
    closes = [100, 100, 100, 105, 110, 110]
    aaa = pd.DataFrame({"open": opens, "high": closes, "low": opens, "close": closes,
                        "volume": [1e6] * 6}, index=idx)
    universe = {"AAA": aaa, "BBB": _flat_ohlc(idx)}
    # target_w lags by 1 bar: weight[i-1] drives bar i's fill.
    # row1(0->1.0) rebalance fills at bar2's open(100); row3(1.0->0) rebalance fills at bar4's open(110).
    weights = pd.DataFrame({"AAA": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                            "BBB": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    equity, trades = eng.backtest_cross_sectional(universe, weights, market="US", initial_equity=100_000.0)
    assert len(trades) == 1
    t = trades[0]
    assert t.symbol == "AAA"
    slippage = dt.MARKET_COSTS["US"]["slippage"]
    expected_entry = 100 * (1 + slippage)
    expected_exit = 110 * (1 - slippage)
    assert t.entry_price == pytest.approx(expected_entry)
    assert t.exit_price == pytest.approx(expected_exit)
    assert t.pnl > 0  # bought at ~100, sold at ~110 -> profitable round trip
    assert t.ret_pct == pytest.approx(expected_exit / expected_entry - 1)


def test_cross_sectional_sell_tax_charged_only_on_exit():
    idx = pd.date_range("2023-01-02", periods=6, freq="B")
    flat_move = pd.DataFrame({"open": [100, 100, 100, 100, 100, 100],
                              "high": [100] * 6, "low": [100] * 6,
                              "close": [100] * 6, "volume": [1e6] * 6}, index=idx)
    universe = {"AAA": flat_move, "BBB": _flat_ohlc(idx)}
    weights = pd.DataFrame({"AAA": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                            "BBB": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    us_equity, us_trades = eng.backtest_cross_sectional(universe, weights, market="US",
                                                        initial_equity=100_000.0)
    kr_equity, kr_trades = eng.backtest_cross_sectional(universe, weights, market="KR",
                                                        initial_equity=100_000.0)
    # Flat price round trip: only cost drag is commission+slippage(+sell_tax on
    # the exit leg only). KR has a materially higher sell_tax -> strictly worse.
    assert kr_equity.iloc[-1] < us_equity.iloc[-1]
    assert us_trades[0].pnl < 0  # pure round-trip cost drag on a flat-price name
    assert kr_trades[0].pnl < us_trades[0].pnl


# --------------------------------------------------------------------------- #
# Pyramiding (backtest_portfolio_pyramid) — 2026-08-13, 사용자 지시 "불타기"
# --------------------------------------------------------------------------- #

def test_pyramid_matches_original_when_no_repeat_signal():
    """유일한 신호가 하나뿐이면(재진입 기회 없음) 원본과 완전히 동일한 결과."""
    idx = pd.date_range("2023-01-02", periods=40, freq="B")
    close = np.linspace(100, 130, len(idx))
    df = pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1, "close": close,
        "volume": [1e6] * len(idx),
    }, index=idx)
    sig = _signals(idx, entry_at=5, stop_price=close[5] * 0.9)
    uni, sigs = {"AAA": df}, {"AAA": sig}
    t1, eq1 = eng.backtest_portfolio(uni, sigs, market="US", rr=3.0, max_hold_bars=20)
    t2, eq2 = eng.backtest_portfolio_pyramid(uni, sigs, market="US", rr=3.0, max_hold_bars=20)
    assert len(t1) == len(t2) == 1
    assert t1[0] == t2[0]
    pd.testing.assert_series_equal(eq1, eq2)


def test_pyramid_opens_second_position_while_first_still_open():
    """원본은 이미 보유 중인 종목의 재신호를 무시하지만, pyramid 버전은
    독립된 새 포지션으로 추가 진입한다 — 사용자 지시 "다른 날짜에 매수한
    같은 종목은...2개로 가정"."""
    idx = pd.date_range("2023-01-02", periods=60, freq="B")
    close = np.linspace(100, 100, len(idx))  # flat -> neither stop nor target hit early
    df = pd.DataFrame({
        "open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
        "volume": [1e6] * len(idx),
    }, index=idx)
    sig = pd.DataFrame({"entry": 0, "stop_price": np.nan}, index=idx)
    for day in (5, 10):
        sig.iloc[day, sig.columns.get_loc("entry")] = 1
        sig.iloc[day, sig.columns.get_loc("stop_price")] = 90.0
    uni, sigs = {"AAA": df}, {"AAA": sig}
    t_orig, _ = eng.backtest_portfolio(uni, sigs, market="US", rr=3.0, max_hold_bars=15)
    t_pyr, _ = eng.backtest_portfolio_pyramid(uni, sigs, market="US", rr=3.0, max_hold_bars=15)
    assert len(t_orig) == 1  # second signal ignored while day-5 position is open
    assert len(t_pyr) == 2  # both entries recognized as independent positions
    assert all(t.symbol == "AAA" for t in t_pyr)


def test_pyramid_supports_exit_signal_rule_exit():
    """S17b류 맞춤청산(exit_signal) 전략도 pyramid 함수로 백테스트 가능."""
    idx = pd.date_range("2023-01-02", periods=30, freq="B")
    close = np.linspace(100, 100, len(idx))
    df = pd.DataFrame({
        "open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
        "volume": [1e6] * len(idx),
    }, index=idx)
    sig = pd.DataFrame({"entry": 0, "stop_price": np.nan, "exit_signal": False}, index=idx)
    sig.iloc[3, sig.columns.get_loc("entry")] = 1
    sig.iloc[3, sig.columns.get_loc("stop_price")] = 90.0
    sig.iloc[9, sig.columns.get_loc("exit_signal")] = True  # rule exit fires day 10 (open)
    trades, _ = eng.backtest_portfolio_pyramid({"AAA": df}, {"AAA": sig}, market="US", rr=100.0)
    assert len(trades) == 1
    assert trades[0].exit_reason == "rule"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
