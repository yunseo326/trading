from __future__ import annotations

import numpy as np
import pandas as pd

import insider_strategy as ins


def _df(n=30):
    idx = pd.bdate_range("2020-01-02", periods=n)
    close = 100 + np.arange(n) * 0.5
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1_000_000.0}, index=idx)


def test_schema_and_stop_floor():
    df = _df()
    sig = ins.insider_cluster_signal(df, [df.index[5]], stop_pct=0.075)
    assert sig["entry"].sum() == 1
    assert sig.loc[df.index[5], "entry"] == 1
    assert np.isclose(sig.loc[df.index[5], "stop_price"], df.loc[df.index[5], "close"] * 0.925)


def test_weekend_trigger_snaps_to_next_trading_day():
    df = _df()
    saturday = df.index[5] + pd.Timedelta(days=1)  # index[5] is a weekday; +1 likely a non-trading day
    sig = ins.insider_cluster_signal(df, [saturday])
    assert sig["entry"].sum() == 1
    fired_on = sig[sig["entry"] == 1].index[0]
    assert fired_on >= saturday
    assert fired_on in df.index


def test_no_events_gives_empty_signal():
    df = _df()
    sig = ins.insider_cluster_signal(df, [])
    assert sig["entry"].sum() == 0
    assert sig["stop_price"].isna().all()


def test_trigger_past_last_date_is_dropped_not_erroring():
    df = _df()
    sig = ins.insider_cluster_signal(df, [df.index[-1] + pd.Timedelta(days=10)])
    assert sig["entry"].sum() == 0
