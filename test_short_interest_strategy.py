from __future__ import annotations

import numpy as np
import pandas as pd

import short_interest_strategy as sis


def _df(n=30):
    idx = pd.bdate_range("2020-01-02", periods=n)
    close = 100 + np.arange(n) * 0.5
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1_000_000.0}, index=idx)


def _si_df():
    dates = pd.bdate_range("2020-01-02", periods=6, freq="14B")
    return pd.DataFrame({
        "settlementDate": dates,
        "publicationDate": dates + pd.Timedelta(days=10),
        "daysToCoverQuantity": [1.0, 5.0, 6.0, 2.0, 4.5, 4.0],
        "changePercent": [5.0, 25.0, -10.0, 30.0, 21.0, 19.9],
    })


def test_squeeze_trigger_dates_filters_both_conditions():
    si = _si_df()
    triggers = sis.squeeze_trigger_dates(si, days_to_cover_min=4.0, change_pct_min=20.0)
    # row1: dtc=5,chg=25 -> fires. row2: dtc=6,chg=-10 -> no (chg fails).
    # row3: dtc=2,chg=30 -> no (dtc fails). row4: dtc=4.5,chg=21 -> fires. row5: dtc=4,chg=19.9 -> no.
    assert len(triggers) == 2
    assert triggers[0] == si.loc[1, "publicationDate"]
    assert triggers[1] == si.loc[4, "publicationDate"]


def test_short_squeeze_signal_schema_and_stop():
    df = _df()
    sig = sis.short_squeeze_signal(df, [df.index[5]], stop_pct=0.075)
    assert sig["entry"].sum() == 1
    assert sig.loc[df.index[5], "entry"] == 1
    assert np.isclose(sig.loc[df.index[5], "stop_price"], df.loc[df.index[5], "close"] * 0.925)


def test_no_triggers_gives_empty_signal():
    df = _df()
    sig = sis.short_squeeze_signal(df, [])
    assert sig["entry"].sum() == 0
    assert sig["stop_price"].isna().all()


def test_trigger_snaps_to_next_trading_day():
    df = _df()
    weekend_ish = df.index[5] + pd.Timedelta(days=1)
    sig = sis.short_squeeze_signal(df, [weekend_ish])
    assert sig["entry"].sum() == 1
    fired = sig[sig["entry"] == 1].index[0]
    assert fired >= weekend_ish and fired in df.index
