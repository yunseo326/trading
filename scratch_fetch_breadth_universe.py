"""One-off fetch: cache full-history OHLCV for current S&P500 constituents so
classify_regime_breadth has a universe to compute % above 200SMA from. Reuses
data.py's own on-disk parquet cache (data_cache/) — re-running this is cheap
after the first pass."""
import warnings
import pandas as pd
import data as dt

warnings.filterwarnings("ignore")

syms = dt.get_index_constituents("S&P500")
print(f"{len(syms)} S&P500 constituents")

universe = dt.fetch_universe(syms, start="2007-01-01", end="2024-12-31", use_cache=True)
print(f"fetched {len(universe)}/{len(syms)}")

panel = dt.close_panel(universe)
panel.to_parquet("breadth_universe_close_panel.parquet")
print(panel.shape, panel.index.min(), panel.index.max())
