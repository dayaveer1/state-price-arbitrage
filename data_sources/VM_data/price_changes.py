"""Builds the clean price change files.

Reads the raw hourly price_change parquet files from START onwards and keeps
only rows for markets in markets.parquet, and only for each market's
outcome-0 token. The outcome-1 token's book mirrors the outcome-0 book, so
it can be worked out from it.

Writes one file per UTC hour (by receive time) to
data_sources/VM_data/clean/price_change_clean/<YYYYMMDDTHH>.parquet, sorted by ts.

Columns:
    ts            receive time (recv_ns), UTC
    src_ts        exchange timestamp (src_ts_ms), UTC
    condition_id  market id (categorical)
    side          "bid" (BUY) or "ask" (SELL)
    price_tick    price in 0.001 units, int16, 0 to 1000
    size          new size at that price level
"""

import pandas as pd
import numpy as np
from tqdm import tqdm

from data_sources.VM_data.config import START, TOKS, MRKT, PX_C, PX_C_CLEAN


# 
# Load the price changes for a single hour
# 
def load_one(f, keep_ids, market_ids, cat):
    df = pd.read_parquet(f, engine="pyarrow", 
                         columns=["asset_id", "market", "recv_ns", "src_ts_ms", 
                                  "side", "price", "size"])
    df = df[df["asset_id"].isin(keep_ids)]
    df = df[df["market"].isin(market_ids)]
    df["market"] = df["market"].astype(cat)
    return df.drop(columns="asset_id")


# Retrieve recorded data
tokens = pd.read_parquet(TOKS, engine="pyarrow")
markets = pd.read_parquet(MRKT, engine="pyarrow")


# 
# Filter and store price changes
#

# Only keep the price changes for the 0 token
# The 1 token has symmetrical changes which can be calculated from the 0 
keep_ids = set(tokens.loc[tokens["outcome_index"] == 0, "asset_id"])

# The IDs that we care about
market_ids = set(markets["condition_id"]) 
cat = pd.CategoricalDtype(sorted(markets["condition_id"])) # Categorical data type used for efficiency

# Load the files one by one and extract price changes for relevent IDs
P = pd.concat(
    [
        load_one(f, keep_ids, market_ids, cat) 
        for f in tqdm(sorted(PX_C.glob("*.parquet"))) 
        if pd.to_datetime(f.stem, format="%Y%m%dT%H") >= START
    ],
    ignore_index=True
)


# Write prices as an integer tick unit
ticks = P["price"]*1000
p = ticks.round()
assert np.allclose(ticks, p, 0, 1e-3),    "Some tick prices are indeterminate"
assert ( (0 <= p) & (p <= 1000) ).all(), "Some tick prices are not in range"
P["price_tick"] = p.astype("int16")


# Change the naming convention for side
P["side"] = P["side"].map({"SELL": "ask", "BUY": "bid"})

assert P["side"].notna().all(), "Some sides are corrupted"

# Normalise time
P["ts"] = pd.to_datetime(P["recv_ns"], unit="ns", utc=True)
P["src_ts"] = pd.to_datetime(P["src_ts_ms"], unit="ms", utc=True)


# Match naming across tables 
P = P.rename(columns={"market": "condition_id"})

# Save relevent columns and sort by time (received)
price_changes = P[["ts", "src_ts", "condition_id", "side", "price_tick", "size"]].sort_values("ts", kind="stable")

# Check all data is after the START timestamp
start_utc = START.tz_localize('UTC')
assert price_changes["ts"].min() >= start_utc, "Pre-START data found"

# Store price changes by hour
for hour, chunk in price_changes.groupby(price_changes["ts"].dt.floor("h")):
    chunk = chunk.assign(condition_id = chunk["condition_id"].cat.remove_unused_categories())
    name = hour.strftime("%Y%m%dT%H") + ".parquet"
    chunk.to_parquet(PX_C_CLEAN / name, index=False)

# Summary
n_files = price_changes["ts"].dt.floor("h").nunique()
print(f"price_changes: {len(price_changes):,} rows written "
      f"across {n_files} hourly files to {PX_C_CLEAN}")