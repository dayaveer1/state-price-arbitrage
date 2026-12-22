"""Builds the clean exchange snapshots table and saves it, one file per hour,
to data_sources/VM_data/clean/exchange_snapshots/<YYYYMMDDTHH>.parquet

Each row is one full order book sent by the exchange for one football market.
Only token 0 is kept, since token 1's book is its mirror image.

Columns:
    ts            when our collector received the snapshot (UTC)
    src_ts        the exchange's own timestamp for the book (UTC)
    condition_id  market ID
    bid_tick, bid_size, ask_tick, ask_size
                  lists with one entry per price level, best price first
                  (1 tick = 0.001)

Hours before START are skipped. Snapshots with the same market and src_ts are
duplicates, and only the first one received is kept.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

from data_sources.VM_data.config import START, TOKS, MRKT, BOOK, SNAP_EX


# Reverse the price array and convert to integer ticks
# Reversed so best price is first
def round_tick(px):
    reversed_prices = np.asarray(px)[::-1] # Reversed so best price is first
    ticks = reversed_prices * 1000
    rounded = ticks.round()

    assert np.allclose(ticks, rounded, 0, 1e-3),    "Some tick prices are indeterminate"
    assert ( (0 <= rounded) & (rounded <= 1000) ).all(), "Some tick prices are not in range"

    return rounded.astype("int16")


# Retrieve recorded data
tokens = pd.read_parquet(TOKS, engine="pyarrow")
markets = pd.read_parquet(MRKT, engine="pyarrow")
books = BOOK.glob("*.parquet")

# Get the relevent match and market IDs
keep_ids = set(tokens.loc[tokens["outcome_index"] == 0, "asset_id"])
market_ids = set(markets["condition_id"])

# Get list of all snapshots of relevent markets with just the 0 token data
chunks: list[pd.DataFrame] = []
n0 = n1 = 0
for f in tqdm(list(books)):
    # Skip snapshots before START
    if pd.to_datetime(f.stem, format="%Y%m%dT%H") < START:
        continue

    # Read the data for the relevent markets
    b = pd.read_parquet(f, engine="pyarrow")
    b = b[b["market"].isin(market_ids)]

    # Only keep the 0 token
    is0 = b["asset_id"].isin(keep_ids)
    
    # Check all relevent markets had both tokens
    n0 += is0.sum()
    n1 += (~is0).sum()

    # Add to list of snapshots
    chunks.append(b[is0])

assert n0 == n1, f"Tokens missing from markets in {f}"


# Match naming convention across files
snaps = pd.concat(chunks, ignore_index=True).rename(columns={
    "recv_ns": "ts", 
    "src_ts_ms": "src_ts",
    "market": "condition_id",
    "bid_px": "bid_tick",
    "bid_sz": "bid_size",
    "ask_px": "ask_tick",
    "ask_sz": "ask_size"
})

# Normalise time
snaps["ts"] = pd.to_datetime(snaps["ts"], unit="ns", utc=True)
snaps["src_ts"] = pd.to_datetime(snaps["src_ts"], unit="ms", utc=True)

# Apply to each row
snaps["bid_tick"] = snaps["bid_tick"].apply(round_tick)
snaps["ask_tick"] = snaps["ask_tick"].apply(round_tick)
snaps["bid_size"] = snaps["bid_size"].apply(lambda bsz: np.asarray(bsz)[::-1])
snaps["ask_size"] = snaps["ask_size"].apply(lambda asz: np.asarray(asz)[::-1])

# Sort snapshots by the order they were taken
snaps = snaps.sort_values(by="ts", kind="stable")

# Remove any duplicates
n_before = len(snaps)
snaps = snaps.drop_duplicates(subset=["condition_id", "src_ts"], keep="first")
 
# Save relevent columns
exch_snaps = snaps[["ts", "src_ts", "condition_id", "bid_tick", "bid_size", "ask_tick", "ask_size"]]

# Snapshots by hour
for hour, chunk in exch_snaps.groupby(exch_snaps["ts"].dt.floor("h")):
    name = hour.strftime("%Y%m%dT%H") + ".parquet"
    chunk.to_parquet(SNAP_EX / name, index=False)


# Summary
n_files = exch_snaps["ts"].dt.floor("h").nunique()
print(f"{len(exch_snaps):,} snapshots saved across {n_files} hourly files")
print(f"{n_before - len(exch_snaps):,} duplicates dropped")