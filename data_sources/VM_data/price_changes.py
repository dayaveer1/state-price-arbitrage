""" Builds the clean price_changes file and saves it to
data_sources/VM_data/clean/price_changes.parquet

"""

import pandas as pd
import numpy as np
from pathlib import Path
import requests
import time
from tqdm import tqdm
import json

from core.tools import divider

# Set start date
# Only one token per market was recorded pre 17 Nob 13:56, this is now
# filtered out
START = pd.Timestamp("2026-11-17 14:00")

# Get file locations for raw, unpacked data, and tidy data
VM   = Path(r"data_sources\VM_data") 
RAW  = VM   / "raw"
UNIV = RAW  / "universe.jsonl"
GAMM = RAW  / "gamma_events.json"
PARQ = RAW  / "parquet"
PX_C = PARQ / "price_change"
DONE = PARQ / "_done"
BOOK = PARQ / "books"
OTHE = PARQ / "other"
TIDY = VM   / "clean"
TOKS = TIDY / "Tokens.parquet"
UNIC = TIDY / "universe_clean.parquet"
MRKT = TIDY / "markets.parquet"
MATC = TIDY / "matches.parquet"
PX_C_CLEAN = TIDY / "price_change_clean"

# Retrieve recorded data
# univ   = pd.read_json(UNIV, lines=True, dtype={"asset_id": str})
tokens = pd.read_parquet(TOKS, engine="pyarrow")
# U = pd.read_parquet(UNIC, engine="pyarrow")
markets = pd.read_parquet(MRKT, engine="pyarrow")
# matches = pd.read_parquet(MATC, engine="pyarrow")
# books = pd.read_parquet(BOOK, engine="pyarrow")


# Use 20261118T15 as example
# print("Loading 2026-11-18 15:00\n")
# px_c = pd.read_parquet(PX_C / "20261118T15.parquet")

# px_c["recv_ns"] = pd.to_datetime(px_c["recv_ns"], unit="ns", utc=True)
# print(f"Min recv: {px_c["recv_ns"].min()}")
# print(f"Max recv: {px_c["recv_ns"].max()}")

# print()

# px_c["src_ts_ms"] = pd.to_datetime(px_c["src_ts_ms"], unit="ms", utc=True)
# print(f"Min src_ts: {px_c["src_ts_ms"].min()}")
# print(f"Max src_ts: {px_c["src_ts_ms"].max()}")

# print(px_c.columns)

keep_ids = set(tokens.loc[tokens["outcome_index"] == 0, "asset_id"])
market_ids = set(markets["condition_id"])
cat = pd.CategoricalDtype(sorted(markets["condition_id"]))

def load_one(f):
    df = pd.read_parquet(f, engine="pyarrow", 
                         columns=["asset_id", "market", "recv_ns", "src_ts_ms", 
                                  "side", "price", "size"])
    df = df[df["asset_id"].isin(keep_ids)]
    df = df[df["market"].isin(market_ids)]
    df["market"] = df["market"].astype(cat)
    return df.drop(columns="asset_id")

P = pd.concat(
    [load_one(f) for f in tqdm(sorted(PX_C.glob("*.parquet"))) if pd.to_datetime(f.stem, format="%Y%m%dT%H") >= START],
    ignore_index=True
)
print("\n\nMEMORY USAGE")
print(P.memory_usage(deep=True).sum() / 1e9)
print("\n\n")

print(P.head())

print("\n\n")

print(f"Rows: {len(P)}")

P["price_tick"] = (P["price"]*1000).round().astype("int16")
P["side"] = P["side"].map({"SELL": "ask", "BUY": "bid"})

P["ts"] = pd.to_datetime(P["recv_ns"], unit="ns", utc=True)
print(f"Each price update occurs singularly: {P["ts"].is_unique}")

P["src_ts"] = pd.to_datetime(P["src_ts_ms"], unit="ms", utc=True)
P = P.rename(columns={"market": "condition_id"})

price_changes = P[["ts", "src_ts", "condition_id", "side", "price_tick", "size"]].sort_values("ts", kind="stable")

for hour, chunk in price_changes.groupby(price_changes["ts"].dt.floor("h")):
    chunk["condition_id"] = chunk["condition_id"].cat.remove_unused_categories()
    name = hour.strftime("%Y%m%dT%H") + ".parquet"
    chunk.to_parquet(PX_C_CLEAN / name, index=False)

pc_files = list(PX_C_CLEAN.glob("*.parquet"))
print(f"\n\nNumber of files: {len(pc_files)}")
total_rows = 0
for f in pc_files:
    PC = pd.read_parquet(f, engine="pyarrow")
    total_rows += len(PC)
    ts_start = pd.to_datetime(f.stem, format="%Y%m%dT%H", utc=True)
    if (PC["ts"].dt.floor("h") != ts_start).any():
        print(f"File {ts_start} is not contained within hour")
        break
    if not PC["ts"].is_monotonic_increasing:
        print(f"File {ts_start} is not monotonically increasing")
        break
print("done")
print()
print(f"Total rows: {total_rows}")