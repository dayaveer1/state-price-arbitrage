""" Builds the clean exchange snapshots table and saves it to
data_sources/VM_data/clean/exchange_snapshots.parquet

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
# Only one token per market was recorded pre 17 Nov 13:56, this is now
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
SNAP_EX = TIDY / "exchange_snapshots"

# Retrieve recorded data
# univ   = pd.read_json(UNIV, lines=True, dtype={"asset_id": str})
tokens = pd.read_parquet(TOKS, engine="pyarrow")
# U = pd.read_parquet(UNIC, engine="pyarrow")
markets = pd.read_parquet(MRKT, engine="pyarrow")
# matches = pd.read_parquet(MATC, engine="pyarrow")

books = BOOK.glob("*.parquet")

keep_ids = set(tokens.loc[tokens["outcome_index"] == 0, "asset_id"])
market_ids = set(markets["condition_id"])

bs: list[pd.DataFrame] = []
n0 = n1 = 0
for f in tqdm(list(books)):
    if pd.to_datetime(f.stem, format="%Y%m%dT%H") < START:
        continue

    b = pd.read_parquet(f, engine="pyarrow")
    b = b[b["market"].isin(market_ids)]
    
    is0 = b["asset_id"].isin(keep_ids)
    n0 += is0.sum()
    n1 += (~is0).sum()

    bs.append(b[is0])
    
print(f"Token 0 count: {n0}")
print(f"Token 1 count: {n1}")

E = pd.concat(bs, ignore_index=True).rename(columns={
    "recv_ns": "ts", 
    "src_ts_ms": "src_ts",
    "market": "condition_id",
    "bid_px": "bid_tick",
    "bid_sz": "bid_size",
    "ask_px": "ask_tick",
    "ask_sz": "ask_size"
})
print(E.head())

E["ts"] = pd.to_datetime(E["ts"], unit="ns", utc=True)
E["src_ts"] = pd.to_datetime(E["src_ts"], unit="ms", utc=True)

E["bid_tick"] = E["bid_tick"].apply(lambda bpx: (np.asarray(bpx)[::-1] * 1000).round().astype("int16"))
E["ask_tick"] = E["ask_tick"].apply(lambda apx: (np.asarray(apx)[::-1] * 1000).round().astype("int16"))
E["bid_size"] = E["bid_size"].apply(lambda bsz: np.asarray(bsz)[::-1])
E["ask_size"] = E["ask_size"].apply(lambda asz: np.asarray(asz)[::-1])

E = E.sort_values(by="ts", kind="stable")
E = E.drop_duplicates(subset=["condition_id", "src_ts"], keep="first")

exch_snaps = E[["ts", "src_ts", "condition_id", "bid_tick", "bid_size", "ask_tick", "ask_size"]]

for hour, chunk in exch_snaps.groupby(exch_snaps["ts"].dt.floor("h")):
    name = hour.strftime("%Y%m%dT%H") + ".parquet"
    chunk.to_parquet(SNAP_EX / name, index=False)


