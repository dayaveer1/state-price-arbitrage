""" Simulates a book replay. Then, takes snapshots every hour and builds 
the full snapshot database. Saved at:
data_sources/VM_data/clean/snapshots.parquet

"""

import pandas as pd
import numpy as np
from pathlib import Path
import requests
import time
from tqdm import tqdm
import json

from core.tools import divider
from core.book import Book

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
SNAP_EX = TIDY / "exchange_snapshots"
SNAP = TIDY / "snapshots"

# Retrieve recorded data
# univ   = pd.read_json(UNIV, lines=True, dtype={"asset_id": str})
tokens = pd.read_parquet(TOKS, engine="pyarrow")
# U = pd.read_parquet(UNIC, engine="pyarrow")
markets = pd.read_parquet(MRKT, engine="pyarrow")
matches = pd.read_parquet(MATC, engine="pyarrow")

books = {}
price_changes = PX_C_CLEAN.glob("*.parquet")

stats = {'changes': 0, 'changes_untrusted': 0, 'seeds': 0, 'matches': 0, 'mismatches': 0, 'stale': 0}
trusted = set()
mismatch_log = []

def replay_hour(stem, books, trusted, stats, mismatch_log: list[dict], snap_rows: list[dict]):
    P = pd.DataFrame()
    ES = pd.DataFrame()

    #Price Changes
    P = pd.DataFrame()
    px_c_path = PX_C_CLEAN / (stem+".parquet")
    if px_c_path.exists(): 
        P = pd.read_parquet(px_c_path, engine="pyarrow").assign(kind=1)

    #Exchange Snapshots
    ES = pd.DataFrame()
    exch_snap_path = SNAP_EX / (stem+".parquet")
    if exch_snap_path.exists():
        ES = pd.read_parquet(exch_snap_path, engine="pyarrow").assign(kind=0)

    # Set updates
    if P.empty and ES.empty:
        return
    U = pd.concat([P, ES]).sort_values(by=["ts", "kind"], kind="stable")
    U = U.reindex(columns=["ts", "kind", "condition_id", "side", "price_tick", "size", 
                           "bid_tick", "bid_size", "ask_tick", "ask_size", "src_ts"])


    for ts, kind, condition_id, side, price_tick, size, bid_tick, bid_size, ask_tick, \
    ask_size, src_ts in zip(*[U[c].to_numpy() for c in [
        "ts", "kind", "condition_id", "side", "price_tick", "size", "bid_tick", 
        "bid_size", "ask_tick", "ask_size", "src_ts"
    ]]):
        
        # Change
        if kind == 1:
            if condition_id not in books: books[condition_id] = Book()
            book: Book = books[condition_id]
            book.apply(side, price_tick, size, src_ts)
            book.last_ts = ts
            if condition_id in trusted:
                stats["changes"] += 1
            else:
                stats["changes_untrusted"] += 1

        # Snapshot for unseen market: seed it
        elif kind == 0 and condition_id not in trusted:
            if condition_id not in books: books[condition_id] = Book()
            book: Book = books[condition_id]
            book.load(bid_tick, bid_size, ask_tick, ask_size)
            trusted.add(condition_id)
            stats["seeds"] += 1

            bid_tick, bid_size, ask_tick, ask_size = book.to_lists()
            snap_rows.append({
                    "ts": ts,
                    "condition_id": condition_id,
                    "reason": "seeded",
                    "bid_tick": bid_tick,
                    "bid_size": bid_size,
                    "ask_tick": ask_tick,
                    "ask_size": ask_size
                })

        # Snapshot for seen market: 
        # check with replay and load newest (our replay or poly snap)
        elif kind == 0 and condition_id in trusted:
            if condition_id not in books: books[condition_id] = Book()
            book: Book = books[condition_id]
            
            # Check if replay matches the given polymarket snap
            if book.matches(bid_tick, bid_size, ask_tick, ask_size):
                stats["matches"] += 1

            # Else check if the poly snap is just stale (match hisorical book)
            elif book.matches_before(bid_tick, bid_size, ask_tick, ask_size, src_ts):
                stats["stale"] += 1
            
            # Otherwise they disagree for some unknown reason
            # (most likely the data collector reconnecting)
            else:
                stats["mismatches"] += 1

                n_bid_diff, n_ask_diff, top_diff = book.diff(bid_tick, bid_size, ask_tick, ask_size)
                mismatch_log.append({
                    "ts": ts, 
                    "condition_id": condition_id,
                    "since_change": ts - book.last_ts,
                    "n_bid_diff": n_bid_diff,
                    "n_ask_diff": n_ask_diff,
                    "top_diff": top_diff
                })
                book.load(bid_tick, bid_size, ask_tick, ask_size)

                bid_tick, bid_size, ask_tick, ask_size = book.to_lists()
                snap_rows.append({
                    "ts": ts,
                    "condition_id": condition_id,
                    "reason": "resync",
                    "bid_tick": bid_tick,
                    "bid_size": bid_size,
                    "ask_tick": ask_tick,
                    "ask_size": ask_size
                })
                


# TESTS

# replay_hour("20261117T14", books, trusted, stats, mismatch_log)

# print(stats)

# replay_hour("20261117T15", books, trusted, stats, mismatch_log)

# print("\n\n")
# print(stats)

books, trusted, mismatch_log = {}, set(), []

match_kickoff = matches.reset_index()[["match_id", "kickoff_utc"]]
match_condition = markets[["condition_id", "match_id"]]
kickoff_df = match_condition.merge(match_kickoff, on="match_id", how="left")

print(f"No kickoff: {kickoff_df["kickoff_utc"].isna().sum()}")

last_ts_map = dict(zip( kickoff_df["condition_id"], kickoff_df["kickoff_utc"] + pd.Timedelta(hours=12) ))


def checkpoint(hour_ts, books, trusted):
    snap_rows = []
    for condition_id in trusted:
        book = books[condition_id]

        if hour_ts >= last_ts_map[condition_id] or (len(book.bids) + len(book.asks) == 0): 
            continue

        bid_tick, bid_size, ask_tick, ask_size = book.to_lists()
        snap_rows.append({
            "ts": hour_ts,
            "condition_id": condition_id,
            "reason": "hourly",
            "bid_tick": bid_tick,
            "bid_size": bid_size,
            "ask_tick": ask_tick,
            "ask_size": ask_size
        })
    return snap_rows


files = sorted(DONE.glob("*.json"))

times = []
for f in files:
    t = pd.to_datetime(f.stem, format="%Y%m%dT%H")
    if t >= START: 
        times.append(t)

minT = min(times)
maxT = max(times)

full_hours = pd.date_range(minT, maxT, freq="h", tz="UTC")

if __name__ == "__main__":
    for hour in tqdm(full_hours):
        stem = hour.strftime("%Y%m%dT%H")
        snap_rows = checkpoint(hour, books, trusted)
        replay_hour(stem, books, trusted, stats, mismatch_log, snap_rows)
        snaps = pd.DataFrame(snap_rows)
        snaps.to_parquet(SNAP / (stem+".parquet"), engine="pyarrow")

        # n_hr = sum(r["reason"] == "hourly" for r in snap_rows)
        # n_re = sum(r["reason"] == "resync" for r in snap_rows)
        # print(f"{stem} hourly {n_hr}   resync {n_re}")

    pd.DataFrame(mismatch_log).to_parquet(TIDY / "mismatch_log.parquet", engine="pyarrow", index=False)
    print(stats)
