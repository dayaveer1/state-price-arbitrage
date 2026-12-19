import pandas as pd
import numpy as np
from pathlib import Path
import random

from replay_snapshots import replay_hour, SNAP, full_hours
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
# tokens = pd.read_parquet(TOKS, engine="pyarrow")
# U = pd.read_parquet(UNIC, engine="pyarrow")
# markets = pd.read_parquet(MRKT, engine="pyarrow")
# matches = pd.read_parquet(MATC, engine="pyarrow")


def book_at(condition_id, t):
    h = t.floor("h")
    stem = h.strftime("%Y%m%dT%H")
    f = stem + ".parquet"
    if (PX_C_CLEAN / f).exists():
        P = pd.read_parquet( PX_C_CLEAN / f,  engine="pyarrow")
    else:
        P = pd.DataFrame()

    snap_ts = h
    book : Book = Book()
    if (SNAP / f).exists():
        snap = pd.read_parquet(SNAP / f, engine="pyarrow")
        valid_snaps = (
            (snap["condition_id"] == condition_id) & 
            (snap["ts"] <= t)
        )

        if valid_snaps.any():
            cols = ["ts", "bid_tick", "bid_size", "ask_tick", "ask_size"]
            snap_ts, bid_tick, bid_size, ask_tick, ask_size = snap.loc[valid_snaps, cols].to_numpy()[-1]
            book.load(bid_tick, bid_size, ask_tick, ask_size)

    P = P[(
        (snap_ts <= P["ts"]) &
        (P["ts"] <= t) &
        (P["condition_id"] == condition_id)
    )]

    if not P.empty:
        for ts, side, price_tick, size, src_ts in zip(*[P[c].to_numpy() for c in [
                "ts", "side", "price_tick", "size", "src_ts"
            ]]):                
                book.apply(side, price_tick, size, src_ts)
                book.last_ts = ts

    return book


# check_book_at.py: round trip, book_at vs the full replay
if __name__ == "__main__":
    random.seed(0)
    N_HOURS, N_MARKETS = 20, 50
    one_ns = pd.Timedelta(nanoseconds=1)
    stems = [hour.strftime("%Y%m%dT%H") for hour in full_hours]

    test_hours = set(random.sample(stems[3:], N_HOURS))
    books, trusted = {}, set()
    stats = {'changes': 0, 'changes_untrusted': 0, 'seeds': 0, 'matches': 0, 'mismatches': 0, 'stale': 0}
    checked = bad = 0

    for stem in stems:
        replay_hour(stem, books, trusted, stats, [], [])
        if stem not in test_hours:
            continue
        t = pd.to_datetime(stem, format="%Y%m%dT%H", utc=True) + pd.Timedelta(hours=1) - one_ns
        ids = pd.read_parquet(SNAP / f"{stem}.parquet", columns=["condition_id"])["condition_id"]
        cands = [c for c in ids.astype(str).unique() if c in trusted]
        for cid in random.sample(cands, min(N_MARKETS, len(cands))):
            got, want = book_at(cid, t), books[cid]
            checked += 1
            if not want.matches(*got.to_lists()):
                bad += 1
                if bad <= 5:
                    print("BAD", stem, cid)
                    print("  replay :", want.to_lists())
                    print("  book_at:", got.to_lists())
        print(stem, "checked", checked, "bad", bad)

    print("TOTAL checked", checked, "bad", bad)