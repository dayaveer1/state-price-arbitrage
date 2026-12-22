"""Replays the order book of every market and saves regular snapshots of it,
one file per hour, to data_sources/VM_data/clean/snapshots/<YYYYMMDDTHH>.parquet

Starts from empty books and applies the price changes and exchange snapshots
in the order they were received. A market is trusted once its first exchange
snapshot has been loaded. Later exchange snapshots are compared with the replay.

Columns:
    ts            time of the snapshot (UTC). The book is as it was before any
                  price changes stamped exactly ts
    condition_id  market ID
    reason        why the row was saved:
                    "hourly"  start of the hour, for trusted, non-empty books
                              up to 12 hours after kickoff
                    "seeded"  first exchange snapshot for the market
                    "resync"  replay disagreed with the exchange snapshot, so
                              the exchange's book was loaded instead
    bid_tick, bid_size, ask_tick, ask_size
                  lists with one entry per price level, best price first
                  (1 tick = 0.001)

Every disagreement is also logged in data_sources/VM_data/clean/mismatch_log.parquet
"""

import pandas as pd
from tqdm import tqdm

from core.book import Book
from data_sources.VM_data.config import PX_C_CLEAN, SNAP_EX, MRKT, MATC, SNAP, TIDY, full_hours

#
# Unpack the book into a snapshot
# via the `to_lists` method to ensure correct format  
#
def snap_row(ts, condition_id, reason, book):
    bid_tick, bid_size, ask_tick, ask_size = book.to_lists()
    return {
            "ts": ts,
            "condition_id": condition_id,
            "reason": reason,
            "bid_tick": bid_tick,
            "bid_size": bid_size,
            "ask_tick": ask_tick,
            "ask_size": ask_size
        }   

#
# Apply an hour's worth of changes to the books
# We must account for both empty (new) books and no changes in that hour
#
def replay_hour(stem, books, trusted, stats, mismatch_log: list[dict], snap_rows: list[dict]):
    #Price Changes
    P = pd.DataFrame()
    px_c_path = PX_C_CLEAN / (stem+".parquet")
    if px_c_path.exists(): 
        P = pd.read_parquet(px_c_path, engine="pyarrow").assign(kind=1)        # kind = 1 -> price change

    #Exchange Snapshots
    ES = pd.DataFrame()
    exch_snap_path = SNAP_EX / (stem+".parquet")
    if exch_snap_path.exists():
        ES = pd.read_parquet(exch_snap_path, engine="pyarrow").assign(kind=0)  # kind = 0 -> snapshot

    # Set updates
    if P.empty and ES.empty:
        return
    U = pd.concat([P, ES]).sort_values(by=["ts", "kind"], kind="stable")
    U = U.reindex(columns=["ts", "kind", "condition_id", "side", "price_tick", "size", 
                           "bid_tick", "bid_size", "ask_tick", "ask_size", "src_ts"])


    # Loop over the price changes and snapshots
    for ts, kind, condition_id, side, price_tick, size, bid_tick, bid_size, ask_tick, \
    ask_size, src_ts in zip(*[U[c].to_numpy() for c in [
        "ts", "kind", "condition_id", "side", "price_tick", "size", "bid_tick", 
        "bid_size", "ask_tick", "ask_size", "src_ts"
    ]]):
        # Set the book as empty if we can't find it
        if condition_id not in books: books[condition_id] = Book()
        book: Book = books[condition_id]
        
        # Change: apply the change and record if it was applied to a seeded market
        if kind == 1:
            book.apply(side, price_tick, size, src_ts)
            book.last_ts = ts
            if condition_id in trusted:
                stats["changes"] += 1
            else:
                stats["changes_untrusted"] += 1

        # Snapshot for unseen market: load the snapshot and seed the market
        elif kind == 0 and condition_id not in trusted:
            book.load(bid_tick, bid_size, ask_tick, ask_size)
            trusted.add(condition_id)
            stats["seeds"] += 1 # Update number of seeded markets

            # Add the snapshot to the list
            snap_rows.append(snap_row(ts, condition_id, "seeded", book))

        # Snapshot for seen market: 
        # check with replay and load newest (our replay or poly snap)
        elif kind == 0 and condition_id in trusted:
            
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

                # Record some info of the mismatch
                n_bid_diff, n_ask_diff, top_diff = book.diff(bid_tick, bid_size, ask_tick, ask_size)
                mismatch_log.append({
                    "ts": ts, 
                    "condition_id": condition_id,
                    "since_change": ts - book.last_ts,
                    "n_bid_diff": n_bid_diff,
                    "n_ask_diff": n_ask_diff,
                    "top_diff": top_diff
                })
                book.load(bid_tick, bid_size, ask_tick, ask_size) # We assume the snapshot is correct

                # Add the snapshot to the list                              
                snap_rows.append(snap_row(ts, condition_id, "resync", book))
#
# Map each market to an expiry timestamp: 12 hours after kickoff
#
def load_last_ts_map(markets, matches):
    # Join the market condition_id to the match kickoff_utc on match_id
    match_kickoff = matches.reset_index()[["match_id", "kickoff_utc"]]
    match_condition = markets[["condition_id", "match_id"]]
    kickoff_df = match_condition.merge(match_kickoff, on="match_id", how="left", validate="many_to_one")

    # Check all markets have an expiry
    no_exp = kickoff_df["kickoff_utc"].isna()
    assert no_exp.sum() == 0, f"Markets found without a known expiry: {kickoff_df[no_exp]}"

    # Return the map
    last_ts_map = dict(zip( kickoff_df["condition_id"], kickoff_df["kickoff_utc"] + pd.Timedelta(hours=12) ))
    return last_ts_map


#
# Build the hourly snapshot containing all (trusted & non-empty) markets
#
def checkpoint(hour_ts, books, trusted, last_ts_map):
    snap_rows = []
    for condition_id in trusted:
        book = books[condition_id]

        # Check that the market has not expired and is non-empty
        if hour_ts >= last_ts_map[condition_id] or (len(book.bids) + len(book.asks) == 0): 
            continue

        # Add the snapshot to the list
        snap_rows.append(snap_row(hour_ts, condition_id, "hourly", book))
    return snap_rows

if __name__ == "__main__":
    
    # Retrieve recorded data
    markets = pd.read_parquet(MRKT, engine="pyarrow")
    matches = pd.read_parquet(MATC, engine="pyarrow")

    # Initialise objects
    books, trusted, mismatch_log = {}, set(), []
    stats = {'changes': 0, 'changes_untrusted': 0, 'seeds': 0, 'matches': 0, 'mismatches': 0, 'stale': 0}

    # Build the expiry map
    last_ts_map = load_last_ts_map(markets, matches)

    # Loop over each hour
    for hour in tqdm(full_hours.tz_localize("UTC")):
        stem = hour.strftime("%Y%m%dT%H")

        # Get the hourly snapshot
        snap_rows = checkpoint(hour, books, trusted, last_ts_map)

        # Apply all the price changes from that hour and add any exchange snapshots to the list
        replay_hour(stem, books, trusted, stats, mismatch_log, snap_rows)

        # Save snapshots to parquet
        snaps = pd.DataFrame(snap_rows)
        snaps.to_parquet(SNAP / (stem+".parquet"), engine="pyarrow")

    # Log the results
    pd.DataFrame(mismatch_log).to_parquet(TIDY / "mismatch_log.parquet", engine="pyarrow", index=False)

    # Summary
    n_compared = stats["matches"] + stats["stale"] + stats["mismatches"]
    print(f"{len(full_hours):,} hourly files saved, {stats['seeds']:,} markets seeded")
    print(f"{stats['changes']:,} price changes applied to trusted books, "
          f"{stats['changes_untrusted']:,} to untrusted books")
    print(f"{n_compared:,} exchange snapshots compared: {stats['matches']:,} matches, "
          f"{stats['stale']:,} stale, {stats['mismatches']:,} mismatches "
          f"({stats['mismatches'] / n_compared:.1%})")
