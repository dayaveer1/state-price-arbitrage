from functools import lru_cache
import pandas as pd
import numpy as np

from data_sources.VM_data.config import MATC, MRKT, SNAP, PX_C_CLEAN
from core.book import Book

@lru_cache
def load_matches():
    return pd.read_parquet(MATC)

@lru_cache
def load_markets():
    return pd.read_parquet(MRKT)

def find_matches(competition = None, home=None, away=None, teams=None, start=None, end=None):
    M = load_matches()
    keep = pd.Series(True, index=M.index)

    if competition is not None:
        keep &= M["competition"] == competition

    if home is not None:
        keep &= M["home"] == home
    if away is not None:
        keep &= M["away"] == away

    if isinstance(teams, list):
        for t in teams:
            keep &= (M["home"] == t ) | (M["away"] == t)
    elif isinstance(teams, str):
        keep &= (M["home"] == teams ) | (M["away"] == teams)
    
    if start is not None:
        keep &= M["kickoff_utc"] >= start
    if end is not None:
        keep &= M["kickoff_utc"] < end
    
    return M[keep]
    
def find_markets(match_ids=None, market_type=None, period=None):
    markets = load_markets()
    keep = pd.Series(True, index = markets.index)

    if isinstance(match_ids, int):
        keep &= markets["match_id"] == np.int64(match_ids)
    elif isinstance(match_ids, np.integer):
        keep &= markets["match_id"] == match_ids
    elif match_ids is not None:
        keep &= markets["match_id"].isin(match_ids)

    if isinstance(market_type, list):
        keep &= markets["market_type"].isin(market_type)
    if isinstance(market_type, str):
        keep &= markets["market_type"] == market_type

    if isinstance(period, list):
        keep &= markets["period"].isin(period)
    if isinstance(period, str):
        keep &= markets["period"] == period

    return markets[keep]
    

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

        if P.empty: return book
    else:
        raise ValueError(f"No data recorded for {t}")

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







if __name__ == "__main__":
    print(f"All: {len(find_matches())}")
    print(f"Premier League: {len(find_matches(competition="premier-league-2025"))}")
    print(f"Arsenal FC: {len(find_matches(teams=["Arsenal FC"]))}")
    print(f"Premier League & Arsenal FC: {len(find_matches(competition="premier-league-2025", teams=["Arsenal FC"]))}")
    print(f"Premier League & Arsenal FC with end = 7 Dec 00:00 UTC: {len(find_matches(competition="premier-league-2025", teams=["Arsenal FC"], end=pd.Timestamp("2026-12-07 00:00", tz="UTC")))}")

