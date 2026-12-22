"""Sanity checks on the clean exchange snapshot files in clean/exchange_snapshots/.

Each check takes no arguments and raises AssertionError if it fails.
Run this file directly to run every check.
"""

import numpy as np
import pandas as pd
from data_sources.VM_data.config import SNAP_EX


def load_snapshots(columns):
    """Load the given columns from every hourly file into one table."""
    return pd.concat(
        [pd.read_parquet(f, engine="pyarrow", columns=columns)
         for f in sorted(SNAP_EX.glob("*.parquet"))],
        ignore_index=True
    )


def strictly(a, up):
    """True if the list a only ever goes up (or only ever down, if up=False)."""
    d = np.diff(a)
    return bool((d > 0).all()) if up else bool((d < 0).all())


def check_files_within_hour():
    """Every row's ts falls inside the hour named by its file."""
    for f in sorted(SNAP_EX.glob("*.parquet")):
        S = pd.read_parquet(f, engine="pyarrow", columns=["ts"])
        ts_start = pd.to_datetime(f.stem, format="%Y%m%dT%H", utc=True)
        assert (S["ts"].dt.floor("h") == ts_start).all(), \
            f"{f.name}: rows outside its hour"


def check_ts_sorted():
    """Within each file, ts never goes backwards."""
    for f in sorted(SNAP_EX.glob("*.parquet")):
        S = pd.read_parquet(f, engine="pyarrow", columns=["ts"])
        assert S["ts"].is_monotonic_increasing, \
            f"{f.name}: ts not monotonically increasing"


def check_best_price_first():
    """Bid ticks strictly decrease and ask ticks strictly increase."""
    S = load_snapshots(["bid_tick", "ask_tick"])
    bad_bid = ~S["bid_tick"].apply(strictly, up=False)
    bad_ask = ~S["ask_tick"].apply(strictly, up=True)
    assert not bad_bid.any(), f"{bad_bid.sum()} books with bids out of order"
    assert not bad_ask.any(), f"{bad_ask.sum()} books with asks out of order"


def check_tick_size_lengths():
    """Every price level has exactly one size."""
    S = load_snapshots(["bid_tick", "bid_size", "ask_tick", "ask_size"])
    bad_len = (S["bid_tick"].str.len() != S["bid_size"].str.len()) | \
              (S["ask_tick"].str.len() != S["ask_size"].str.len())
    assert not bad_len.any(), f"{bad_len.sum()} books with mismatched tick/size lengths"


def check_not_crossed():
    """Where both sides have orders, the best bid is below the best ask."""
    S = load_snapshots(["bid_tick", "ask_tick"])
    empty_b = S["bid_tick"].str.len() == 0
    empty_a = S["ask_tick"].str.len() == 0
    both = S[~empty_b & ~empty_a]
    crossed = both["bid_tick"].str[0] >= both["ask_tick"].str[0]
    assert not crossed.any(), f"{crossed.sum()} crossed books"


def check_no_duplicates():
    """No market has two snapshots with the same src_ts."""
    S = load_snapshots(["condition_id", "src_ts"])
    dups = S.duplicated(["condition_id", "src_ts"])
    assert not dups.any(), f"{dups.sum()} duplicate snapshots"


if __name__ == "__main__":
    check_files_within_hour()
    check_ts_sorted()
    check_best_price_first()
    check_tick_size_lengths()
    check_not_crossed()
    check_no_duplicates()
    print("exchange_snapshots: all checks passed")