"""Checks on the clean price change files in clean/price_change_clean/.

Each check raises AssertionError naming the bad file.
Run this file directly to run every check.
"""

import pandas as pd
from data_sources.VM_data.config import PX_C_CLEAN


def check_files_within_hour():
    """Every row's ts falls inside the hour named by its file."""
    for f in sorted(PX_C_CLEAN.glob("*.parquet")):
        PC = pd.read_parquet(f, engine="pyarrow", columns=["ts"])
        ts_start = pd.to_datetime(f.stem, format="%Y%m%dT%H", utc=True)
        assert (PC["ts"].dt.floor("h") == ts_start).all(), \
            f"{f.name}: rows outside its hour"


def check_ts_sorted():
    """Within each file, ts never goes backwards."""
    for f in sorted(PX_C_CLEAN.glob("*.parquet")):
        PC = pd.read_parquet(f, engine="pyarrow", columns=["ts"])
        assert PC["ts"].is_monotonic_increasing, \
            f"{f.name}: ts not monotonically increasing"


if __name__ == "__main__":
    check_files_within_hour()
    check_ts_sorted()
    print("price_changes: all checks passed")