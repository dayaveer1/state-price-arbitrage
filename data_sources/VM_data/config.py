
from pathlib import Path
import pandas as pd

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
MRKT_PRSD = TIDY / "markets_parsed.parquet"
MRKT = TIDY / "markets.parquet"
MATC = TIDY / "matches.parquet"
PX_C_CLEAN = TIDY / "price_change_clean"
SNAP_EX = TIDY / "exchange_snapshots"
SNAP = TIDY / "snapshots"


# Get the full range of hours that the data covers
files = sorted(DONE.glob("*.json"))
times = []
for f in files:
    t = pd.to_datetime(f.stem, format="%Y%m%dT%H")
    if t >= START: 
        times.append(t)
minT = min(times)
maxT = max(times)
full_hours = pd.date_range(minT, maxT, freq="h")