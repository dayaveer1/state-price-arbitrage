""" Builds the clean markets and matches table and saves it to 
data_sources/VM_data/clean/markets.parquet and
data_sources/VM_data/clean/matches.parquet respectively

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
PARQ = RAW  / "parquet"
DONE = PARQ / "_done"
TIDY = VM   / "clean"
TOKS = TIDY / "Tokens.parquet"
UNIC = TIDY / "universe_clean.parquet"
MRKT = TIDY / "markets_parsed.parquet"
GAMM = RAW / "gamma_events.json"

# Retrieve recorded data
files  = sorted(DONE.glob("*.json"))
univ   = pd.read_json(UNIV, lines=True, dtype={"asset_id": str})
tokens = pd.read_parquet(TOKS, engine="pyarrow")
U = pd.read_parquet(UNIC, engine="pyarrow")
markets = pd.read_parquet(MRKT, engine="pyarrow")

event_ids = markets["event_id"].unique()

with open(GAMM) as g:
    cached = json.load(g)
cached_ids = {str(e["id"]) for e in cached}
missing = [str(e_id) for e_id in event_ids if str(e_id) not in cached_ids]


if missing:
    s = requests.Session()
    results = []
    for i in tqdm(range(0, len(missing), 50)):
        chunk = missing[i:i + 50]
        r = s.get("https://gamma-api.polymarket.com/events", params={
            "id": chunk, 
            "limit": 100
        })
        r.raise_for_status()
        r_slim = [{
            k: d.get(k) 
            for k in ["id", "startTime", "eventDate", "seriesSlug", "tags"]} 
            for d in r.json()
            ]
        results.extend(r_slim)
        time.sleep(0.1)
    cached.extend(results)

    with open(GAMM, "w") as g:
        json.dump(cached, g)

E = pd.DataFrame(cached)
E = E[["id", "startTime", "seriesSlug"]]
E = E.rename(columns = {"id": "event_id", "seriesSlug": "competition"})
E["event_id"] = E["event_id"].astype(int)
E["kickoff_utc"] = pd.to_datetime(E["startTime"], utc=True)

print(f"Number of match IDs is the number of Gamma events found: \
      {len(E) == len(event_ids)}")
print("\nEvent datatypes:")
print(E.dtypes)

M = pd.merge(markets, E, on="event_id", how="left")
print(f"Event id merge successful: {len(M) == len(markets)}")

u = M[["home", "away", "kickoff_utc"]].drop_duplicates()
u = u.sort_values(["home", "away", "kickoff_utc"])
u["gap"] = u.groupby(["home", "away"])["kickoff_utc"].diff()
print(u["gap"].dropna().sort_values().head(20))
multi_matches = len(u["gap"].dropna())

print()

# print(M.iloc[49951])
# print()
# print(M.iloc[50923])

v = M[
    (M["home"] == "Slovenia") & (M["away"] == "Netherlands")
    ][["event_title", "kickoff_utc"]]
print(v.head())

M = M.sort_values(["home", "away", "kickoff_utc"])
M["match_id"] = (
    (M["home"] != M["home"].shift()) |
    (M["away"] != M["away"].shift()) |
    (M["kickoff_utc"].diff() > pd.Timedelta(hours=12))
).cumsum()
group_ko = M.groupby("match_id")["kickoff_utc"]
M["kickoff_conflict"] = group_ko.transform("nunique") > 1
M["kickoff_utc"]      = group_ko.transform("max")

n_conflicts = M.groupby("match_id")["kickoff_conflict"].first().sum()
print(f"\n\nWarning: {n_conflicts} kickoff conflicts.")

print(f"\n\nUnique match IDs: {M["match_id"].nunique()}")
print(f"Expected matches: {len(M[["home", "away"]].drop_duplicates()) \
                           + multi_matches - n_conflicts} ")

matches = M.groupby("match_id")[["home", "away", "competition", "kickoff_utc", 
                                 "kickoff_conflict"]].first()

print(f"\n\nMatches: {len(matches)}")
print(f"Clean: {matches.isna().sum().sum() == 0}")
print(f"Kickoff conflicts: {matches["kickoff_conflict"].sum()}")

# print(matches[matches.isnull().any(axis=1)].head())

print(M.columns)

clean_markets = M[["condition_id", "match_id", "event_id", "event_group", "question", 
                   "market_type", "period", "team_side", "team", "line", "home_goals", 
                   "away_goals","token0_id", "token0_outcome", "token1_id", 
                   "token1_outcome", "first_seen_utc"]]

clean_markets.to_parquet(TIDY / "markets.parquet")
matches.to_parquet(TIDY / "matches.parquet")