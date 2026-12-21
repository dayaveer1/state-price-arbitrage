"""Builds the clean markets and matches tables.

Reads clean/markets_parsed.parquet and attaches kickoff time and
competition from Polymarket's Gamma events API. Responses are cached in
raw/gamma_events.json, and only events missing from the cache are fetched.
Markets for the same home/away pair are grouped into one match unless
their kickoffs are more than 12h apart. Where kickoffs conflict within a
match, the latest one is used.

Writes:
    clean/markets.parquet  one row per market, with match_id
    clean/matches.parquet  one row per match, indexed by match_id
"""

import pandas as pd
import requests
import time
from tqdm import tqdm
import json

from data_sources.VM_data.config import GAMM, MRKT, MRKT_PRSD, MATC


#
# Pull that match info from polymarket
#
def load_gamma_events(event_ids):

    # Cache match data to avoid repeated slow API calls
    with open(GAMM) as g:
        cached = json.load(g)
    cached_ids = {str(e["id"]) for e in cached}
    missing = [str(e_id) for e_id in event_ids if str(e_id) not in cached_ids]

    # If the cache does not hold all the needed matches
    if missing:
        s = requests.Session()
        results = []
        # Get match data by chunks to not overload the API
        for i in tqdm(range(0, len(missing), 50)):
            chunk = missing[i:i + 50]
            r = s.get("https://gamma-api.polymarket.com/events", params={
                "id": chunk, 
                "limit": 100
            })
            # Unpack data into array of dicts
            r.raise_for_status()
            r_slim = [{
                k: d.get(k) 
                for k in ["id", "startTime", "eventDate", "seriesSlug", "tags"]} 
                for d in r.json()
                ]
            results.extend(r_slim)

            time.sleep(0.1) # API call cooldown

        # Add to cache
        cached.extend(results)
        with open(GAMM, "w") as g:
            json.dump(cached, g)

    return cached


# Retrieve market data
markets = pd.read_parquet(MRKT_PRSD, engine="pyarrow")

# Get market data for all matches in our data
event_ids = markets["event_id"].unique()
cached = load_gamma_events(event_ids)

# Format the columns
E = pd.DataFrame(cached)
E = E[["id", "startTime", "seriesSlug"]]
E = E.rename(columns = {"id": "event_id", "seriesSlug": "competition"})
E["event_id"] = E["event_id"].astype(int)
E["kickoff_utc"] = pd.to_datetime(E["startTime"], utc=True)

assert set(event_ids) <= set(E["event_id"]), "Some games are missing match data"

# Attach match data to each market (and validate that each event_id appears only once in E)
M = pd.merge(markets, E, on="event_id", how="left", validate="many_to_one")

# We sort, then start a new match id when either team changes, or its been more than 12 hours since the last match
M = M.sort_values(["home", "away", "kickoff_utc"])
M["match_id"] = (
    (M["home"] != M["home"].shift()) |
    (M["away"] != M["away"].shift()) |
    (M["kickoff_utc"].diff() > pd.Timedelta(hours=12))
).cumsum() # Adds 1 to the match id every time a condition is met, i.e. increments match id for new match

# Group the matches by their match id 
group_ko = M.groupby("match_id")["kickoff_utc"]
M["kickoff_conflict"] = group_ko.transform("nunique") > 1 # Markets in the same match disagree on kickoff
M["kickoff_utc"]      = group_ko.transform("max") # Set the kickoff time to the latest (incase of delays)

# Count matches whose markets disagree on kickoff
n_conflicts = M.groupby("match_id")["kickoff_conflict"].first().sum()

# Merge the rows representing the same match (at different times)
# The time across conflicts has been set to the same, so we just pick the first in each group 
matches = M.groupby("match_id")[["home", "away", "competition", "kickoff_utc", 
                                 "kickoff_conflict"]].first()

assert matches.notna().all().all(), "Some fields are NA"


# Save relevent columns to parquet
clean_markets = M[["condition_id", "match_id", "event_id", "event_group", "question", 
                   "market_type", "period", "team_side", "team", "line", "home_goals", 
                   "away_goals","token0_id", "token0_outcome", "token1_id", 
                   "token1_outcome", "first_seen_utc"]]

clean_markets.to_parquet(MRKT) # We can now save the markets data with the associated match data 
matches.to_parquet(MATC)

print(f"Markets: {len(clean_markets):,} across {len(matches):,} matches")
print(f"Kickoff conflicts: {n_conflicts} (latest kickoff kept)")