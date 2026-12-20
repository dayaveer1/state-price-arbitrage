""" Parses the tokens to build a market table and saves it to 
data_sources/VM_data/clean/markets_parsed.parquet

"""

import pandas as pd
import numpy as np
import re

from data_sources.VM_data.config import UNIC, TIDY

# Retrieve clean universe data
U = pd.read_parquet(UNIC, engine="pyarrow")

#
# Merge the 2-token markets into one row each
#

# Get 0s
tok0 = U[U["outcome_index"] == 0]
tok0 = tok0.rename(columns = {
    "asset_id": "token0_id",
    "outcome": "token0_outcome"
})

# Get 1s
tok1 = U[U["outcome_index"] == 1]
tok1 = tok1[["condition_id", "asset_id", "outcome"]]
tok1 = tok1.rename(columns = {
    "asset_id": "token1_id",
    "outcome": "token1_outcome"
})

# Merge when they have the same condition id (the same market)
M = tok0.merge(tok1, on="condition_id")


# Map the earliest "first_seen_utc" from the tokens to the market
per_mark_min = U.groupby("condition_id")["first_seen_ns"].min()
M["first_seen_utc"] = pd.to_datetime(M["condition_id"].map(per_mark_min), unit="ns", utc=True)


# Check condition ID unique
assert M["condition_id"].is_unique, "Condition IDs are not unique"


#
# Extract event group and team names from event title 
# 

# Suffixes for different event groups
SUFFIXES = ["More Markets", "Exact Score", "Player Props",
            "Halftime Result", "Total Corners", "First Team to Score"]

# Move suffixes from event_title into event_group
title = M["event_title"]
M["event_group"] = None
for suf in SUFFIXES:
    ends = title.str.endswith(" - " + suf)
    M.loc[ends, "event_group"] = suf              # add to event_group
    title = title.str.removesuffix(" - " + suf)   # strip from title

# Extract team names
teams = title.str.split(" vs. ", n=1, expand=True)
M["home"] = teams[0]
M["away"] = teams[1]

# Remove rows with no "vs" in the title
bad = M["away"].isna()
n_in = len(M)
n_futures = bad.sum()
M = M[~bad].copy()


#
# Extract market type and parameters
#

# For each question we replace the home and away team names with H/A
# and return all numbers in the question in order
NUM = re.compile(r"\d+(?:\.\d+)?")
def template(row):
    q = row["question"]
    # Replace the longer name first, in case one team name contains the other
    pairs = sorted([(row["home"], "{H}"), (row["away"], "{A}")],
                   key=lambda p: -len(p[0]))
    for name, tag in pairs:
        q = q.replace(name, tag)
    numbers = NUM.findall(q)
    return (NUM.sub("{N}", q), numbers)

template_nums = M.apply(template, axis=1)
M["template"] = template_nums.str[0]  # Save the template question
nums          = template_nums.str[1]  # Save any numbers to be saved in exact score & line

# Map the template question to a usable format
# template: (market_type, period, team_side)
TEMPLATES = {
    # Exact score
    "Exact Score: {H} {N} - {N} {A}?":                ("exact_score", "FT", None),
    "Exact Score: Any Other Score?":                  ("exact_score_other", "FT", None),

    # Match totals
    "{H} vs. {A}: O/U {N}":                           ("total", "FT", None),
    "{H} vs. {A}: {N}st Half O/U {N}":                ("total", "1H", None),
    "{H} vs. {A}: {N}nd Half O/U {N}":                ("total", "2H", None),

    # Team totals
    "{H} vs. {A}: {H} O/U {N}":                       ("team_total", "FT", "H"),
    "{H} vs. {A}: {A} O/U {N}":                       ("team_total", "FT", "A"),
    "{H} vs. {A}: {H} {N}st Half O/U {N}":            ("team_total", "1H", "H"),
    "{H} vs. {A}: {A} {N}st Half O/U {N}":            ("team_total", "1H", "A"),

    # Spreads
    "Spread: {H} (-{N})":                             ("spread", "FT", "H"),
    "Spread: {A} (-{N})":                             ("spread", "FT", "A"),
    "{N}st Half Spread: {H} (-{N})":                  ("spread", "1H", "H"),
    "{N}st Half Spread: {A} (-{N})":                  ("spread", "1H", "A"),

    # Win / draw
    "Will {H} win on {N}-{N}-{N}?":                   ("moneyline", "FT", "H"),
    "Will {A} win on {N}-{N}-{N}?":                   ("moneyline", "FT", "A"),
    "{H} leading at halftime?":                       ("moneyline", "1H", "H"),
    "{A} leading at halftime?":                       ("moneyline", "1H", "A"),
    "Will {H} vs. {A} end in a draw?":                ("draw", "FT", None),
    "{H} vs. {A}: Draw at halftime?":                 ("draw", "1H", None),

    # Two-way (no draw): token 0 = home team
    "{H} vs. {A}: Team to Advance":                   ("advance", "FT", "H"),
    "{H} vs. {A}: Game Winner":                       ("advance", "FT", "H"),

    # Both teams to score
    "{H} vs. {A}: Both Teams to Score":               ("btts", "FT", None),
    "{H} vs. {A}: Both Teams to Score in First Half": ("btts", "1H", None),

    # First to score
    "{H} to score first vs. {A}?":                    ("first_to_score", "FT", "H"),
    "{A} to score first vs. {H}?":                    ("first_to_score", "FT", "A"),
    "{H} vs. {A}: Neither team to score first?":      ("first_to_score", "FT", None),

    # Corners (parked)
    "{H} vs. {A}: O/U {N} Total Corners":             ("corners", "FT", None),
    "{H} vs. {A}: {N}st Half O/U {N} Total Corners":  ("corners", "1H", None),
    "{H} vs. {A}: {H} O/U {N} Corners":               ("corners", "FT", "H"),
    "{H} vs. {A}: {A} O/U {N} Corners":               ("corners", "FT", "A"),
}

# Apply and save the results
type_period_team = M["template"].map(TEMPLATES)
M["market_type"] = type_period_team.str[0]
M["period"]      = type_period_team.str[1]
team             = type_period_team.str[2]
M["team_side"] = team   # Saves the side that the market applies to where applicable (e.g. {home} scores first )
M["team"] = np.select([team=="H", team=="A"], [M["home"], M["away"]], default=None)

# Set the data for player prop events (e.g. Ronaldo to score?)
M.loc[M["event_group"] == "Player Props", ["market_type", "period"]] = ["player_prop", "FT"]

# Set any extra market types to "other"
other = M["market_type"].isna()
M.loc[other, ["market_type", "period"]] = ["other", "FT"]

# Store the numeric part of the market
M["line"] = pd.to_numeric(nums.str[-1])
M.loc[M["market_type"] == "spread", "line"] *= -1
M.loc[~M["market_type"].isin(["total", "team_total", "spread", "corners"]), "line"] = np.nan

# Special case: store the market's score for exact goal markets
M["home_goals"] = np.where(M["market_type"] == "exact_score", pd.to_numeric(nums.str[0]), np.nan)
M["away_goals"] = np.where(M["market_type"] == "exact_score", pd.to_numeric(nums.str[1]), np.nan)


# Save relevent columns to parquet
MARKETS = M[["condition_id", "event_id", "event_title", "event_group", 
            "home", "away", "question", "template", "market_type", 
            "period", "team_side", "team", "line", "home_goals", 
            "away_goals", "token0_id", "token0_outcome", "token1_id", 
            "token1_outcome", "first_seen_utc"]]
MARKETS.to_parquet(TIDY / "markets_parsed.parquet")


# Print summary
n_other = (MARKETS["market_type"] == "other").sum()
print(f"markets_parsed.parquet: {len(MARKETS):,} of {n_in:,} markets "
      f"(dropped {n_futures:,} futures), {n_other:,} unmatched -> \"other\"")