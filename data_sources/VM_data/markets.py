""" Parses the tokens to build a market table and saves it to 
data_sources/VM_data/clean/markets_parsed.parquet

"""

import pandas as pd
import numpy as np
from pathlib import Path
import re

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

# Retrieve recorded data
files  = sorted(DONE.glob("*.json"))
univ   = pd.read_json(UNIV, lines=True, dtype={"asset_id": str})
tokens = pd.read_parquet(TOKS, engine="pyarrow")
U = pd.read_parquet(UNIC, engine="pyarrow")

tok0 = U[U["outcome_index"] == 0]
tok0 = tok0.rename(columns = {
    "asset_id": "token0_id",
    "outcome": "token0_outcome"
})

tok1 = U[U["outcome_index"] == 1]
tok1 = tok1[["condition_id", "asset_id", "outcome"]]
tok1 = tok1.rename(columns = {
    "asset_id": "token1_id",
    "outcome": "token1_outcome"
})

M = tok0.merge(tok1, on="condition_id")

per_mark_min = U.groupby("condition_id")["first_seen_ns"].min()
M["first_seen_utc"] = pd.to_datetime(M["condition_id"].map(per_mark_min), unit="ns", utc=True)
print(f"\n\nCondition ID unique: {M["condition_id"].is_unique}")

print(M.columns)

print("\n\nMarket name endings:")
has_dash = M["event_title"].str.contains(" - ", regex=False)
endings = M.loc[has_dash, "event_title"].str.rsplit(" - ", n=1).str[1]
print(endings.value_counts().head(30))

SUFFIXES = ["More Markets", "Exact Score", "Player Props",
            "Halftime Result", "Total Corners", "First Team to Score"]

title = M["event_title"]
M["event_group"] = None
for suf in SUFFIXES:
    ends = title.str.endswith(" - " + suf)
    M.loc[ends, "event_group"] = suf
    title = title.str.removesuffix(" - " + suf)

teams = title.str.split(" vs. ", n=1, expand=True)
M["home"] = teams[0]
M["away"] = teams[1]

bad = M["away"].isna()
print(f"\nTitles without ' vs. ': {bad.sum()}")
print(M.loc[bad, ["event_title", "tags"]].drop_duplicates("event_title").head(20))
M = M[~bad].copy()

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
M["template"] = template_nums.str[0]
nums          = template_nums.str[1]
print(M["template"].value_counts().head(40))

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

type_period_team = M["template"].map(TEMPLATES)
M["market_type"] = type_period_team.str[0]
M["period"]      = type_period_team.str[1]

team             = type_period_team.str[2]
M["team_side"] = team
M["team"] = np.select([team=="H", team=="A"], [M["home"], M["away"]], default=None)

M.loc[M["event_group"] == "Player Props", ["market_type", "period"]] = ["player_prop", "FT"]

other = M["market_type"].isna()
M.loc[other, ["market_type", "period"]] = ["other", "FT"]

print("\n\nMarket Types")
print(M["market_type"].value_counts().head(40))


M["line"] = pd.to_numeric(nums.str[-1])
M.loc[M["market_type"] == "spread", "line"] *= -1
M.loc[~M["market_type"].isin(["total", "team_total", "spread", "corners"]), "line"] = np.nan


M["home_goals"] = np.where(M["market_type"] == "exact_score", pd.to_numeric(nums.str[0]), np.nan)
M["away_goals"] = np.where(M["market_type"] == "exact_score", pd.to_numeric(nums.str[1]), np.nan)

print(M.groupby("market_type")[["line", "home_goals", "away_goals"]].describe())

MARKETS = M[["condition_id", "event_id", "event_title", "event_group", 
            "home", "away", "question", "template", "market_type", 
            "period", "team_side", "team", "line", "home_goals", 
            "away_goals", "token0_id", "token0_outcome", "token1_id", 
            "token1_outcome", "first_seen_utc"]]
MARKETS.to_parquet(TIDY / "markets_parsed.parquet")