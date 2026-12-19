""" Builds the clean token table and saves it to 
data_sources\VM_data\clean\Tokens.parquet

"""

import pandas as pd
import numpy as np
from pathlib import Path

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

#
# Check for hours that were not recorded and hours that had no data 
#

files = sorted(DONE.glob("*.json"))

times = []
for f in files:
    t = pd.to_datetime(f.stem, format="%Y%m%dT%H")
    if t >= START: 
        times.append(t)

minT = min(times)
maxT = max(times)

full_hours = pd.date_range(minT, maxT, freq="h")

print(f"Total hours recorded: {len(times)}")
print(f"Total hours elapsed : {len(full_hours)}")

hd = len(full_hours) - len(times)

print(f"Hours dropped: {hd}")

# Print any missing hours
if hd > 0:
    missing = sorted( set(full_hours) - set(times) )
    print(f"Missing hours:")
    print(*missing)

# Print number of hours with no recorded data
# We assume that there was no data to record in these hours
subfolders = ["bbo", "books", "other", "price_change", "trades"]
subfolder_files_missing = []
for sf in subfolders:
    path = RAW / "parquet" / sf
    sf_files = sorted(path.glob("*.parquet"))
    sf_times = [pd.to_datetime(f.stem, format="%Y%m%dT%H") for f in sf_files]

    missing = sorted(set(full_hours) - set(sf_times))
    subfolder_files_missing.append(missing)
    print(f"Number of files missing from {sf}: {len(missing)}")

for m, sf in zip(subfolder_files_missing, subfolders):
    if len(m) == 0: continue
    print(f"\nMissing files from {sf}:")
    print(*m)


# TRADE = RAW / "parquet" / "trades"
# trade_files = sorted(TRADE.glob("*.parquet"))

# trades = []
# dates = []
# for tf in trade_files:
#     dates.append(pd.to_datetime(tf.stem, format="%Y%m%dT%H"))
#     df = pd.read_parquet(tf, engine="pyarrow")
#     trades.append(len(df))
# s = pd.Series(trades, index = dates)
# s = s.reindex(full_hours, fill_value=0) 

divider()

#
# Build and clean the token table
#
U = pd.read_json(UNIV, lines=True, dtype={"asset_id": str})
U = U.sort_values(by="first_seen_ns")
print("Markets")
print(U.head())

# Check how many copies of the same market
print("\n\nDuplicates of each market:")
print(U["market_id"].value_counts())

# print("\n\nTypes")
# print(U.dtypes)

# print("\n\nasset_id 0")
# print(U.loc[0, "asset_id"])

# Filter to football
U = U[U["tags"].apply(lambda lst: "Soccer" in lst)]

# Remove duplicates
U = U.drop_duplicates(subset=["asset_id"])

# Count tokens 
print("\n\nHow many markets have how many tokens:")
s = U.groupby("condition_id").size()
print(s.value_counts())

# Get condition_id for 1 token markets
conds = s[s==1].index
one_tokens = U[U["condition_id"].isin(conds)]

# Get most recent 1 token market
ot_ns = one_tokens["first_seen_ns"]
print("\n\nMost recent 1 token market:")
print(pd.to_datetime(ot_ns.max(), unit="ns"))

# Filter 1 market tokens
U = U[~U["condition_id"].isin(conds)]

print("\n\nCommon outcome types")
print(U["outcome"].value_counts().head(20))

#
# Set the token_index
#

# 0 represents Yes/Over and 1 represent No/Under
# Additionally,
# 0 represents the team named in the question (the market title)
yes_or_over = U["outcome"].isin(["Yes", "Over"])
no_or_under = U["outcome"].isin(["No", "Under"])
cond = yes_or_over | (~no_or_under & U.apply(lambda row: row["outcome"] in row["question"], axis=1))
U["outcome_index"] = np.where(cond, 0, 1)

# Check each market (condition_id) has two tokens
print("\n\nSum of tokens:")
print(U.groupby("condition_id")["outcome_index"].sum().value_counts())

# Find 0 token market tokens
s = U.groupby("condition_id")["outcome_index"].sum()
zero_token_idx  = s[s == 0].index
zero_token = U[U["condition_id"].isin(zero_token_idx)]
grouped_zero_token = zero_token.groupby("condition_id")
print()
pd.set_option("display.max_colwidth", None)
for key, item in grouped_zero_token:
    print(grouped_zero_token.get_group(key)[["question", "outcome"]], "\n\n")


# Questions with both team names give two 0-tokens
# Instead we set the second team's token to 1
starts_with_outcome = U.apply(lambda row: row["question"].startswith(row["outcome"]), axis=1)
U.loc[U["condition_id"].isin(zero_token_idx) & ~starts_with_outcome, "outcome_index"] = 1

# Check each market (condition_id) has two tokens
print("\n\nSum of tokens:")
print(U.groupby("condition_id")["outcome_index"].sum().value_counts())

# Save clean universe
U.to_parquet(TIDY / "universe_clean.parquet")

# Build the clean token table
TOKENS = U[["asset_id", "condition_id", "outcome_index", "outcome"]]
TOKENS.to_parquet(TIDY / "Tokens.parquet")

