""" Builds the clean token table and saves it to 
data_sources\VM_data\clean\Tokens.parquet

"""

import pandas as pd
import numpy as np

from data_sources.VM_data.config import UNIV, TIDY

#
# Build and clean the token table
#
U = pd.read_json(UNIV, lines=True, dtype={"asset_id": str})
U = U.sort_values(by="first_seen_ns") # sort so when we drop duplicates we only keep
                                      # the first seen

# Filter to football
U = U[U["tags"].apply(lambda lst: "Soccer" in lst)]

# Remove duplicates
U = U.drop_duplicates(subset=["asset_id"])

# Count tokens 
s = U.groupby("condition_id").size()

# Get condition_id for 1 token markets
conds = s[s==1].index

# Drop markets with just one token
U = U[~U["condition_id"].isin(conds)]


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

# Find 0 token market tokens
s = U.groupby("condition_id")["outcome_index"].sum()
zero_token_idx  = s[s == 0].index

# Questions with both team names give two 0-tokens
# Instead we set the second team's token to 1
starts_with_outcome = U.apply(lambda row: row["question"].startswith(row["outcome"]), axis=1)
U.loc[U["condition_id"].isin(zero_token_idx) & ~starts_with_outcome, "outcome_index"] = 1

# Check each market (condition_id) has the right tokens
assert (U.groupby("condition_id")["outcome_index"].sum() == 1).all(), "some markets don't have the right tokens"

# Save clean universe
U.to_parquet(TIDY / "universe_clean.parquet")

# Build the clean token table
TOKENS = U[["asset_id", "condition_id", "outcome_index", "outcome"]]
TOKENS.to_parquet(TIDY / "Tokens.parquet")


# Print summary
print(f"Tokens.parquet: {len(TOKENS)} tokens, {TOKENS['condition_id'].nunique()} markets")