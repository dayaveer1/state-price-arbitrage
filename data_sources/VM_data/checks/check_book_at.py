import random
import pandas as pd

from data_sources.VM_data.config import full_hours, SNAP
from data_sources.VM_data.lookup import book_at
from data_sources.VM_data.replay_snapshots import replay_hour


# check_book_at.py: round trip, book_at vs the full replay
if __name__ == "__main__":
    random.seed(0)
    N_HOURS, N_MARKETS = 20, 50
    one_ns = pd.Timedelta(nanoseconds=1)
    stems = [hour.strftime("%Y%m%dT%H") for hour in full_hours]

    test_hours = set(random.sample(stems[3:], N_HOURS))
    books, trusted = {}, set()
    stats = {'changes': 0, 'changes_untrusted': 0, 'seeds': 0, 'matches': 0, 'mismatches': 0, 'stale': 0}
    checked = bad = 0

    for stem in stems:
        replay_hour(stem, books, trusted, stats, [], [])
        if stem not in test_hours:
            continue
        t = pd.to_datetime(stem, format="%Y%m%dT%H", utc=True) + pd.Timedelta(hours=1) - one_ns
        ids = pd.read_parquet(SNAP / f"{stem}.parquet", columns=["condition_id"])["condition_id"]
        cands = [c for c in ids.astype(str).unique() if c in trusted]
        for cid in random.sample(cands, min(N_MARKETS, len(cands))):
            got, want = book_at(cid, t), books[cid]
            checked += 1
            if not want.matches(*got.to_lists()):
                bad += 1
                if bad <= 5:
                    print("BAD", stem, cid)
                    print("  replay :", want.to_lists())
                    print("  book_at:", got.to_lists())
        print(stem, "checked", checked, "bad", bad)

    print("TOTAL checked", checked, "bad", bad)