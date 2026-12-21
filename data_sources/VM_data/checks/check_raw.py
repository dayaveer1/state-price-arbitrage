''' Check raw

'''
import pandas as pd
from data_sources.VM_data.config import DONE, START, RAW, full_hours


#
# Check for hours that were not recorded and hours that had no data 
#
def check_files_within_hour():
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

#
# Print number of hours with no recorded data
# We assume that there was no data to record in these hours
#
def check_missing_data():
    subfolders = ["bbo", "books", "other", "price_change", "trades"]
    subfolder_files_missing = []
    for sf in subfolders:
        path = RAW / "parquet" / sf
        sf_files = sorted(path.glob("*.parquet"))
        sf_times = [pd.to_datetime(f.stem, format="%Y%m%dT%H") for f in sf_files]

        missing = sorted(set(full_hours) - set(sf_times))
        subfolder_files_missing.append(missing)
        print(f"Number of files missing from {sf}: {len(missing)}")

        if len(missing) != 0:
            print(f"\nMissing files from {sf}:")
            print(*missing)

