"""Download the hotel booking dataset and report what is in it.

The raw file is never committed: `data/` is gitignored. Run this once to
populate it locally.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-02-11/hotels.csv"
)
RAW = Path(__file__).resolve().parent.parent / "data" / "hotels.csv"

TARGET = "is_canceled"

# Dropped before any training happens. `reservation_status` encodes the target
# exactly (Check-Out -> 0, Canceled/No-Show -> 1) and `reservation_status_date`
# is only known once the booking has already resolved. Keeping either one turns
# the problem into a lookup and inflates every metric.
LEAKY_COLUMNS = ["reservation_status", "reservation_status_date"]


def download(force: bool = False) -> Path:
    """Fetch the CSV into data/ unless it is already there."""
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if RAW.exists() and not force:
        print(f"already present: {RAW}")
        return RAW
    print(f"downloading -> {RAW}")
    urllib.request.urlretrieve(URL, RAW)
    print(f"done ({RAW.stat().st_size / 1e6:.1f} MB)")
    return RAW


def load_raw() -> pd.DataFrame:
    """Read the dataset exactly as published, leaky columns included."""
    if not RAW.exists():
        download()
    return pd.read_csv(RAW)


def load() -> pd.DataFrame:
    """Read the dataset with the leaky columns removed. Use this for modelling."""
    return load_raw().drop(columns=LEAKY_COLUMNS)


def describe_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate reservation_status against the target.

    Every cell off the diagonal is zero, which is what makes the column a
    perfect predictor and therefore useless.
    """
    return pd.crosstab(df["reservation_status"], df[TARGET])


def main() -> int:
    download(force="--force" in sys.argv)
    raw = load_raw()

    print(f"\nshape: {raw.shape[0]:,} rows x {raw.shape[1]} columns")

    rate = raw[TARGET].mean()
    print(f"\ncancellation rate: {rate:.2%}")
    print("a model that always predicts 'not cancelled' would score "
          f"{1 - rate:.2%} accuracy while catching zero cancellations.")

    print("\nleakage check — reservation_status vs the target:")
    print(describe_leakage(raw).to_string())
    print(f"\ndropping {LEAKY_COLUMNS} leaves "
          f"{raw.shape[1] - len(LEAKY_COLUMNS)} usable columns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
