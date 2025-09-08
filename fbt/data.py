"""Data layer: download, parse and resample the Ken French 49 industry portfolios.

Source: Kenneth R. French Data Library, "49 Industry Portfolios [Daily]",
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
The data is free to download for research; it is not redistributed in this repo. `download`
fetches it and records the SHA-256 of the exact file used, so results can be tied to a
specific vintage (the library is revised as CRSP updates).

The CSV holds several blocks ("Average Value Weighted Returns -- Daily", "Average Equal
Weighted Returns -- Daily", ...), each a header line of industry names followed by
YYYYMMDD rows of returns in percent. Missing values are -99.99 or -999.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
       "49_Industry_Portfolios_daily_CSV.zip")
RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
CSV_NAME = "49_Industry_Portfolios_Daily.csv"
VALUE_WEIGHTED = "Average Value Weighted Returns -- Daily"
EQUAL_WEIGHTED = "Average Equal Weighted Returns -- Daily"


def download(dest: str = RAW_DIR, url: str = URL) -> str:
    """Download and unzip the CSV into `dest`; write SOURCE.txt with URL, date and SHA-256."""
    os.makedirs(dest, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()
    digest = hashlib.sha256(blob).hexdigest()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extract(CSV_NAME, dest)
    with open(os.path.join(dest, "SOURCE.txt"), "w") as f:
        f.write(f"url: {url}\ndownloaded_utc: {dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%MZ}\n"
                f"zip_sha256: {digest}\n")
    return os.path.join(dest, CSV_NAME)


def parse_french_csv(text: str, section: str = VALUE_WEIGHTED) -> pd.DataFrame:
    """Return one block as a DataFrame of decimal returns, DatetimeIndex, NaN for missing."""
    lines = text.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == section)
    except StopIteration:
        raise ValueError(f"section {section!r} not found") from None
    header = [h.strip() for h in lines[start + 1].split(",")[1:]]
    dates, rows = [], []
    for line in lines[start + 2:]:
        parts = line.split(",")
        key = parts[0].strip()
        if not (len(key) == 8 and key.isdigit()):
            break  # blank line or next block: this block is over
        dates.append(pd.Timestamp(year=int(key[:4]), month=int(key[4:6]), day=int(key[6:])))
        rows.append([float(p) for p in parts[1:]])
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"), columns=header)
    df = df.mask(df <= -99.99)  # -99.99 and -999 are the library's missing-value codes
    return df / 100.0


def load_industries(path: str | None = None, section: str = VALUE_WEIGHTED) -> pd.DataFrame:
    path = path or os.path.join(RAW_DIR, CSV_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run `python -m fbt.data download` first")
    with open(path, encoding="latin-1") as f:
        return parse_french_csv(f.read(), section)


def to_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Compound daily returns into calendar-month returns, indexed by month end.

    A month is NaN for an industry unless it has a return on every trading day of the
    month in the data. Partial months (an industry entering mid-month) are dropped rather
    than treated as a full month of performance.
    """
    grouped = (1.0 + daily).groupby(daily.index.to_period("M"))
    compounded = grouped.prod(min_count=1) - 1.0
    complete = grouped.count() == grouped.size().values[:, None]
    out = compounded.where(complete)
    out.index = out.index.to_timestamp(how="end").normalize()
    out.index.name = "month"
    return out


def summary(df: pd.DataFrame) -> str:
    first_valid = df.apply(lambda s: s.first_valid_index())
    return (f"{df.shape[0]:,} rows x {df.shape[1]} industries, {df.index[0]:%Y-%m-%d} .. "
            f"{df.index[-1]:%Y-%m-%d}\n"
            f"missing values: {int(df.isna().sum().sum()):,}\n"
            f"industries starting after the first date: "
            f"{', '.join(f'{c} ({d:%Y-%m})' for c, d in first_valid.items() if d != df.index[0])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "summary"])
    args = ap.parse_args()
    if args.cmd == "download":
        print(download())
        print(open(os.path.join(RAW_DIR, "SOURCE.txt")).read().strip())
    else:
        d = load_industries()
        print("daily:  " + summary(d))
        m = to_monthly(d)
        print(f"monthly: {m.shape[0]:,} months, {m.index[0]:%Y-%m} .. {m.index[-1]:%Y-%m}, "
              f"missing {int(m.isna().sum().sum()):,}")


if __name__ == "__main__":
    main()
