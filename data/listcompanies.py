#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "requests>=2.31",
#     "pandas>=2.0",
# ]
# ///
"""
Fetch every ASX-listed company code (plus name, GICS industry group,
listing date and market cap) for use in a quant model.

Source: the official ASX company directory file (same CSV behind the
"Download" button on asx.com.au/markets/trade-our-cash-market/directory).
Falls back to the legacy ASXListedCompanies.csv if the primary fails.

Usage:
    python -m pip install -r requirements.txt
    python data/listcompanies.py                       # writes CSV snapshots under data/
    python data/listcompanies.py --format parquet      # needs: python -m pip install pyarrow
    python data/listcompanies.py --min-market-cap 50e6 # drop micro-caps

The CSV includes the ASX code in `code` and its Yahoo Finance form (for example,
`CBA.AX`) in `yahoo_ticker`. Run the script again to fetch the latest directory.
"""
from __future__ import annotations

import argparse
import io
import logging
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger("asx_codes")

SOURCES = [
    # Official directory download (token is the public one the ASX site itself uses;
    # if it ever rotates, grab the new one from the Download link on the ASX directory page)
    "https://asx.api.markitdigital.com/asx-research/1.0/companies/directory/file"
    "?access_token=83ff96335c2d45a094df02a206a39ff4",
    # Legacy fallback (no market cap / listing date)
    "https://www.asx.com.au/asx/research/ASXListedCompanies.csv",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/csv,*/*;q=0.8",
    "Referer": "https://www.asx.com.au/",
}

COLUMN_MAP = {
    "asx code": "code",
    "company name": "name",
    "gics industry group": "gics_industry_group",
    "listing date": "listing_date",
    "market cap": "market_cap",
}
COLUMNS = ["code", "name", "gics_industry_group", "listing_date", "market_cap"]

# The ASX has ~2,000 listed entities; anything far below this means a truncated/bad response.
MIN_EXPECTED_ROWS = 1000


def fetch_csv(url: str, retries: int = 3, timeout: int = 30) -> str:
    """GET the CSV with simple exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp.content.decode("utf-8-sig", errors="replace")
        except requests.RequestException as e:
            last_err = e
            wait = 2**attempt
            log.warning("Attempt %d/%d failed (%s). Retrying in %ds", attempt, retries, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def parse_csv(text: str) -> pd.DataFrame:
    """Parse ASX CSV text into a clean, typed DataFrame."""
    lines = text.splitlines()
    # Legacy file has a few preamble lines before the header; skip to the header row.
    try:
        header_idx = next(i for i, ln in enumerate(lines) if "asx code" in ln.lower())
    except StopIteration:
        raise ValueError("Header row with 'ASX code' not found in response") from None

    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])), dtype=str)
    df.columns = [COLUMN_MAP.get(c.strip().lower(), c.strip().lower()) for c in df.columns]
    df = df.reindex(columns=COLUMNS)  # missing columns (legacy source) become NaN

    df["code"] = df["code"].str.strip().str.upper()
    df["name"] = df["name"].str.strip()
    df["gics_industry_group"] = df["gics_industry_group"].str.strip()
    df = df.dropna(subset=["code"]).drop_duplicates(subset="code")

    df["listing_date"] = pd.to_datetime(df["listing_date"], format="%d/%m/%Y", errors="coerce")
    df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce")
    df["yahoo_ticker"] = df["code"] + ".AX"  # handy for yfinance-style lookups

    return df.sort_values("code").reset_index(drop=True)


def get_asx_companies() -> pd.DataFrame:
    """Try each source in order; return the first that validates."""
    for url in SOURCES:
        host = url.split("/")[2]
        try:
            log.info("Fetching from %s", host)
            df = parse_csv(fetch_csv(url))
            if len(df) < MIN_EXPECTED_ROWS:
                raise ValueError(f"Only {len(df)} rows returned (expected >= {MIN_EXPECTED_ROWS})")
            log.info("Got %d companies from %s", len(df), host)
            return df
        except Exception as e:  # noqa: BLE001 - we want to fall through to the next source
            log.error("Source %s failed: %s", host, e)
    raise SystemExit("All sources failed. Check your connection or update the source URLs.")


def save(df: pd.DataFrame, out_dir: Path, fmt: str) -> list[Path]:
    """Write a dated snapshot plus a *_latest copy (dated snapshots help avoid look-ahead bias)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    paths = [out_dir / f"asx_companies_{stamp}.{fmt}", out_dir / f"asx_companies_latest.{fmt}"]
    for p in paths:
        if fmt == "csv":
            df.to_csv(p, index=False)
        elif fmt == "parquet":
            df.to_parquet(p, index=False)  # requires pyarrow
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Scrape all ASX-listed company codes.")
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--format", choices=["csv", "parquet"], default="csv")
    ap.add_argument(
        "--min-market-cap",
        type=float,
        default=None,
        help="Drop companies below this market cap in AUD (e.g. 50e6). Rows with no cap are kept.",
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    df = get_asx_companies()

    if args.min_market_cap is not None:
        keep = df["market_cap"].isna() | (df["market_cap"] >= args.min_market_cap)
        log.info("Market cap filter: %d -> %d rows", len(df), keep.sum())
        df = df[keep].reset_index(drop=True)

    try:
        paths = save(df, args.out_dir, args.format)
    except ImportError:
        sys.exit("Parquet needs pyarrow:  uv add pyarrow   (or use --format csv)")

    for p in paths:
        log.info("Wrote %s", p)
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()