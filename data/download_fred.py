"""
Standalone script to download and cache FRED series used in the experiments.

Usage:
    python data/download_fred.py

Saves cleaned pair datasets to data/ as CSV files.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.calibrator import build_paired_dataset, fetch_fred_series

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent
START = "2016-04-01"
END = "2024-12-31"

PROXIES = {
    "BBB": "BAMLC0A4CBBB",
    "IG": "BAMLC0A0CM",
    "HY": "BAMLH0A0HYM2",
}
MARKET_ID = "SP500"


def main() -> None:
    logger.info("Fetching SP500 from FRED (%s to %s)", START, END)
    market = fetch_fred_series(MARKET_ID, start=START, end=END)

    for proxy_name, fred_id in PROXIES.items():
        logger.info("Fetching %s (%s)", proxy_name, fred_id)
        credit = fetch_fred_series(fred_id, start=START, end=END)
        df = build_paired_dataset(market, credit, proxy_name)
        out_path = DATA_DIR / f"paired_{proxy_name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("Saved %d rows to %s", len(df), out_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
