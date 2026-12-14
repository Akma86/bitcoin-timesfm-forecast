"""Scrape complete daily Bitcoin historical price data from CoinMarketCap."""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

CMC_HISTORICAL_URL = (
    "https://api.coinmarketcap.com/data-api/v3.1/cryptocurrency/historical"
)
BTC_ID = 1
USD_CONVERT_ID = 2781
# Bitcoin genesis block date; public USD market data on CMC begins 2010-07-13.
BTC_GENESIS_DATE = datetime(2009, 1, 3, tzinfo=timezone.utc)
# CMC caps each response at 400 daily records, so we paginate in 365-day windows.
CHUNK_DAYS = 365


def fetch_cmc_chunk(
    session: requests.Session,
    start_dt: datetime,
    end_dt: datetime,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Fetch one daily OHLCV chunk from CoinMarketCap with exponential backoff."""
    params = {
        "id": BTC_ID,
        "convertId": USD_CONVERT_ID,
        "timeStart": int(start_dt.timestamp()),
        "timeEnd": int(end_dt.timestamp()),
        "interval": "daily",
    }
    for attempt in range(max_retries):
        response = session.get(CMC_HISTORICAL_URL, params=params, timeout=20)
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(2 ** (attempt + 1))
            continue
        response.raise_for_status()
        payload = response.json()
        return payload.get("data", {}).get("quotes", [])

    response.raise_for_status()
    return []


def flatten_quotes(quotes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten nested CMC quote objects into tabular row dictionaries."""
    rows: list[dict[str, Any]] = []
    for item in quotes:
        quote = item.get("quote", {})
        rows.append(
            {
                "timeOpen": item.get("timeOpen"),
                "timeClose": item.get("timeClose"),
                "timeHigh": item.get("timeHigh"),
                "timeLow": item.get("timeLow"),
                "name": quote.get("name"),
                "open": quote.get("open"),
                "high": quote.get("high"),
                "low": quote.get("low"),
                "close": quote.get("close"),
                "volume": quote.get("volume"),
                "marketCap": quote.get("marketCap"),
                "circulatingSupply": quote.get("circulatingSupply"),
                "timestamp": quote.get("timestamp"),
            }
        )
    return rows


def scrape_bitcoin_history(
    start_dt: datetime = BTC_GENESIS_DATE,
    end_dt: datetime | None = None,
    delay_seconds: float = 0.3,
) -> pd.DataFrame:
    """Scrape daily Bitcoin historical data from start_dt up to end_dt (UTC)."""
    if end_dt is None:
        end_dt = datetime.now(timezone.utc)

    all_rows: list[dict[str, Any]] = []
    cursor = start_dt

    with requests.Session() as session:
        session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json",
            }
        )

        while cursor < end_dt:
            chunk_end = min(cursor + timedelta(days=CHUNK_DAYS), end_dt)
            quotes = fetch_cmc_chunk(session, cursor, chunk_end)
            if quotes:
                all_rows.extend(flatten_quotes(quotes))
            cursor = chunk_end
            time.sleep(delay_seconds)

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df

    df = (
        df.drop_duplicates(subset=["timeOpen"])
        .sort_values("timeOpen", ascending=True)
        .reset_index(drop=True)
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape full historical Bitcoin daily price data from CoinMarketCap."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/bitcoin_historical_data.csv"),
        help="Output CSV path (default: data/bitcoin_historical_data.csv)",
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="CSV delimiter, e.g. ',' or ';' (default: ',')",
    )
    args = parser.parse_args()

    df = scrape_bitcoin_history()
    if df.empty:
        raise RuntimeError("No Bitcoin historical data returned from CoinMarketCap.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, sep=args.sep, index=False)

    print(f"Saved {len(df)} rows to {args.output}")
    print(f"Date range: {df['timeOpen'].iloc[0]} -> {df['timeOpen'].iloc[-1]}")
    print(
        f"First close: ${df['close'].iloc[0]:.4f} | "
        f"Latest close: ${df['close'].iloc[-1]:,.2f}"
    )


if __name__ == "__main__":
    main()
