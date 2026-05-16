# src/ingestion/fetch_hyperliquid.py
# Downloads all trades and funding from the Hyperliquid API.
# Always overwrites data/hyperliquid_trades_full.csv and data/hyperliquid_funding_full.csv.
# Run: python -m src.ingestion.fetch_hyperliquid [wallet_address]

import sys
import time
import pandas as pd
import requests
from pathlib import Path

API_URL = "https://api.hyperliquid.xyz/info"

# Fixed output paths — always overwritten so ingest_hyperliquid can find them without glob
DATA_DIR = Path("data")
TRADES_FILE = DATA_DIR / "hyperliquid_trades_full.csv"
FUNDING_FILE = DATA_DIR / "hyperliquid_funding_full.csv"


def _post(payload: dict) -> list | None:
    """POST to the Hyperliquid API with retry + rate-limit handling."""
    for attempt in range(7):
        try:
            r = requests.post(API_URL, json=payload, timeout=30)
            if r.status_code == 429:
                wait = (attempt + 1) * 10
                print(f"  Rate limited — waiting {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"  Request error (attempt {attempt + 1}): {e}")
            time.sleep(5)
    return None


def fetch_trades(wallet: str) -> pd.DataFrame:
    """
    Fetches all trade fills for a wallet using the userFillsByTime endpoint.
    Paginates forward in time until the API returns no more rows.
    """
    print("Fetching trades...")
    all_rows = []
    cursor_ms = 0
    end_ms = int(time.time() * 1000)

    while cursor_ms < end_ms:
        data = _post({
            "type": "userFillsByTime",
            "user": wallet,
            "startTime": cursor_ms,
            "endTime": end_ms,
        })
        if not data:
            break

        all_rows.extend(data)
        # Advance cursor past the latest timestamp in this page
        cursor_ms = max(r.get("time", 0) for r in data) + 1
        print(f"  {len(all_rows):,} trades fetched...")
        time.sleep(0.9)

    print(f"Done: {len(all_rows):,} trade rows")
    return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()


def fetch_funding(wallet: str) -> pd.DataFrame:
    """
    Fetches all funding payments for a wallet using the userFunding endpoint.
    Paginates forward in time until the API returns no more rows.
    """
    print("Fetching funding payments... (may take 2–5 min for large accounts)")
    rows = []
    cursor_ms = 0
    end_ms = int(time.time() * 1000)

    while cursor_ms < end_ms:
        data = _post({
            "type": "userFunding",
            "user": wallet,
            "startTime": cursor_ms,
            "endTime": end_ms,
        })
        if not data:
            break

        for item in data:
            d = item.get("delta", {})
            rows.append({
                "time":        item.get("time"),
                "coin":        d.get("coin", ""),
                "usdc":        d.get("usdc", ""),
                "szi":         d.get("szi", ""),
                "fundingRate": d.get("fundingRate", ""),
                "payment_id":  item.get("hash", ""),
                "type":        "funding",
            })

        cursor_ms = max(item.get("time", 0) for item in data) + 1
        print(f"  {len(rows):,} funding rows fetched...")
        time.sleep(1.3)  # funding endpoint is slower — be conservative

    print(f"Done: {len(rows):,} funding rows")
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.ingestion.fetch_hyperliquid <wallet_address>")
        sys.exit(1)
    wallet = sys.argv[1]
    print(f"Wallet: {wallet[:8]}...{wallet[-6:]}\n")

    DATA_DIR.mkdir(exist_ok=True)

    trades_df = fetch_trades(wallet)
    funding_df = fetch_funding(wallet)

    trades_df.to_csv(TRADES_FILE, index=False)
    funding_df.to_csv(FUNDING_FILE, index=False)

    print(f"\nSaved:")
    print(f"  {TRADES_FILE}  ({len(trades_df):,} rows)")
    print(f"  {FUNDING_FILE}  ({len(funding_df):,} rows)")
    print("\nRun next:  python -m src.ingestion.ingest_hyperliquid")


if __name__ == "__main__":
    main()
