"""
funding_parser.py

Reads Hyperliquid funding export CSVs and returns a clean DataFrame.

Supports TWO export formats:
  OLD format (manual export):
    columns: time, coin, sz, side, payment, rate
    timestamps: '7/10/2025 - 17:00:00' PDT (UTC-7)

  NEW format (Hyperliquid API full export):
    columns: time, coin, usdc, szi, fundingRate, payment_id, type
    timestamps: Unix milliseconds UTC
    - 'usdc'        → payment amount (negative = paid, positive = received)
    - 'szi'         → signed position size (positive = long, negative = short)
    - 'fundingRate' → funding rate
    - 'payment_id'  → dedup key (hash or zero-hash)
    - 'type'        → always 'funding'
    - side inferred from sign of szi

Format is auto-detected from column names.

Key rules:
  payment < 0 = paid funding (was long in high-funding environment — most of trader's data)
  payment > 0 = received funding (was short, like ASTER positions)
"""

import pandas as pd
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo


# ── Data structure ─────────────────────────────────────────────────────────────

@dataclass
class FundingEvent:
    """
    Represents a single funding payment or receipt.

    payment < 0 → paid (cost; or basis increase under moderate treatment)
    payment > 0 → received (income; or basis decrease under moderate treatment)
    """
    time: datetime
    coin: str
    payment: float      # negative = paid, positive = received
    rate: float
    sz: float           # absolute position size when funding applied
    side: str           # 'Long' or 'Short'


# ── Format detection ───────────────────────────────────────────────────────────

def _detect_format(df: pd.DataFrame) -> str:
    if "payment" in df.columns and "sz" in df.columns and "side" in df.columns:
        return "old"
    if "usdc" in df.columns and "szi" in df.columns:
        return "new"
    raise ValueError(
        "Cannot detect funding CSV format. "
        "Expected 'payment'/'sz'/'side' (old) or 'usdc'/'szi' (new)."
    )


# ── Timestamp parsing ──────────────────────────────────────────────────────────

def _parse_old_timestamp(raw: str) -> pd.Timestamp:
    """Converts '7/10/2025 - 17:00:00' (PDT) → UTC."""
    cleaned = raw.replace(" - ", " ")
    ts = pd.to_datetime(cleaned, format="%m/%d/%Y %H:%M:%S")
    pacific = ZoneInfo("America/Los_Angeles")
    return ts.tz_localize(pacific).tz_convert("UTC")


# ── Main parser ────────────────────────────────────────────────────────────────

def load_funding(filepath: str) -> pd.DataFrame:
    """
    Loads a Hyperliquid funding export, normalizes to a standard schema,
    deduplicates, and adds helper columns.

    Returns a DataFrame sorted oldest-first with these columns:
        time_dt, coin, payment, rate, sz, side,
        is_paid (True when cash went out),
        is_received (True when cash came in)
    """
    df = pd.read_csv(filepath)
    fmt = _detect_format(df)

    if fmt == "old":
        df = _normalize_old_format(df)
    else:
        df = _normalize_new_format(df)

    # Deduplicate
    if "payment_id" in df.columns:
        # New format: use payment_id for dedup (zero-hash means no real ID — fall back to time+coin)
        zero_hash = "0x0000000000000000000000000000000000000000000000000000000000000000"
        has_real_id = df["payment_id"] != zero_hash
        before = len(df)
        # Real IDs: dedup on payment_id
        real = df[has_real_id].drop_duplicates(subset=["payment_id"])
        # Zero IDs: dedup on (time_dt, coin)
        zero = df[~has_real_id].drop_duplicates(subset=["time_dt", "coin"])
        df = pd.concat([real, zero], ignore_index=True)
        removed = before - len(df)
        if removed > 0:
            print(f"  Dedup: removed {removed} duplicate funding rows")
    else:
        before = len(df)
        df = df.drop_duplicates(subset=["time_dt", "coin"]).copy()
        removed = before - len(df)
        if removed > 0:
            print(f"  Dedup: removed {removed} duplicate (time, coin) rows")

    # Direction flags
    df["is_paid"] = df["payment"] < 0
    df["is_received"] = df["payment"] > 0

    df = df.sort_values("time_dt").reset_index(drop=True)
    return df


def _normalize_old_format(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes old funding CSV format."""
    expected = {"time", "coin", "sz", "side", "payment", "rate"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in old-format funding CSV: {missing}")

    df = df.copy()
    df["time_dt"] = df["time"].apply(_parse_old_timestamp)
    # Rename to standard names (already match for old format)
    return df[["time_dt", "coin", "payment", "rate", "sz", "side"]]


def _normalize_new_format(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes new Hyperliquid API funding export format."""
    expected = {"time", "coin", "usdc", "szi", "fundingRate"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in new-format funding CSV: {missing}")

    out = pd.DataFrame()
    out["time_dt"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    out["coin"] = df["coin"]
    out["payment"] = df["usdc"]         # negative = paid, positive = received
    out["rate"] = df["fundingRate"]
    out["sz"] = df["szi"].abs()         # absolute position size
    out["side"] = df["szi"].apply(lambda x: "Long" if x >= 0 else "Short")

    if "payment_id" in df.columns:
        out["payment_id"] = df["payment_id"]

    return out


# ── FundingEvent conversion ────────────────────────────────────────────────────

def to_funding_events(df: pd.DataFrame) -> list[FundingEvent]:
    """Converts the DataFrame into a list of FundingEvent dataclasses."""
    events = []
    for _, row in df.iterrows():
        events.append(FundingEvent(
            time=row["time_dt"],
            coin=row["coin"],
            payment=row["payment"],
            rate=row["rate"],
            sz=row["sz"],
            side=row["side"],
        ))
    return events


# ── Summary helper ─────────────────────────────────────────────────────────────

def summarize_funding(df: pd.DataFrame) -> None:
    """Prints a breakdown of funding events by coin and direction."""
    print("=== Funding Parser Summary ===")
    print(f"Total funding events: {len(df)}")

    paid_df = df[df["is_paid"]]
    recv_df = df[df["is_received"]]
    print(f"  Paid (negative):     {len(paid_df)} events")
    print(f"  Received (positive): {len(recv_df)} events")
    print(f"  Zero payment:        {len(df) - len(paid_df) - len(recv_df)} events")
    print(f"\nCoins with funding: {sorted(df['coin'].unique())}")

    print("\nBy coin (net payment):")
    by_coin = df.groupby("coin")["payment"].agg(["sum", "count"]).rename(
        columns={"sum": "net_payment", "count": "events"}
    )
    for coin, row in by_coin.iterrows():
        direction = "PAID" if row["net_payment"] < 0 else "RECEIVED"
        print(f"  {coin:<12} {row['events']:>4} events  net ${row['net_payment']:>12.2f}  ({direction})")

    total_paid = paid_df["payment"].sum()
    total_recv = recv_df["payment"].sum()
    print(f"\nTotal paid out:  ${total_paid:>12.2f}")
    print(f"Total received:  ${total_recv:>12.2f}")
    print(f"Net funding:     ${df['payment'].sum():>12.2f}")
    if len(df) > 0:
        print(f"Date range: {df['time_dt'].min()} to {df['time_dt'].max()}")


# ── Run directly for a quick smoke test ───────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    data_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample", "funding_history.csv"
    )

    if len(sys.argv) > 1:
        data_path = sys.argv[1]

    print(f"Loading: {data_path}\n")
    df = load_funding(data_path)
    summarize_funding(df)

    print("\n--- First 5 rows ---")
    print(df[["time_dt", "coin", "side", "payment", "rate", "sz"]].head(5).to_string())
