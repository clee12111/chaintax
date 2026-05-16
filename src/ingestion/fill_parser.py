"""
fill_parser.py

Reads Hyperliquid trade export CSVs and returns two clean DataFrames:
  - perp_trades:  perpetual futures fills
  - spot_trades:  spot trades

Supports TWO export formats:
  OLD format (pre-2026 manual export):
    columns: time, coin, dir, px, sz, ntl, fee, closedPnl
    timestamps: '1/17/2025 - 22:02:04' in PDT (UTC-7)

  NEW format (Hyperliquid API full export):
    columns: coin, px, sz, side, time, startPosition, dir, closedPnl,
             hash, oid, crossed, fee, tid, [cloid], feeToken, twapId
    timestamps: Unix milliseconds UTC

Format is auto-detected from column names.

IMPORTANT: closedPnl from the CSV is NOT used for P&L calculation.
Always recalculate from the lot ledger.

Spot coin naming:
  Old format: coin contains '/USDC' (e.g. HYPE/USDC, PUMP/USDC)
  New format: coin starts with '@' (e.g. @107, @188) OR dir is Buy/Sell

Flip orders (new format only):
  'Long > Short': close existing long, open new short — expanded to 2 rows
  'Short > Long': close existing short, open new long — expanded to 2 rows
"""

import pandas as pd
from zoneinfo import ZoneInfo

# ── Spot token name mapping ────────────────────────────────────────────────────
# Hyperliquid uses '@{id}' for spot tokens in the API export format.
# Map known IDs to readable names here. Unknown IDs pass through as-is.
SPOT_TOKEN_NAMES: dict[str, str] = {
    "@107": "HYPE",
    "@188": "TRUMP",
    "@210": "PUMP",
    # @243 unidentified — 1 sell row Nov 2025, passes through as-is
}


# ── Format detection ───────────────────────────────────────────────────────────

def _detect_format(df: pd.DataFrame) -> str:
    """Returns 'old' or 'new' based on the column set present."""
    if "ntl" in df.columns:
        return "old"
    if "startPosition" in df.columns:
        return "new"
    raise ValueError(
        "Cannot detect CSV format — expected 'ntl' (old) or 'startPosition' (new) column."
    )


# ── Timestamp parsing ──────────────────────────────────────────────────────────

def _parse_old_timestamp(raw: str) -> pd.Timestamp:
    """
    Converts '1/17/2025 - 22:02:04' (PDT / America/Los_Angeles) to UTC.

    Hyperliquid's old manual export shows times in Pacific time.
    We localize to PDT then convert to UTC so everything is comparable.
    """
    cleaned = raw.replace(" - ", " ")
    ts = pd.to_datetime(cleaned, format="%m/%d/%Y %H:%M:%S")
    pacific = ZoneInfo("America/Los_Angeles")
    return ts.tz_localize(pacific).tz_convert("UTC")


# ── Flip row expansion ─────────────────────────────────────────────────────────

def _expand_flips(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expands 'Long > Short' and 'Short > Long' flip orders into two rows each:
      1. Close the existing position (size = abs(startPosition))
      2. Open the new position (size = total_sz - abs(startPosition))

    Both rows get the same price. Fee is split proportionally by size.
    Rows with no position to close (startPosition == 0) are treated as plain opens.
    """
    flip_mask = df["dir"].isin(["Long > Short", "Short > Long"])
    if not flip_mask.any():
        return df

    non_flip = df[~flip_mask].copy()
    flip_rows = df[flip_mask].copy()

    expanded = []
    for _, row in flip_rows.iterrows():
        existing_sz = abs(row["startPosition"])
        total_sz = row["sz"]
        new_sz = total_sz - existing_sz
        price = row["px"]
        total_fee = row["fee"]

        # Fee split proportional to size
        if total_sz > 0:
            close_fee = total_fee * (existing_sz / total_sz)
            open_fee = total_fee * (new_sz / total_sz)
        else:
            close_fee = 0.0
            open_fee = total_fee

        is_long_to_short = row["dir"] == "Long > Short"

        # Row 1: close
        if existing_sz > 1e-9:
            close_row = row.copy()
            close_row["sz"] = existing_sz
            close_row["fee"] = close_fee
            close_row["dir"] = "Close Long" if is_long_to_short else "Close Short"
            close_row["ntl"] = price * existing_sz
            expanded.append(close_row)

        # Row 2: open
        if new_sz > 1e-9:
            open_row = row.copy()
            open_row["sz"] = new_sz
            open_row["fee"] = open_fee
            open_row["dir"] = "Open Short" if is_long_to_short else "Open Long"
            open_row["ntl"] = price * new_sz
            expanded.append(open_row)

    if not expanded:
        return non_flip

    flip_expanded = pd.DataFrame(expanded)
    return pd.concat([non_flip, flip_expanded], ignore_index=True)


# ── Main parser ────────────────────────────────────────────────────────────────

def load_fills(filepath: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads a Hyperliquid trade export and splits it into perp and spot DataFrames.

    Returns:
        perp_trades (DataFrame): perpetual futures rows, sorted oldest-first
        spot_trades (DataFrame): spot trade rows, sorted oldest-first

    Columns added (present in both output DataFrames):
        time_dt     — UTC datetime
        ntl         — notional value in USD (px * sz)
        is_open     — True for opens and buys
        is_long     — True for long-side events
        is_liquidation — True for involuntary liquidation closes
        is_spot     — True for spot trades
        is_dust     — True for Spot Dust Conversion rows (very small spot sales)
    """
    df = pd.read_csv(filepath, low_memory=False)
    fmt = _detect_format(df)

    if fmt == "old":
        df = _normalize_old_format(df)
    else:
        df = _normalize_new_format(df)

    # Expand flip orders before classification
    df = _expand_flips(df)

    # Sort chronologically (FIFO requires oldest first)
    df = df.sort_values("time_dt").reset_index(drop=True)

    # Classify each row
    LIQUIDATION_DIRS = {
        "Market Order Liquidation: Close Long",
        "Market Order Liquidation: Close Short",
        "Liquidated Cross Long",
        "Liquidated Cross Short",
        "Liquidated Long",
        "Liquidated Short",
    }
    OPEN_DIRS = {"Open Long", "Open Short", "Buy"}
    LONG_DIRS = {
        "Open Long", "Close Long", "Buy",
        "Market Order Liquidation: Close Long",
        "Liquidated Cross Long",
        "Liquidated Long",
    }
    SPOT_DIRS = {"Buy", "Sell", "Spot Dust Conversion"}

    df["is_liquidation"] = df["dir"].isin(LIQUIDATION_DIRS)
    df["is_open"] = df["dir"].isin(OPEN_DIRS)
    df["is_long"] = df["dir"].isin(LONG_DIRS)
    df["is_dust"] = df["dir"] == "Spot Dust Conversion"

    # Spot: '@' prefix coins OR Buy/Sell/Dust dirs
    df["is_spot"] = df["coin"].str.startswith("@") | df["dir"].isin(SPOT_DIRS)

    # Apply readable name mapping for @ tokens
    df["coin"] = df["coin"].map(lambda c: SPOT_TOKEN_NAMES.get(c, c))

    perp_trades = df[~df["is_spot"]].copy().reset_index(drop=True)
    spot_trades = df[df["is_spot"]].copy().reset_index(drop=True)

    return perp_trades, spot_trades


def _normalize_old_format(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes the old Hyperliquid manual export format."""
    expected = {"time", "coin", "dir", "px", "sz", "ntl", "fee", "closedPnl"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in old-format CSV: {missing}")

    df = df.copy()
    df["time_dt"] = df["time"].apply(_parse_old_timestamp)
    # ntl already present
    return df


def _normalize_new_format(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes the new Hyperliquid API full-export format."""
    expected = {"time", "coin", "dir", "px", "sz", "fee", "startPosition", "closedPnl"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in new-format CSV: {missing}")

    df = df.copy()
    df["time_dt"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    # ntl not present in new format — compute it
    df["ntl"] = df["px"] * df["sz"]
    return df


# ── Summary helper ─────────────────────────────────────────────────────────────

def summarize_fills(perp_trades: pd.DataFrame, spot_trades: pd.DataFrame) -> None:
    """Prints a plain-English summary. Useful for sanity-checking after load."""
    print("=== Fill Parser Summary ===")
    print(f"Perp trades:  {len(perp_trades)} rows")
    print(f"Spot trades:  {len(spot_trades)} rows")
    print(f"Total rows:   {len(perp_trades) + len(spot_trades)}")

    if len(perp_trades) > 0:
        print(f"\nPerp coins:      {sorted(perp_trades['coin'].unique())}")
        print(f"Perp dir values: {sorted(perp_trades['dir'].unique())}")
        liq_count = perp_trades["is_liquidation"].sum()
        print(f"Liquidations:    {liq_count}")
        print(f"Date range:      {perp_trades['time_dt'].min()} to {perp_trades['time_dt'].max()}")

    if len(spot_trades) > 0:
        print(f"\nSpot coins:      {sorted(spot_trades['coin'].unique())}")
        print(f"Spot dir values: {sorted(spot_trades['dir'].unique())}")
        dust_count = spot_trades["is_dust"].sum()
        if dust_count > 0:
            print(f"Dust conversions: {dust_count} (small spot disposals)")

    known_dirs = {
        "Open Long", "Close Long", "Open Short", "Close Short",
        "Buy", "Sell", "Spot Dust Conversion",
        "Market Order Liquidation: Close Long",
        "Market Order Liquidation: Close Short",
        "Liquidated Cross Long", "Liquidated Cross Short",
        "Liquidated Long", "Liquidated Short",
    }
    all_dirs = set(perp_trades["dir"].unique()) | set(spot_trades["dir"].unique())
    unexpected = all_dirs - known_dirs
    if unexpected:
        print(f"\nWARNING: Unexpected dir values (review manually): {unexpected}")


# ── Run directly for a quick smoke test ───────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    data_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample", "trade_history.csv"
    )

    if len(sys.argv) > 1:
        data_path = sys.argv[1]

    print(f"Loading: {data_path}\n")
    perp, spot = load_fills(data_path)
    summarize_fills(perp, spot)

    print("\n--- First 3 perp rows ---")
    print(perp[["time_dt", "coin", "dir", "px", "sz", "ntl", "fee", "is_liquidation"]].head(3).to_string())

    if len(spot) > 0:
        print("\n--- First 3 spot rows ---")
        print(spot[["time_dt", "coin", "dir", "px", "sz", "ntl", "fee"]].head(3).to_string())
