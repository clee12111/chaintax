"""
whale_parser.py

Reads the whale wallet on-chain export (whale_trade.csv) and returns
clean DataFrames separated by event class.

CSV columns:
    class, hash, time, time_iso, token, type, amount, from, to,
    px, fee, USDAmount, priority

The whale CSV is structurally different from the standard API-export CSVs:
  - 'time' is a Unix millisecond timestamp (not a formatted string)
  - Many numeric fields contain '-' when data is not applicable
  - 'class' drives what each row means, not 'dir'

Confirmed classes in this file:
    PERP        - perpetual futures fills (treat like trade fills)
    LIQUIDATION - explicit liquidation events (Oct 10 ETH-USD confirmed)
    SPOT        - spot trades
    TRANSFER    - internal wallet transfers (not tax events)
    DEPOSIT     - deposits into the account
    WITHDRAW    - withdrawals
    SEND        - sends to external addresses
    VAULT       - vault interactions
    REWARDS     - reward payments

IMPORTANT: There is NO funding CSV for the whale wallet.
Treat PERP events as trade fills. LIQUIDATION class = liquidation, no inference needed.
"""

import pandas as pd
from dataclasses import dataclass
from datetime import datetime


# ── Oct 10 cascade window (hardcoded per spec) ────────────────────────────────
# Any liquidation between these times gets tagged OCTOBER_10_CASCADE
# regardless of multi-coin criteria (done in liquidation_classifier, flagged here)
OCT10_START = pd.Timestamp("2025-10-10 08:00:00", tz="UTC")
OCT10_END   = pd.Timestamp("2025-10-10 23:59:59", tz="UTC")


# ── Data structure ─────────────────────────────────────────────────────────────

@dataclass
class WhaleLiquidation:
    """
    Represents a confirmed on-chain liquidation event from the whale wallet.
    Both conservative (capital loss) and moderate (ordinary loss) amounts
    are calculated downstream in liquidation_classifier.py.
    """
    tx_hash: str
    time: datetime
    token: str          # e.g. 'ETH-USD' (perp) or 'ETH' (spot)
    amount: float       # negative = sold/liquidated
    px: float           # fill/liquidation price (actual execution price)
    usd_amount: float   # notional USD value (negative = proceeds paid out)
    is_oct10_cascade: bool


# ── Numeric cleaning ───────────────────────────────────────────────────────────

def to_numeric_safe(series: pd.Series) -> pd.Series:
    """
    Converts a column to float, turning '-' and blank values into NaN.
    The whale CSV uses '-' as a placeholder when a field doesn't apply.
    """
    return pd.to_numeric(series.replace("-", pd.NA), errors="coerce")


# ── Main parser ────────────────────────────────────────────────────────────────

def load_whale(filepath: str) -> dict[str, pd.DataFrame]:
    """
    Loads whale_trade.csv and returns a dict of DataFrames keyed by event class.

    The dict always contains these keys (DataFrames may be empty):
        'perp'        - PERP class rows
        'liquidation' - LIQUIDATION class rows
        'spot'        - SPOT class rows
        'transfer'    - TRANSFER class rows
        'deposit'     - DEPOSIT class rows
        'withdraw'    - WITHDRAW class rows
        'send'        - SEND class rows
        'vault'       - VAULT class rows
        'rewards'     - REWARDS class rows
        'all'         - full DataFrame with all rows

    All DataFrames include:
        'time_dt'           - parsed UTC datetime
        'px_num'            - px as float (NaN if '-')
        'usd_amount_num'    - USDAmount as float (NaN if '-')
        'amount_num'        - amount as float (NaN if '-')
    """
    df = pd.read_csv(filepath)

    # Validate expected columns
    expected = {"class", "hash", "time", "time_iso", "token", "type",
                "amount", "from", "to", "px", "fee", "USDAmount", "priority"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in whale CSV: {missing}")

    # Parse Unix millisecond timestamps to UTC datetime
    df["time_dt"] = pd.to_datetime(df["time"], unit="ms", utc=True)

    # Clean numeric columns that may contain '-'
    df["px_num"]           = to_numeric_safe(df["px"])
    df["usd_amount_num"]   = to_numeric_safe(df["USDAmount"])
    df["amount_num"]       = to_numeric_safe(df["amount"])

    # Sort oldest-first
    df = df.sort_values("time_dt").reset_index(drop=True)

    # Split into sub-DataFrames by class (lowercase keys for convenience)
    result = {"all": df}
    for class_name in ["PERP", "LIQUIDATION", "SPOT", "TRANSFER",
                       "DEPOSIT", "WITHDRAW", "SEND", "VAULT", "REWARDS"]:
        key = class_name.lower()
        result[key] = df[df["class"] == class_name].copy().reset_index(drop=True)

    return result


def get_liquidations(whale_data: dict) -> list[WhaleLiquidation]:
    """
    Extracts LIQUIDATION rows that have valid price data and converts them
    to WhaleLiquidation dataclasses.

    Skips rows where px is '-' (no fill price available — these are likely
    internal accounting entries, not actual position liquidations).

    Tags each liquidation with is_oct10_cascade if it falls in the Oct 10 window.
    """
    liq_df = whale_data["liquidation"]

    liquidations = []
    for _, row in liq_df.iterrows():
        # Skip rows with no fill price — not actionable liquidation data
        if pd.isna(row["px_num"]):
            continue

        is_oct10 = OCT10_START <= row["time_dt"] <= OCT10_END

        liquidations.append(WhaleLiquidation(
            tx_hash=row["hash"],
            time=row["time_dt"],
            token=row["token"],
            amount=row["amount_num"],
            px=row["px_num"],
            usd_amount=row["usd_amount_num"],
            is_oct10_cascade=is_oct10,
        ))

    return liquidations


# ── Summary helper ─────────────────────────────────────────────────────────────

def summarize_whale(whale_data: dict) -> None:
    """
    Prints a plain-English breakdown of what's in the whale wallet export.
    """
    df = whale_data["all"]
    print("=== Whale Parser Summary ===")
    print(f"Total rows: {len(df)}")
    print(f"Date range: {df['time_dt'].min()} to {df['time_dt'].max()}")

    print("\nBy class:")
    class_counts = df["class"].value_counts()
    for cls, count in class_counts.items():
        print(f"  {cls:<15} {count:>5} rows")

    # Show liquidation detail
    liqs = get_liquidations(whale_data)
    print(f"\nActionable LIQUIDATION events (have fill price): {len(liqs)}")
    for liq in liqs:
        cascade_tag = " [OCTOBER_10_CASCADE]" if liq.is_oct10_cascade else ""
        print(f"  {liq.time}  {liq.token:<10}"
              f"  amount={liq.amount:>12.4f}"
              f"  px=${liq.px:>12.2f}"
              f"  USD={liq.usd_amount:>15.2f}"
              f"{cascade_tag}")

    # Show PERP trading summary
    perp_df = whale_data["perp"]
    if len(perp_df) > 0:
        print(f"\nPERP fills: {len(perp_df)} rows")
        print(f"  Tokens: {sorted(perp_df['token'].unique())}")
        perp_usd = perp_df["usd_amount_num"].abs().sum()
        print(f"  Total notional (abs): ${perp_usd:,.2f}")

    # Show SPOT detail
    spot_df = whale_data["spot"]
    if len(spot_df) > 0:
        print(f"\nSPOT fills: {len(spot_df)} rows")
        for _, row in spot_df.iterrows():
            print(f"  {row['time_dt']}  {row['token']}  {row['type']}"
                  f"  amount={row['amount_num']}  USD={row['usd_amount_num']}")


# ── Run directly for a quick smoke test ───────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    data_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "whale", "whale_trade.csv"
    )

    if len(sys.argv) > 1:
        data_path = sys.argv[1]

    print(f"Loading: {data_path}\n")
    whale_data = load_whale(data_path)
    summarize_whale(whale_data)

    print("\n--- First 3 PERP rows ---")
    perp = whale_data["perp"]
    print(perp[["time_dt", "token", "type", "amount_num", "px_num", "usd_amount_num"]].head(3).to_string())

    print("\n--- All LIQUIDATION rows ---")
    liq = whale_data["liquidation"]
    print(liq[["time_dt", "token", "type", "amount_num", "px_num", "usd_amount_num"]].to_string())
