# src/ingestion/ingest_hyperliquid.py
# Reads raw API files from data/, runs them through the ChainTax parsers,
# and saves clean processed CSVs to data/processed/{client}/.
#
# Each client gets their own subdirectory so whale data never overwrites trader's.
#
# Input  (default filenames, or pass custom paths as positional args):
#   data/hyperliquid_trades_full.csv
#   data/hyperliquid_funding_full.csv
#
# Output:
#   data/processed/{client}/perp_fills.csv
#   data/processed/{client}/spot_fills.csv
#   data/processed/{client}/funding.csv
#
# Run:
#   python -m src.ingestion.ingest_hyperliquid trader
#   python -m src.ingestion.ingest_hyperliquid whale
#   python -m src.ingestion.ingest_hyperliquid scalper path/to/trades.csv path/to/funding.csv

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion.fill_parser import load_fills
from src.ingestion.funding_parser import load_funding

DATA_DIR = Path("data")

PERP_COLS    = ["time_dt", "coin", "dir", "px", "sz", "ntl", "fee",
                "is_open", "is_long", "is_liquidation", "closedPnl"]
SPOT_COLS    = ["time_dt", "coin", "dir", "px", "sz", "ntl", "fee",
                "is_open", "is_dust"]
FUNDING_COLS = ["time_dt", "coin", "payment", "rate", "sz", "side",
                "is_paid", "is_received"]


def ingest(client: str, trades_csv: str | None = None, funding_csv: str | None = None) -> None:
    """
    Runs ingestion for the given client label.
    Saves processed files to data/processed/{client}/.

    trades_csv  — path to raw trades CSV (default: data/hyperliquid_trades_full.csv)
    funding_csv — path to raw funding CSV (default: data/hyperliquid_funding_full.csv)
    """
    out_dir = DATA_DIR / "processed" / client
    out_dir.mkdir(parents=True, exist_ok=True)

    trades_in  = Path(trades_csv)  if trades_csv  else DATA_DIR / "hyperliquid_trades_full.csv"
    funding_in = Path(funding_csv) if funding_csv else DATA_DIR / "hyperliquid_funding_full.csv"

    if not trades_in.exists():
        print(f"ERROR: {trades_in} not found. Run fetch_hyperliquid.py first.")
        sys.exit(1)

    # ── Trades ────────────────────────────────────────────────────────────────
    print(f"Loading trades from {trades_in}...")
    perp, spot = load_fills(str(trades_in))

    perp[[c for c in PERP_COLS if c in perp.columns]].to_csv(out_dir / "perp_fills.csv", index=False)
    spot[[c for c in SPOT_COLS if c in spot.columns]].to_csv(out_dir / "spot_fills.csv", index=False)

    # ── Funding ───────────────────────────────────────────────────────────────
    if not funding_in.exists():
        print(f"WARNING: {funding_in} not found — no funding data.")
        funding = pd.DataFrame()
    else:
        print(f"Loading funding from {funding_in}...")
        funding = load_funding(str(funding_in))
        funding[[c for c in FUNDING_COLS if c in funding.columns]].to_csv(
            out_dir / "funding.csv", index=False
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"INGESTION SUMMARY — client: {client}")
    print(f"{'='*50}")
    print(f"Perp trades:     {len(perp):>6,} rows  ->  {out_dir}/perp_fills.csv")
    print(f"Spot trades:     {len(spot):>6,} rows  ->  {out_dir}/spot_fills.csv")
    print(f"Funding events:  {len(funding):>6,} rows  ->  {out_dir}/funding.csv")

    if len(perp) > 0:
        liq_count = int(perp["is_liquidation"].sum())
        print(f"\nPerp coins: {sorted(perp['coin'].unique().tolist())}")
        if liq_count:
            print(f"Liquidation flags: {liq_count}")
        print(f"Date range: {str(perp['time_dt'].min())[:10]} to {str(perp['time_dt'].max())[:10]}")

    if len(spot) > 0:
        print(f"Spot coins: {sorted(spot['coin'].unique().tolist())}")

    if len(funding) > 0:
        net = funding["payment"].sum()
        paid = funding[funding["is_paid"]]["payment"].sum()
        recv = funding[funding["is_received"]]["payment"].sum()
        print(f"\nFunding net: ${net:,.2f}  (paid: ${paid:,.2f} / received: ${recv:,.2f})")
        flagged = funding.groupby("coin")["payment"].sum()
        flagged_coins = sorted(flagged[flagged.abs() > 500].index.tolist())
        if flagged_coins:
            print(f"Funding flagged (>$500): {flagged_coins}")

    print(f"\nDone. Next: python -m src.main {client}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.ingestion.ingest_hyperliquid <client> [trades.csv] [funding.csv]")
        print("  client: short label for this wallet, e.g. 'trader', 'whale', 'scalper'")
        print("  trades.csv  (optional): path to raw trades CSV")
        print("  funding.csv (optional): path to raw funding CSV")
        print("")
        print("  Examples:")
        print("    python -m src.ingestion.ingest_hyperliquid trader")
        print("    python -m src.ingestion.ingest_hyperliquid scalper data/scalper_trades.csv data/scalper_funding.csv")
        sys.exit(1)
    trades_csv  = sys.argv[2] if len(sys.argv) > 2 else None
    funding_csv = sys.argv[3] if len(sys.argv) > 3 else None
    ingest(sys.argv[1], trades_csv, funding_csv)


if __name__ == "__main__":
    main()
