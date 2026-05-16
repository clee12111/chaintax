"""
config.py — ChainTax per-client configuration

Central place for:
  - CLIENT_CONFIG: per-client pipeline overrides
  - Adding new clients

To add a new client:
  1. Add an entry to CLIENT_CONFIG below
  2. Ingest their data:
       python -m src.ingestion.ingest_hyperliquid <client> trades.csv funding.csv
  3. Run the pipeline:
       python -m src.main <client> --full
"""

from datetime import datetime, timezone

# ── Per-client pipeline overrides ─────────────────────────────────────────────
#
# manually_flagged_closes: list of (coin, utc_datetime) for liquidation events
# that the Hyperliquid API labeled as plain 'Close Long'/'Close Short' rather
# than a liquidation dir. Add entries when discovered during review.

CLIENT_CONFIG: dict[str, dict] = {
    "whale": {
        # wallet: 0x4ec8b0e3f3e8f0a6e5d9a80f9c5e8d7f6a9b0c1d
        "manually_flagged_closes": [],  # ETH cross-long already labeled in API export
    },
    "wynn": {
        # wallet: 0x5078C2fBeA2b2aD61bc840Bc023E35Fce56BeDb6
        "manually_flagged_closes": [],
    },
    "scalper": {
        "manually_flagged_closes": [],
    },
}
