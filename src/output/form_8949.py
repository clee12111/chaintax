"""
form_8949.py

Generates a Form 8949 compatible CSV for import into CCH Axcess or Lacerte.

What goes here:
  - ALL realized spot gains/losses (known basis)
  - Perp futures realized gains/losses (FIFO, known basis)

What does NOT go here (goes to flagged_report.py instead):
  - Liquidations (contested position — partner must elect treatment first)
  - Unknown basis disposals (need prior-year carryover before filing)

CCH Axcess / Lacerte import schema:
  description      — asset name + lot ID (e.g. "TRUMP (Lot abc12345)")
  date_acquired    — MM/DD/YYYY
  date_sold        — MM/DD/YYYY
  proceeds         — sale proceeds in USD
  basis            — cost basis in USD
  adjustment_code  — blank or "B" (basis not reported to IRS — standard for crypto)
  gain_loss        — proceeds - basis
  term             — SHORT (Box A/B) or LONG (Box D/E)
  lot_id           — internal reference
  method           — FIFO
  notes            — any relevant flags (unknown basis, dust, etc.)

Usage:
    python -m src.output.form_8949
    (reads data/ files, writes output/form_8949_YYYY.csv)
"""

from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion.fill_parser import load_fills
from src.ingestion.funding_parser import load_funding
from src.ledger.lot_ledger import LotLedger, Lot, CloseEvent
from src.classification.spot_classifier import SpotClassifier, SpotGainLoss
from src.classification.funding_classifier import FundingClassifier

OUTPUT_DIR = Path("output")
TAX_YEAR = 2025

# Basis not reported to IRS — standard for crypto exchanges pre-1099-DA
DEFAULT_ADJUSTMENT_CODE = "B"


def _fmt_date(dt: datetime) -> str:
    """MM/DD/YYYY format for CCH Axcess."""
    return dt.strftime("%m/%d/%Y")


def _perp_rows(
    perp_ledger: LotLedger,
    funding: pd.DataFrame,
    tax_year: int,
    funding_treatment: str = "moderate",
) -> list[dict]:
    """
    Generates Form 8949 rows for perp futures realized G/L.

    funding_treatment:
      'conservative' — no basis adj; funding handled as §163(d) deduction separately
      'moderate'     — lump-sum net per coin applied to lot basis (§163(d) character)
      'aggressive'   — per-event 100% basis adj under §165(c)(2); no NII cap

    Excludes liquidation close events (those go to the flagged report, not 8949,
    until the partner selects the treatment).
    """
    rows = []

    for lot in perp_ledger.get_all_lots():
        for ce in lot.close_events:
            if ce.close_time.year != tax_year:
                continue
            if ce.is_liquidation:
                continue  # liquidations go to flagged report first

            holding_days = (ce.close_time - lot.open_time).days
            term = "LONG" if holding_days >= 365 else "SHORT"

            # Under moderate/aggressive treatment, apply funding adjustment to basis.
            # Both embed funding into the lot basis rather than taking a separate deduction.
            # Conservative leaves basis unadjusted (funding is a separate §163(d) deduction).
            if funding_treatment in ("moderate", "aggressive") and lot.funding_adj != 0.0:
                # Proportional share of funding_adj for this close event
                if lot.open_sz > 0:
                    frac = ce.close_sz / lot.open_sz
                else:
                    frac = 0.0
                adj_basis = ce.allocated_basis + (lot.funding_adj * frac)
                gain_loss = ce.proceeds - adj_basis
                notes = f"{funding_treatment.capitalize()} treatment: funding adj ${adj_basis - ce.allocated_basis:,.2f} applied to basis"
            else:
                adj_basis = ce.allocated_basis
                gain_loss = ce.realized_gain_loss
                notes = ""

            rows.append({
                "description":      f"{lot.coin} Perp (Lot {lot.lot_id[:8]})",
                "date_acquired":    _fmt_date(lot.open_time),
                "date_sold":        _fmt_date(ce.close_time),
                "proceeds":         round(ce.proceeds, 2),
                "basis":            round(adj_basis, 2),
                "adjustment_code":  DEFAULT_ADJUSTMENT_CODE,
                "gain_loss":        round(gain_loss, 2),
                "term":             term,
                "lot_id":           lot.lot_id[:8],
                "method":           "FIFO",
                "notes":            notes,
            })

    return rows


def _spot_rows(
    spot_ledger: LotLedger,
    spot: pd.DataFrame,
    tax_year: int,
) -> list[dict]:
    """
    Generates Form 8949 rows for spot capital gains/losses.
    Excludes events with unknown basis (those go to flagged report).
    """
    classifier = SpotClassifier(spot_ledger, spot, tax_year=tax_year)
    result = classifier.classify()

    rows = []
    for event in result.events:
        if not event.basis_known:
            continue  # unknown basis goes to flagged report

        notes_parts = []
        if event.is_dust:
            notes_parts.append("Spot Dust Conversion")
        notes_parts.append("§1091 wash sale does not apply to crypto")

        rows.append({
            "description":      f"{event.coin} Spot (Lot {event.lot_id[:8]})",
            "date_acquired":    _fmt_date(event.open_time),
            "date_sold":        _fmt_date(event.close_time),
            "proceeds":         round(event.proceeds, 2),
            "basis":            round(event.allocated_basis, 2),
            "adjustment_code":  DEFAULT_ADJUSTMENT_CODE,
            "gain_loss":        round(event.realized_gain_loss, 2),
            "term":             event.term.replace("_TERM", ""),  # SHORT / LONG
            "lot_id":           event.lot_id[:8],
            "method":           "FIFO",
            "notes":            "; ".join(notes_parts),
        })

    return rows


def build_form_8949(
    trades_path: str,
    funding_path: str,
    tax_year: int = TAX_YEAR,
    funding_treatment: str = "moderate",
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Runs the full pipeline and writes the Form 8949 CSV.

    funding_treatment:
      'moderate'      — funding adjusts lot basis (recommended for HNW clients)
      'conservative'  — funding treated as separate §163(d) expense, not in basis

    Returns the report DataFrame (also written to output/).
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ── Load and process ──────────────────────────────────────────────────────
    print(f"Loading fills: {trades_path}")
    perp, spot = load_fills(trades_path)

    print("Processing perp lot ledger...")
    perp_ledger = LotLedger()
    perp_ledger.process_fills(perp)

    print("Processing spot lot ledger...")
    spot_ledger = LotLedger()
    spot_ledger.process_fills(spot, source="SPOT")

    # Apply moderate funding adjustments to lot basis if requested
    if funding_treatment == "moderate":
        print(f"Loading funding: {funding_path}")
        funding = load_funding(funding_path)
        fc = FundingClassifier(
            perp_ledger, funding, tax_year=tax_year, apply_moderate_adjustments=True
        )
        fc.classify()  # side effect: populates lot.funding_adj on the ledger
    else:
        funding = pd.DataFrame()

    # ── Build rows ────────────────────────────────────────────────────────────
    print("Building perp rows...")
    perp_rows = _perp_rows(perp_ledger, funding, tax_year, funding_treatment)

    print("Building spot rows...")
    spot_rows = _spot_rows(spot_ledger, spot, tax_year)

    all_rows = perp_rows + spot_rows
    if not all_rows:
        print("No reportable events for tax year.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    # Sort by date_sold for clean import
    df["_sort"] = pd.to_datetime(df["date_sold"], format="%m/%d/%Y")
    df = df.sort_values(["term", "_sort"]).drop(columns=["_sort"]).reset_index(drop=True)

    # Write output
    if output_path is None:
        output_path = str(OUTPUT_DIR / f"form_8949_{tax_year}.csv")
    df.to_csv(output_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    short = df[df["term"] == "SHORT"]
    long_ = df[df["term"] == "LONG"]
    perp_df = df[df["description"].str.contains("Perp")]
    spot_df = df[df["description"].str.contains("Spot")]

    print(f"\n{'='*55}")
    print(f"FORM 8949 — Tax Year {tax_year}")
    print(f"{'='*55}")
    print(f"Total rows:          {len(df):,}")
    print(f"  Perp rows:         {len(perp_df):,}")
    print(f"  Spot rows:         {len(spot_df):,}")
    print(f"\nShort-term (Box B):  {len(short):,} transactions")
    print(f"  Net G/L:           ${short['gain_loss'].sum():>14,.2f}")
    print(f"\nLong-term (Box E):   {len(long_):,} transactions")
    print(f"  Net G/L:           ${long_['gain_loss'].sum():>14,.2f}")
    print(f"\nTotal G/L:           ${df['gain_loss'].sum():>14,.2f}")
    print(f"\nFunding treatment:   {funding_treatment.upper()}")
    if funding_treatment == "moderate":
        adj_rows = df[df["notes"].str.contains("funding adj", na=False)]
        print(f"  Lots with funding adj: {len(adj_rows):,}")
    print(f"\nForm saved: {output_path}")

    return df


# ── Run directly ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    trades = "data/hyperliquid_trades_full.csv"
    funding = "data/hyperliquid_funding_full.csv"

    if len(sys.argv) > 2:
        trades = sys.argv[1]
        funding = sys.argv[2]

    # Default: moderate treatment (recommended for HNW clients)
    # Pass 'conservative' as 3rd arg to switch
    treatment = sys.argv[3] if len(sys.argv) > 3 else "moderate"

    build_form_8949(trades, funding, tax_year=TAX_YEAR, funding_treatment=treatment)
