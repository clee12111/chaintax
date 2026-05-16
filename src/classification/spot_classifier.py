"""
spot_classifier.py

Classifies spot trade realized gains and losses.

Spot trades are settled law. No contested positions.
  - Capital gain/loss under §1001
  - Short-term: held < 365 days → ordinary income rates
  - Long-term: held >= 365 days → preferential capital gains rates
  - Wash sale (§1091) does NOT apply to crypto (pre-2026 CARES Act carryover position)
  - FIFO default (SpecID available via specid_engine.py — P2 build)
  - Dust conversions (Spot Dust Conversion dir): treated as taxable sales

For Hyperliquid spot tokens named @{id} (e.g. @107, @188):
  Readable names can be added to SPOT_TOKEN_NAMES in fill_parser.py.
  Until mapped, the @{id} token ID is used in all output.

Usage:
    from src.ingestion.fill_parser import load_fills
    from src.ledger.lot_ledger import LotLedger
    from src.classification.spot_classifier import SpotClassifier

    perp, spot = load_fills("data/sample/trade_history.csv")
    spot_ledger = LotLedger()
    spot_ledger.process_fills(spot, source="SPOT")

    classifier = SpotClassifier(spot_ledger, spot, tax_year=2025)
    result = classifier.classify()
    classifier.print_summary(result)
"""

from __future__ import annotations

import uuid
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.ledger.lot_ledger import LotLedger, CloseEvent, Lot


# ── Result structures ──────────────────────────────────────────────────────────

@dataclass
class SpotGainLoss:
    """
    Realized gain/loss for a single spot close event.

    term: 'SHORT_TERM' or 'LONG_TERM' based on holding period.
    is_dust: True if this is a Spot Dust Conversion (very small sale).
    wash_sale_note: Always False for crypto — noted but no adjustment made.
    """
    result_id: str
    coin: str
    close_time: datetime
    open_time: datetime
    holding_days: int
    term: str                   # 'SHORT_TERM' or 'LONG_TERM'
    close_px: float
    close_sz: float
    proceeds: float             # close_px * close_sz - fees
    allocated_basis: float
    realized_gain_loss: float   # proceeds - allocated_basis
    fees_on_close: float
    lot_id: str
    is_dust: bool = False
    wash_sale_note: str = "§1091 wash sale rules do not apply to crypto (pre-2026 statutory position)"
    basis_known: bool = True    # False if lot had no matching open (carryover basis unknown)


@dataclass
class SpotCoinSummary:
    """Aggregated gain/loss for one coin in the tax year."""
    coin: str
    tax_year: int
    short_term_gain_loss: float
    long_term_gain_loss: float
    total_gain_loss: float
    event_count: int
    unknown_basis_count: int = 0  # events where basis was unknown


@dataclass
class SpotClassification:
    """Container for all spot gain/loss results."""
    tax_year: int
    events: list[SpotGainLoss] = field(default_factory=list)
    coin_summaries: list[SpotCoinSummary] = field(default_factory=list)
    total_short_term: float = 0.0
    total_long_term: float = 0.0
    total_gain_loss: float = 0.0
    unknown_basis_events: int = 0


# ── Classifier ─────────────────────────────────────────────────────────────────

class SpotClassifier:
    """
    Classifies spot trade realized gains and losses from a SPOT LotLedger.

    The spot LotLedger should be populated by calling:
        ledger.process_fills(spot_fills, source="SPOT")

    Warnings in the ledger (closes with no matching open) are flagged as
    basis_known=False in the output — partner must provide prior-year carryover.
    """

    def __init__(
        self,
        ledger: LotLedger,
        spot_fills: pd.DataFrame,
        tax_year: int = 2025,
    ):
        self.ledger = ledger
        self.spot_fills = spot_fills
        self.tax_year = tax_year

        # Build set of row indices for dust conversions
        if "is_dust" in spot_fills.columns:
            self._dust_indices = set(spot_fills[spot_fills["is_dust"]].index.tolist())
        else:
            self._dust_indices = set()

        # Build set of warning timestamps (closes with no open = unknown basis)
        self._unknown_basis_times: set[str] = set()
        for warning in ledger.warnings:
            # Extract time string from warning message for matching
            # Warning format: "Close at {close_time} for {coin}..."
            self._unknown_basis_times.add(warning)

    def classify(self) -> SpotClassification:
        """
        Classifies all spot close events in the tax year.

        Returns a SpotClassification with one SpotGainLoss per close event.
        """
        classification = SpotClassification(tax_year=self.tax_year)

        for lot in self.ledger.get_all_lots():
            for ce in lot.close_events:
                if ce.close_time.year != self.tax_year:
                    continue

                event = self._classify_one(lot, ce)
                classification.events.append(event)

        # Sort by close date
        classification.events.sort(key=lambda e: e.close_time)

        # Aggregate by coin
        classification.coin_summaries = self._build_coin_summaries(classification.events)

        # Totals
        classification.total_short_term = sum(
            e.realized_gain_loss for e in classification.events
            if e.term == "SHORT_TERM"
        )
        classification.total_long_term = sum(
            e.realized_gain_loss for e in classification.events
            if e.term == "LONG_TERM"
        )
        classification.total_gain_loss = (
            classification.total_short_term + classification.total_long_term
        )
        classification.unknown_basis_events = sum(
            1 for e in classification.events if not e.basis_known
        )
        # Also count sells that had no matching open at all (ledger warning, never classified)
        unmatched_sells = sum(
            1 for w in self.ledger.warnings
            if "no open lots found" in w or "sz unmatched" in w
        )
        classification.unknown_basis_events += unmatched_sells

        return classification

    def _classify_one(self, lot: Lot, ce: CloseEvent) -> SpotGainLoss:
        """Classifies a single spot close event."""
        holding_days = (ce.close_time - lot.open_time).days
        term = "LONG_TERM" if holding_days >= 365 else "SHORT_TERM"
        is_dust = ce.source_row_index in self._dust_indices

        # Check if basis is known (i.e. the lot had a valid open)
        # Lots created from a close-without-open have cost_basis == 0 and fees_paid == 0
        basis_known = lot.cost_basis > 0 or lot.fees_paid > 0

        return SpotGainLoss(
            result_id=str(uuid.uuid4()),
            coin=lot.coin,
            close_time=ce.close_time,
            open_time=lot.open_time,
            holding_days=holding_days,
            term=term,
            close_px=ce.close_px,
            close_sz=ce.close_sz,
            proceeds=ce.proceeds,
            allocated_basis=ce.allocated_basis,
            realized_gain_loss=ce.realized_gain_loss,
            fees_on_close=ce.fees_on_close,
            lot_id=lot.lot_id,
            is_dust=is_dust,
            basis_known=basis_known,
        )

    def _build_coin_summaries(
        self, events: list[SpotGainLoss]
    ) -> list[SpotCoinSummary]:
        """Aggregates events into per-coin summaries."""
        from collections import defaultdict
        coin_data: dict[str, list[SpotGainLoss]] = defaultdict(list)
        for e in events:
            coin_data[e.coin].append(e)

        summaries = []
        for coin, coin_events in sorted(coin_data.items()):
            short_term = sum(
                e.realized_gain_loss for e in coin_events if e.term == "SHORT_TERM"
            )
            long_term = sum(
                e.realized_gain_loss for e in coin_events if e.term == "LONG_TERM"
            )
            unknown = sum(1 for e in coin_events if not e.basis_known)

            summaries.append(SpotCoinSummary(
                coin=coin,
                tax_year=self.tax_year,
                short_term_gain_loss=short_term,
                long_term_gain_loss=long_term,
                total_gain_loss=short_term + long_term,
                event_count=len(coin_events),
                unknown_basis_count=unknown,
            ))

        return summaries

    def print_summary(self, classification: SpotClassification | None = None) -> None:
        """Prints a human-readable summary."""
        if classification is None:
            classification = self.classify()

        print(f"=== Spot Classifier — Tax Year {classification.tax_year} ===")
        print(f"Total close events: {len(classification.events)}")
        print(f"Unknown basis:      {classification.unknown_basis_events} events (need prior-year carryover)")
        print(f"\nTotal short-term G/L:  ${classification.total_short_term:>12,.2f}")
        print(f"Total long-term G/L:   ${classification.total_long_term:>12,.2f}")
        print(f"Net G/L:               ${classification.total_gain_loss:>12,.2f}")

        print("\nBy coin:")
        for cs in classification.coin_summaries:
            unknown_note = f"  [!] {cs.unknown_basis_count} events with unknown basis" if cs.unknown_basis_count else ""
            print(f"  {cs.coin:<12}  ST: ${cs.short_term_gain_loss:>10,.2f}  "
                  f"LT: ${cs.long_term_gain_loss:>10,.2f}  "
                  f"Net: ${cs.total_gain_loss:>10,.2f}  "
                  f"({cs.event_count} events){unknown_note}")

        if classification.unknown_basis_events > 0:
            print(f"\nWARNING: {classification.unknown_basis_events} events have no matching open lot.")
            print("  These positions were opened before the CSV export window.")
            print("  Prior-year carryover basis required from the client or Hyperliquid support.")


# ── Run directly for smoke test ────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.ingestion.fill_parser import load_fills
    from src.ledger.lot_ledger import LotLedger

    trades_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample", "trade_history.csv")
    if len(sys.argv) > 1:
        trades_path = sys.argv[1]

    print(f"Loading: {trades_path}")
    perp, spot = load_fills(trades_path)
    spot_ledger = LotLedger()
    spot_ledger.process_fills(spot, source="SPOT")

    classifier = SpotClassifier(spot_ledger, spot, tax_year=2025)
    result = classifier.classify()
    classifier.print_summary(result)
