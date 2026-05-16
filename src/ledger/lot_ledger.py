"""
lot_ledger.py

FIFO lot tracking for perpetual futures and spot trades.

What this module does:
  - Opens a new Lot record every time a position is opened
  - On a close (or liquidation), matches against the oldest open lot for that coin (FIFO)
  - Handles partial closes: splits a lot if only part of it is closed
  - Accumulates cost basis from open fees; deducts fees from proceeds on close
  - Tracks realized gain/loss for every close event
  - Supports a 'funding_adj' field per lot for the moderate funding treatment
    (populated later by funding_classifier.py — zero by default here)

IMPORTANT: Never use 'closedPnl' from the CSV directly.
Always compute realized P&L here from (proceeds - basis).

Usage:
    from src.ingestion.fill_parser import load_fills
    from src.ledger.lot_ledger import LotLedger

    perp, spot = load_fills("data/sample/trade_history.csv")
    ledger = LotLedger()
    ledger.process_fills(perp)
    print(ledger.summary())
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import pandas as pd


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class Lot:
    """
    Represents a single tax lot — one opening fill (or portion of one after a partial close).

    cost_basis:
        For perps: open_px * open_sz + fees_paid
        For spot:  open_px * open_sz + fees_paid
        This is the denominator for gain/loss calculation.

    funding_adj:
        Accumulated funding payments associated with this lot.
        Under the moderate treatment, this adjusts the cost basis at close time.
        Populated by funding_classifier.py — left at 0.0 here.
    """
    lot_id: str
    coin: str
    source: str           # 'HYPERLIQUID_PERP' or 'SPOT'
    open_time: datetime
    open_px: float
    open_sz: float        # original size opened
    remaining_sz: float   # how much is still open (decreases on partial close)
    cost_basis: float     # open_px * open_sz + fees_paid
    fees_paid: float      # fee on the open fill
    funding_adj: float    # moderate path: accumulated funding offset (starts at 0)
    is_closed: bool
    close_events: list    # list of CloseEvent records


@dataclass
class CloseEvent:
    """
    Records one close (or partial close) against a Lot.

    realized_gain_loss:
        proceeds - allocated_basis
        Does NOT include funding_adj — that's applied separately in the classifier.

    is_liquidation:
        True if the fill that triggered this close was a liquidation event.
    """
    close_time: datetime
    close_px: float
    close_sz: float               # size closed in this event
    proceeds: float               # close_px * close_sz - fees_on_close
    allocated_basis: float        # portion of lot's cost_basis used for this close
    fees_on_close: float
    realized_gain_loss: float     # proceeds - allocated_basis
    is_liquidation: bool
    source_row_index: int         # row index from the fills DataFrame (for tracing)


# ── Lot ledger ─────────────────────────────────────────────────────────────────

class LotLedger:
    """
    Manages all open and closed lots across all coins.

    open_lots:  dict[coin -> list[Lot]] — lots still open, ordered oldest-first (FIFO)
    closed_lots: list[Lot] — lots fully closed, for reporting
    close_events: list[CloseEvent] — every individual close event
    warnings: list[str] — anything unusual (e.g. close with no open lot)
    """

    def __init__(self):
        self.open_lots: dict[str, list[Lot]] = {}
        self.closed_lots: list[Lot] = []
        self.close_events: list[CloseEvent] = []
        self.warnings: list[str] = []

    # ── Public entry point ────────────────────────────────────────────────────

    def process_fills(self, fills_df: pd.DataFrame, source: str = "HYPERLIQUID_PERP") -> None:
        """
        Processes a fills DataFrame row-by-row in chronological order.

        The DataFrame must have columns:
            time_dt, coin, dir, px, sz, ntl, fee, is_open, is_liquidation

        'source' should be 'HYPERLIQUID_PERP' for perp fills or 'SPOT' for spot.
        """
        for idx, row in fills_df.iterrows():
            if row["is_open"]:
                self._open_lot(row, idx, source)
            else:
                self._close_lots(row, idx)

    # ── Open a lot ────────────────────────────────────────────────────────────

    def _open_lot(self, row: pd.Series, idx: int, source: str) -> None:
        """
        Creates a new Lot from an opening fill.

        Cost basis = (price * size) + fee
        The fee on an open is added to basis — it's part of the acquisition cost.
        """
        cost_basis = (row["px"] * row["sz"]) + row["fee"]

        lot = Lot(
            lot_id=str(uuid.uuid4()),
            coin=row["coin"],
            source=source,
            open_time=row["time_dt"],
            open_px=row["px"],
            open_sz=row["sz"],
            remaining_sz=row["sz"],
            cost_basis=cost_basis,
            fees_paid=row["fee"],
            funding_adj=0.0,
            is_closed=False,
            close_events=[],
        )

        if row["coin"] not in self.open_lots:
            self.open_lots[row["coin"]] = []

        self.open_lots[row["coin"]].append(lot)

    # ── Close against open lots (FIFO) ────────────────────────────────────────

    def _close_lots(self, row: pd.Series, idx: int) -> None:
        """
        Matches a close fill against the oldest open lot(s) for that coin.
        FIFO: always consume the oldest lot first.

        If the close is larger than the oldest lot, it carries over to the
        next-oldest lot (and so on) until fully matched.

        Fees on a close reduce proceeds:
            proceeds = (close_px * close_sz) - fee
            The fee is allocated proportionally when a close spans multiple lots.
        """
        coin = row["coin"]
        total_close_sz = row["sz"]
        close_px = row["px"]
        close_time = row["time_dt"]
        total_close_fee = row["fee"]
        is_liq = row.get("is_liquidation", False)

        if coin not in self.open_lots or len(self.open_lots[coin]) == 0:
            self.warnings.append(
                f"Close at {close_time} for {coin} sz={total_close_sz} but no open lots found. "
                f"Row index: {idx}"
            )
            return

        remaining_to_close = total_close_sz

        while remaining_to_close > 1e-9 and self.open_lots.get(coin):
            lot = self.open_lots[coin][0]  # oldest lot (FIFO)

            # How much of this lot can we close?
            matched_sz = min(remaining_to_close, lot.remaining_sz)

            # Allocate fee proportionally to the matched size
            fee_for_this_close = total_close_fee * (matched_sz / total_close_sz)

            # Proceeds for this matched chunk
            proceeds = (close_px * matched_sz) - fee_for_this_close

            # Basis for this matched chunk (pro-rata portion of lot's cost_basis)
            basis_fraction = matched_sz / lot.open_sz
            allocated_basis = lot.cost_basis * basis_fraction

            realized = proceeds - allocated_basis

            # Record the close event
            close_event = CloseEvent(
                close_time=close_time,
                close_px=close_px,
                close_sz=matched_sz,
                proceeds=proceeds,
                allocated_basis=allocated_basis,
                fees_on_close=fee_for_this_close,
                realized_gain_loss=realized,
                is_liquidation=bool(is_liq),
                source_row_index=idx,
            )

            lot.close_events.append(close_event)
            self.close_events.append(close_event)

            # Update lot remaining size
            lot.remaining_sz -= matched_sz
            remaining_to_close -= matched_sz

            # If lot is fully consumed, move it to closed_lots
            if lot.remaining_sz <= 1e-9:
                lot.remaining_sz = 0.0
                lot.is_closed = True
                self.closed_lots.append(lot)
                self.open_lots[coin].pop(0)

        # If we still have size to close but ran out of lots, warn
        if remaining_to_close > 1e-9:
            self.warnings.append(
                f"Close at {close_time} for {coin}: {remaining_to_close:.6f} sz unmatched "
                f"(exhausted all open lots). Row index: {idx}"
            )

    # ── Reporting helpers ──────────────────────────────────────────────────────

    def get_all_lots(self) -> list[Lot]:
        """Returns every lot — both open and closed — in one list."""
        all_open = [lot for lots in self.open_lots.values() for lot in lots]
        return self.closed_lots + all_open

    def get_open_lots(self, coin: Optional[str] = None) -> list[Lot]:
        """Returns all currently open lots, optionally filtered by coin."""
        if coin:
            return self.open_lots.get(coin, [])
        return [lot for lots in self.open_lots.values() for lot in lots]

    def get_realized_summary(self) -> pd.DataFrame:
        """
        Returns a DataFrame of all close events with realized gain/loss.
        One row per close event (a partial close creates its own row).
        """
        if not self.close_events:
            return pd.DataFrame()

        rows = []
        for ce in self.close_events:
            rows.append({
                "close_time": ce.close_time,
                "close_px": ce.close_px,
                "close_sz": ce.close_sz,
                "proceeds": ce.proceeds,
                "allocated_basis": ce.allocated_basis,
                "fees_on_close": ce.fees_on_close,
                "realized_gain_loss": ce.realized_gain_loss,
                "is_liquidation": ce.is_liquidation,
            })
        return pd.DataFrame(rows)

    def summary(self) -> str:
        """Returns a plain-English summary of the ledger state."""
        all_lots = self.get_all_lots()
        open_count = sum(1 for l in all_lots if not l.is_closed)
        closed_count = len(self.closed_lots)

        total_realized = sum(ce.realized_gain_loss for ce in self.close_events)
        liq_count = sum(1 for ce in self.close_events if ce.is_liquidation)

        # Only show coins that actually have remaining open lots (not empty dict keys)
        coins_with_open = [c for c, lots in self.open_lots.items() if lots]

        lines = [
            "=== Lot Ledger Summary ===",
            f"Total lots created:  {len(all_lots)}",
            f"  Open lots:         {open_count}",
            f"  Closed lots:       {closed_count}",
            f"Close events:        {len(self.close_events)}",
            f"  Liquidations:      {liq_count}",
            f"Total realized G/L:  ${total_realized:,.2f}",
            f"Coins with open lots: {coins_with_open}",
        ]

        if self.warnings:
            lines.append(f"\nWarnings ({len(self.warnings)}):")
            for w in self.warnings:
                lines.append(f"  WARNING: {w}")

        return "\n".join(lines)


# ── Run directly for a quick smoke test ───────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os

    # Add project root to path so we can import from src/
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.ingestion.fill_parser import load_fills

    data_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "data", "sample", "trade_history.csv"
    )

    if len(sys.argv) > 1:
        data_path = sys.argv[1]

    print(f"Loading fills from: {data_path}\n")
    perp_fills, spot_fills = load_fills(data_path)

    # Process perp fills
    print("Processing perp fills through FIFO lot ledger...")
    perp_ledger = LotLedger()
    perp_ledger.process_fills(perp_fills, source="HYPERLIQUID_PERP")
    print(perp_ledger.summary())

    # Spot fills
    print("\nProcessing spot fills through FIFO lot ledger...")
    spot_ledger = LotLedger()
    spot_ledger.process_fills(spot_fills, source="SPOT")
    print(spot_ledger.summary())

    # Show first 10 close events for perps
    realized_df = perp_ledger.get_realized_summary()
    if not realized_df.empty:
        print("\n--- First 10 perp close events ---")
        print(realized_df[["close_time", "close_px", "close_sz",
                            "proceeds", "allocated_basis", "realized_gain_loss",
                            "is_liquidation"]].head(10).to_string())

    # Show PUMP lots specifically (multi-tranche test)
    pump_open = perp_ledger.get_open_lots("PUMP")
    print(f"\nPUMP open lots: {len(pump_open)}")
    if pump_open:
        for lot in pump_open[:5]:
            print(f"  {lot.lot_id[:8]}  opened {lot.open_time}  "
                  f"sz={lot.remaining_sz:.0f}  basis=${lot.cost_basis:.2f}")
        if len(pump_open) > 5:
            print(f"  ... and {len(pump_open) - 5} more")
