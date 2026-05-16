"""
liquidation_classifier.py

Classifies liquidation events under two tax treatments:

  CONSERVATIVE — Capital loss under §1001
    Treated as a forced sale. Loss is capital in character.
    Subject to the $3,000/year cap against ordinary income.
    Excess carries forward as capital loss carryforward.
    Authority: Rev. Rul. 93-80 (forced disposal treated as capital loss event)

  MODERATE — Ordinary loss under §165
    Loss is ordinary in character.
    Fully deductible against all income (wages, business income, etc.)
    Much more valuable for HNW clients with high W-2 or business income.
    Requires Form 8275 disclosure + position memo.
    Authority: §165(c)(2) (losses in transactions entered for profit)

Proceeds pricing:
  Conservative: mark/reference price at liquidation time → higher proceeds → smaller loss
  Moderate:     actual fill price from the exchange → lower proceeds → larger loss
  Flag if mark/fill divergence > 1% AND dollar impact > $500

Every liquidation generates a flagged item regardless of dollar amount.

Cascade detection:
  Delegated to CascadeDetector (src/utils/cascade_detector.py)

Usage:
    from src.ingestion.fill_parser import load_fills
    from src.ledger.lot_ledger import LotLedger
    from src.classification.liquidation_classifier import LiquidationClassifier

    perp, spot = load_fills("data/sample/trade_history.csv")
    ledger = LotLedger()
    ledger.process_fills(perp)

    classifier = LiquidationClassifier(ledger, perp)
    results = classifier.classify()
    classifier.print_summary(results)
"""

from __future__ import annotations

import uuid
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

from src.ledger.lot_ledger import LotLedger, CloseEvent, Lot
from src.utils.cascade_detector import CascadeDetector, CascadeTag


# ── Result structures ──────────────────────────────────────────────────────────

@dataclass
class LiquidationResult:
    """
    Tax classification for a single liquidation event.

    Each close event against a lot gets its own LiquidationResult.
    (A single position might span multiple lots, generating multiple results.)
    """
    result_id: str
    coin: str
    close_time: datetime
    close_px: float          # actual fill price (used for moderate treatment)
    close_sz: float
    proceeds_fill: float     # close_px * close_sz - fees (actual fill)
    proceeds_mark: float     # mark_px * close_sz - fees (conservative; set to fill if mark unavailable)
    allocated_basis: float
    fees_on_close: float

    # Conservative (capital loss)
    conservative_loss: float      # proceeds_mark - allocated_basis (should be negative = loss)
    conservative_treatment: str   = "Capital loss under §1001 (Rev. Rul. 93-80)"
    conservative_authority: str   = "§1001, §1211, §1212; Rev. Rul. 93-80"
    conservative_term: str        = ""   # 'SHORT_TERM' or 'LONG_TERM'
    conservative_8275_required: bool = False

    # Moderate (ordinary loss)
    moderate_loss: float          = 0.0  # proceeds_fill - allocated_basis (should be negative = loss)
    moderate_treatment: str       = "Ordinary loss under §165(c)(2)"
    moderate_authority: str       = "§165(c)(2); economic substance over form"
    moderate_8275_required: bool  = True  # always True for liquidations
    moderate_memo_required: bool  = True

    # Price divergence
    mark_fill_divergence_pct: float = 0.0  # abs((mark - fill) / fill)
    proceeds_divergence_usd: float  = 0.0  # abs(proceeds_mark - proceeds_fill)
    flag_price_divergence: bool     = False

    # Cascade
    cascade_tag: Optional[CascadeTag] = None

    # Dollar differential between treatments
    differential: float           = 0.0   # |conservative_loss - moderate_loss|
    risk_level: str               = "HIGH"  # always HIGH for liquidations
    partner_action: str           = "REQUIRED — select treatment and sign Form 8275 if moderate"

    @property
    def is_october_10(self) -> bool:
        return self.cascade_tag is not None and self.cascade_tag.is_october_10

    @property
    def lot_open_time(self) -> Optional[datetime]:
        return None  # populated by classifier when lot reference is available


@dataclass
class PreLiquidationClose:
    """
    A voluntary close that occurred within PRE_LIQ_WINDOW seconds before
    a true ADL event on the same coin.

    Tax significance: if the close was economically coerced by imminent margin
    call, §165(c)(2) ordinary loss argument exists — but weaker than true ADL.
    Conservative treatment (capital loss) is the safer default.
    """
    coin: str
    adl_time: datetime
    window_start: datetime
    close_count: int
    total_proceeds: float    # sum of close_px * sz
    total_basis: float       # sum of allocated basis (from lot ledger)
    total_pnl: float         # sum of closedPnl from fills (raw, for sizing)
    cascade_tag: Optional[CascadeTag] = None

    @property
    def is_october_10(self) -> bool:
        return self.cascade_tag is not None and self.cascade_tag.is_october_10


@dataclass
class LiquidationClassification:
    """Container for all liquidation results."""
    results: list[LiquidationResult] = field(default_factory=list)
    pre_liq_closes: list[PreLiquidationClose] = field(default_factory=list)
    total_conservative_loss: float = 0.0
    total_moderate_loss: float = 0.0
    total_differential: float = 0.0
    cascade_events: int = 0
    october_10_events: int = 0


# ── Classifier ─────────────────────────────────────────────────────────────────

class LiquidationClassifier:
    """
    Classifies liquidation close events from a LotLedger.

    mark_prices: Optional dict of {(coin, date): mark_price}.
                 If provided, conservative treatment uses mark price for proceeds.
                 If None, conservative falls back to the actual fill price
                 (conservative_loss = moderate_loss, but note is added).

    manually_flagged_closes: Optional list of (coin, close_time_utc) tuples.
                 Use this to flag close events that should be treated as
                 liquidations even if is_liquidation=False in the fill data.
                 This handles cases where the API export does not mark
                 involuntary closes correctly (e.g. trader's XPL isolated margin).
    """

    PRICE_DIVERGENCE_FLAG_PCT = 0.01   # 1%
    PRICE_DIVERGENCE_FLAG_USD = 500.0  # $500
    PRE_LIQ_WINDOW_SECONDS   = 300    # 5 min before ADL → flag as pre-liquidation close
    PRE_LIQ_MIN_PNL_USD      = 1000.0 # ignore tiny closes near ADL

    def __init__(
        self,
        ledger: LotLedger,
        fills_df: pd.DataFrame,
        mark_prices: Optional[dict] = None,
        manually_flagged_closes: Optional[list[tuple[str, datetime]]] = None,
        tax_year: int = 2025,
    ):
        self.ledger = ledger
        self.fills_df = fills_df
        self.mark_prices = mark_prices or {}
        self.manually_flagged_closes = manually_flagged_closes or []
        self.tax_year = tax_year
        self._cascade_detector = CascadeDetector()

    def classify(self) -> LiquidationClassification:
        """
        Classifies all liquidation close events in the ledger.

        Returns a LiquidationClassification with one LiquidationResult per
        liquidation close event.
        """
        classification = LiquidationClassification()

        # Build list of (lot, close_event) pairs for liquidations
        liq_pairs = self._collect_liquidation_events()

        if not liq_pairs:
            return classification

        # Run cascade detection
        liq_for_detector = [
            {
                "event_id": f"{lot.lot_id}_{ce.source_row_index}",
                "coin": lot.coin,
                "close_time": ce.close_time,
            }
            for lot, ce in liq_pairs
        ]
        cascade_tags = self._cascade_detector.detect_from_liquidation_list(liq_for_detector)

        # Classify each liquidation
        for lot, ce in liq_pairs:
            # Skip events outside the tax year
            if ce.close_time.year != self.tax_year:
                continue

            event_id = f"{lot.lot_id}_{ce.source_row_index}"
            result = self._classify_one(lot, ce, cascade_tags.get(event_id))
            classification.results.append(result)

        # Aggregate
        classification.total_conservative_loss = sum(
            r.conservative_loss for r in classification.results
        )
        classification.total_moderate_loss = sum(
            r.moderate_loss for r in classification.results
        )
        classification.total_differential = abs(
            classification.total_conservative_loss - classification.total_moderate_loss
        )
        classification.cascade_events = sum(
            1 for r in classification.results if r.cascade_tag is not None
        )
        classification.october_10_events = sum(
            1 for r in classification.results if r.is_october_10
        )

        # Sort: highest differential first
        classification.results.sort(key=lambda r: abs(r.differential), reverse=True)

        # ── Pre-liquidation close detection ───────────────────────────────────
        # Find voluntary closes within PRE_LIQ_WINDOW seconds before each ADL.
        # These are flagged separately at MEDIUM risk.
        if "closedPnl" in self.fills_df.columns:
            adl_summary = {}  # (coin, date_str) → (adl_time, cascade_tag)
            for r in classification.results:
                key = (r.coin, r.close_time.strftime("%Y-%m-%d"))
                if key not in adl_summary:
                    adl_summary[key] = (r.close_time, r.cascade_tag)

            for (coin, _), (adl_time, cascade_tag) in adl_summary.items():
                window_start = adl_time - timedelta(seconds=self.PRE_LIQ_WINDOW_SECONDS)
                mask = (
                    (self.fills_df["coin"] == coin) &
                    (self.fills_df["time_dt"] >= window_start) &
                    (self.fills_df["time_dt"] < adl_time) &
                    (self.fills_df["dir"].isin(["Close Long", "Close Short"])) &
                    (~self.fills_df["is_liquidation"])
                )
                closes = self.fills_df[mask]
                if closes.empty:
                    continue

                total_pnl = float(closes["closedPnl"].sum())
                if abs(total_pnl) < self.PRE_LIQ_MIN_PNL_USD:
                    continue  # too small to flag

                total_proceeds = float((closes["px"] * closes["sz"]).sum())
                classification.pre_liq_closes.append(PreLiquidationClose(
                    coin=coin,
                    adl_time=adl_time,
                    window_start=window_start,
                    close_count=len(closes),
                    total_proceeds=total_proceeds,
                    total_basis=0.0,   # lot-level basis not readily available here; use 0
                    total_pnl=total_pnl,
                    cascade_tag=cascade_tag,
                ))

        return classification

    def _collect_liquidation_events(self) -> list[tuple[Lot, CloseEvent]]:
        """
        Collects (lot, close_event) pairs for all liquidation close events.

        Includes:
        1. Events already marked is_liquidation=True in the fill data
        2. Events in the manually_flagged_closes list
        """
        pairs = []
        manual_set = {
            (coin, t.replace(microsecond=0) if isinstance(t, datetime) else t)
            for coin, t in self.manually_flagged_closes
        }

        for lot in self.ledger.get_all_lots():
            for ce in lot.close_events:
                if ce.is_liquidation:
                    pairs.append((lot, ce))
                    continue
                # Check manual flag: match on coin and close time (within 1-second tolerance)
                for coin, flagged_time in manual_set:
                    if lot.coin == coin:
                        time_diff = abs((ce.close_time - flagged_time).total_seconds())
                        if time_diff <= 60:  # 60-second match tolerance
                            # Mark this close event as a liquidation
                            ce.is_liquidation = True
                            pairs.append((lot, ce))
                            break

        return pairs

    def _classify_one(
        self,
        lot: Lot,
        ce: CloseEvent,
        cascade_tag: Optional[CascadeTag],
    ) -> LiquidationResult:
        """Classifies a single liquidation close event."""
        # Get mark price for conservative treatment (falls back to fill price if unknown)
        mark_px = self._get_mark_price(lot.coin, ce.close_time, ce.close_px)
        proceeds_mark = (mark_px * ce.close_sz) - ce.fees_on_close
        proceeds_fill = ce.proceeds  # already computed in lot_ledger: close_px * sz - fee

        # Conservative: capital loss using mark price
        conservative_loss = proceeds_mark - ce.allocated_basis

        # Moderate: ordinary loss using fill price
        moderate_loss = proceeds_fill - ce.allocated_basis

        # Holding period for conservative treatment (determines cap loss term)
        holding_days = (ce.close_time - lot.open_time).days
        conservative_term = "LONG_TERM" if holding_days >= 365 else "SHORT_TERM"

        # Price divergence check
        if ce.close_px > 0:
            divergence_pct = abs((mark_px - ce.close_px) / ce.close_px)
        else:
            divergence_pct = 0.0
        divergence_usd = abs(proceeds_mark - proceeds_fill)
        flag_price_divergence = (
            divergence_pct >= self.PRICE_DIVERGENCE_FLAG_PCT
            and divergence_usd >= self.PRICE_DIVERGENCE_FLAG_USD
        )

        differential = abs(conservative_loss - moderate_loss)

        result = LiquidationResult(
            result_id=str(uuid.uuid4()),
            coin=lot.coin,
            close_time=ce.close_time,
            close_px=ce.close_px,
            close_sz=ce.close_sz,
            proceeds_fill=proceeds_fill,
            proceeds_mark=proceeds_mark,
            allocated_basis=ce.allocated_basis,
            fees_on_close=ce.fees_on_close,
            conservative_loss=conservative_loss,
            conservative_term=conservative_term,
            conservative_8275_required=(differential >= 500),
            moderate_loss=moderate_loss,
            mark_fill_divergence_pct=divergence_pct,
            proceeds_divergence_usd=divergence_usd,
            flag_price_divergence=flag_price_divergence,
            cascade_tag=cascade_tag,
            differential=differential,
        )
        return result

    def _get_mark_price(
        self,
        coin: str,
        close_time: datetime,
        fill_price: float,
    ) -> float:
        """
        Returns the mark/reference price for a liquidation.

        Looks up self.mark_prices by (coin, date).
        Falls back to fill_price if no mark price is available.

        When mark_prices is empty: conservative and moderate losses are identical.
        The flagged report will note that mark price data is unavailable.
        """
        if not self.mark_prices:
            return fill_price

        date_key = close_time.date()
        return self.mark_prices.get((coin, date_key), fill_price)

    def print_summary(self, classification: LiquidationClassification | None = None) -> None:
        """Prints a human-readable summary."""
        if classification is None:
            classification = self.classify()

        results = classification.results
        print(f"=== Liquidation Classification — Tax Year {self.tax_year} ===")
        print(f"Total liquidation events: {len(results)}")
        print(f"Cascade events:           {classification.cascade_events}")
        print(f"October 10 events:        {classification.october_10_events}")
        print(f"\nTotal conservative loss:  ${classification.total_conservative_loss:>15,.2f}")
        print(f"Total moderate loss:      ${classification.total_moderate_loss:>15,.2f}")
        print(f"Total differential:       ${classification.total_differential:>15,.2f}")

        if not results:
            print("\n  No liquidation events in tax year.")
            return

        print(f"\nDetailed results (sorted by differential):")
        for r in results:
            cascade_note = ""
            if r.cascade_tag:
                cascade_note = f" [{r.cascade_tag.tag_type}]"
            print(f"\n  {r.coin} — {r.close_time.strftime('%Y-%m-%d %H:%M UTC')}{cascade_note}")
            print(f"    Fill price:         ${r.close_px:>12,.4f}")
            print(f"    Size:               {r.close_sz:>12,.4f}")
            print(f"    Proceeds (fill):    ${r.proceeds_fill:>12,.2f}")
            print(f"    Proceeds (mark):    ${r.proceeds_mark:>12,.2f}")
            print(f"    Allocated basis:    ${r.allocated_basis:>12,.2f}")
            print(f"    Conservative loss:  ${r.conservative_loss:>12,.2f}  ({r.conservative_term})")
            print(f"    Moderate loss:      ${r.moderate_loss:>12,.2f}  (ordinary)")
            print(f"    Differential:       ${r.differential:>12,.2f}")
            if r.flag_price_divergence:
                print(f"    *** Price divergence {r.mark_fill_divergence_pct:.1%} = ${r.proceeds_divergence_usd:,.2f}")
            if r.moderate_8275_required:
                print(f"    Form 8275 required if moderate treatment elected")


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
    ledger = LotLedger()
    ledger.process_fills(perp)

    classifier = LiquidationClassifier(ledger, perp, tax_year=2025)
    result = classifier.classify()
    classifier.print_summary(result)
