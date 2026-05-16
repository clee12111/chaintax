"""
funding_classifier.py

Classifies funding payments/receipts under two tax treatments:

  CONSERVATIVE — §163(d) investment expense
    Funding paid:     deduct as investment expense, subject to §163(d) cap
    Funding received: include as investment income
    Recognize in the tax year paid/received
    PROBLEM: §163(d) caps against net investment income; suspends in loss years

  MODERATE — basis adjustment (economic substance doctrine)
    Funding paid:     increases cost basis of the open lot → larger loss at close
    Funding received: decreases cost basis of the open lot → smaller gain at close
    Per-lot attribution: proportional to lot's share of total open size at each event

Threshold for flagging:
  Net funding > $500/coin/year → generate flagged item (both positions shown)
  Any coin → always generate flagged item if |net| > $500

Usage:
    from src.ingestion.funding_parser import load_funding
    from src.ledger.lot_ledger import LotLedger
    from src.classification.funding_classifier import FundingClassifier

    funding_df = load_funding("data/sample/funding_history.csv")
    classifier = FundingClassifier(ledger, funding_df, tax_year=2025)
    results = classifier.classify()
    classifier.print_summary()
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.ledger.lot_ledger import LotLedger, Lot


# ── Result data structures ─────────────────────────────────────────────────────

@dataclass
class FundingCoinResult:
    """
    Tax classification for all funding in a single coin for a single tax year.

    Conservative values are straight cash-in / cash-out totals.
    Moderate values describe the net basis adjustment applied to lots.
    """
    coin: str
    tax_year: int

    # Raw totals
    total_paid: float       # sum of negative payments (how much cash went out)
    total_received: float   # sum of positive payments (how much cash came in)
    net_payment: float      # total_paid + total_received (negative = net cost)
    event_count: int

    # Conservative treatment (§163(d))
    conservative_treatment: str   = "Investment expense deduction under §163(d)"
    conservative_amount: float    = 0.0  # absolute value; negative = deduction
    conservative_authority: str   = "§61, Rev. Rul. 78-149; deduction limited by §163(d)"
    conservative_tax_impact: str  = ""   # estimated tax impact note

    # Moderate treatment (basis adjustment)
    moderate_treatment: str       = "Cost basis adjustment (economic substance doctrine)"
    moderate_amount: float        = 0.0  # net basis adjustment applied to lots
    moderate_authority: str       = "Economic substance doctrine; §1012 basis"
    moderate_lots_adjusted: int   = 0    # number of lots that received adjustments

    # Aggressive treatment (§165 ordinary expense — fully deductible, no §163(d) cap)
    aggressive_treatment: str      = ""
    aggressive_amount: float       = 0.0
    aggressive_authority: str      = "§165(c)(2); profit-motive transaction; no §163(d) cap"
    aggressive_tax_impact: str     = ""
    aggressive_vs_conservative_delta: float = 0.0  # $ value of aggressive over conservative
                                                    # (> 0 when §163(d) cap suspends con. deduction)

    # Flagging
    differential: float           = 0.0  # con vs mod (timing + cap difference)
    requires_flag: bool           = False
    risk_level: str               = "LOW"
    flag_reason: str              = ""


@dataclass
class FundingClassification:
    """Container for all funding results across all coins."""
    tax_year: int
    coin_results: list[FundingCoinResult] = field(default_factory=list)
    total_net_funding: float = 0.0
    flagged_count: int = 0
    section_163d_warning: bool = False  # True if conservative path may have suspended deductions


# ── Classifier ─────────────────────────────────────────────────────────────────

class FundingClassifier:
    """
    Classifies funding events and optionally applies moderate basis adjustments
    to open lots in a LotLedger.

    Parameters:
        ledger:       LotLedger already populated with fills (may be modified
                      in-place when apply_moderate_adjustments=True)
        funding_df:   DataFrame from load_funding()
        tax_year:     Integer year to filter events (e.g. 2025)
        apply_moderate_adjustments:
                      If True, updates each lot's funding_adj field with the
                      proportional share of funding payments that occurred while
                      that lot was open. This is used by the flagged report to
                      show the moderate treatment impact.
    """

    CONSERVATIVE_TAX_RATE = 0.37    # Top federal rate — used for estimated impact only
    FLAG_THRESHOLD = 2_000.0        # USD — flag if |net| exceeds this

    def __init__(
        self,
        ledger: LotLedger,
        funding_df: pd.DataFrame,
        tax_year: int = 2025,
        apply_moderate_adjustments: bool = True,
        basis_adj_fraction: float = 1.0,  # 1.0 = aggressive (full per-event)
        allocation: str = "per_event",    # "per_event" or "lump_sum"
    ):
        self.ledger = ledger
        self.tax_year = tax_year
        self.apply_moderate_adjustments = apply_moderate_adjustments
        self.basis_adj_fraction = basis_adj_fraction
        self.allocation = allocation

        # Filter funding events to the requested tax year
        self.funding_df = funding_df[
            funding_df["time_dt"].dt.year == tax_year
        ].copy().sort_values("time_dt").reset_index(drop=True)

    def classify(self) -> FundingClassification:
        """
        Runs both treatments on all funding events for the tax year.

        Returns a FundingClassification with one FundingCoinResult per coin.
        If apply_moderate_adjustments=True, also updates lot.funding_adj in the ledger.
        """
        result = FundingClassification(tax_year=self.tax_year)

        if self.funding_df.empty:
            return result

        # Apply basis adjustments to open lots
        if self.apply_moderate_adjustments:
            if self.allocation == "lump_sum":
                self._apply_lump_sum_adjustments()
            else:
                self._apply_moderate_adjustments()  # per_event (default)

        # Build per-coin summaries
        for coin, group in self.funding_df.groupby("coin"):
            coin_result = self._classify_coin(coin, group)
            result.coin_results.append(coin_result)

        # Aggregate totals
        result.total_net_funding = sum(r.net_payment for r in result.coin_results)
        result.flagged_count = sum(1 for r in result.coin_results if r.requires_flag)

        # §163(d) warning: if total funding paid exceeds total funding received,
        # the conservative deduction may be partially suspended
        total_received = sum(r.total_received for r in result.coin_results)
        total_paid_abs = abs(sum(r.total_paid for r in result.coin_results))
        if total_paid_abs > total_received:
            result.section_163d_warning = True

        result.coin_results.sort(key=lambda r: abs(r.net_payment), reverse=True)
        return result

    def _classify_coin(self, coin: str, group: pd.DataFrame) -> FundingCoinResult:
        """Builds a FundingCoinResult for a single coin."""
        paid = group[group["payment"] < 0]["payment"].sum()      # negative
        received = group[group["payment"] > 0]["payment"].sum()  # positive
        net = paid + received

        # Conservative: straight deduction / income
        conservative_amount = net  # negative = net cost (deduction), positive = net income

        # Moderate: net basis adjustment already applied to lots by _apply_moderate_adjustments
        # Here we just report the total amount applied
        moderate_amount = net  # same dollar amount, different character/timing

        # Estimated tax impact differential:
        # Conservative: deduction is limited by §163(d) — worst case it's suspended (0 benefit)
        # Moderate: basis increase → deferred until close, treated as capital loss
        # For HNW clients: ordinary loss from moderate path is more valuable than
        # a potentially-suspended §163(d) investment expense.
        # Rough differential: at minimum, the difference in timing and deductibility.
        conservative_tax = conservative_amount * self.CONSERVATIVE_TAX_RATE  # estimated if fully deductible
        moderate_tax = net  # basis adjustment doesn't change total tax — it's a timing difference
        differential = abs(conservative_tax - net * self.CONSERVATIVE_TAX_RATE)

        # Determine flag level
        requires_flag = abs(net) >= self.FLAG_THRESHOLD
        if abs(net) >= 100_000:
            risk_level = "HIGH"
            flag_reason = f"Net funding ${net:,.2f} exceeds $100,000 — Form 8275 recommended"
        elif abs(net) >= 2_000:
            risk_level = "MEDIUM"
            flag_reason = f"Net funding ${net:,.2f} exceeds $2,000 — both positions shown for partner review"
        else:
            risk_level = "LOW"
            flag_reason = ""

        # §163(d) note for conservative treatment
        if abs(paid) > 0:
            conservative_tax_impact = (
                f"${paid:,.2f} deductible as investment expense under §163(d). "
                f"Deduction may be partially or fully suspended if net investment income "
                f"is less than ${abs(paid):,.2f}. Excess carries forward indefinitely."
            )
        else:
            conservative_tax_impact = (
                f"${received:,.2f} recognized as investment income in {self.tax_year}."
            )

        # ── Aggressive treatment: §165(c)(2) ordinary expense ─────────────────
        # Full deduction as ordinary loss in current year — no §163(d) cap.
        # Authority: treat perpetual funding as a cost of a profit-seeking
        # transaction under §165(c)(2). Most aggressive; no direct IRS ruling.
        # Upside over conservative: eliminates §163(d) suspension risk.
        # Upside over moderate: current-year recognition vs deferred-to-close.
        if net < 0:
            aggressive_treatment = (
                f"Ordinary expense ${abs(net):,.2f} under §165(c)(2)"
            )
            aggressive_tax_impact = (
                f"${abs(net):,.2f} fully deductible as ordinary loss in {self.tax_year}. "
                f"No §163(d) cap. Deductible against wages, business income, etc. "
                f"Most aggressive position — no direct IRS authority on perp funding. "
                f"Requires Form 8275 + strong position memo."
            )
            # Delta vs conservative: value of avoiding §163(d) suspension
            # Worst case for conservative: entire deduction suspended → 0 benefit
            # Aggressive always gives full deduction → delta = abs(net) * rate
            # We report the potential upside if §163(d) cap binds (conservative = 0)
            aggressive_vs_conservative_delta = abs(net) * self.CONSERVATIVE_TAX_RATE
        else:
            aggressive_treatment = f"Ordinary income ${abs(net):,.2f} under §165(c)(2)"
            aggressive_tax_impact = (
                f"${abs(net):,.2f} recognized as ordinary income in {self.tax_year}. "
                f"Same timing as conservative; character distinction less relevant for receipts."
            )
            aggressive_vs_conservative_delta = 0.0

        # Get lot adjustment count for this coin
        lots_adjusted = sum(
            1 for lot in self.ledger.get_all_lots()
            if lot.coin == coin and lot.funding_adj != 0.0
        )

        cr = FundingCoinResult(
            coin=coin,
            tax_year=self.tax_year,
            total_paid=paid,
            total_received=received,
            net_payment=net,
            event_count=len(group),
            conservative_amount=conservative_amount,
            conservative_tax_impact=conservative_tax_impact,
            moderate_amount=moderate_amount,
            moderate_lots_adjusted=lots_adjusted,
            aggressive_treatment=aggressive_treatment,
            aggressive_amount=net,
            aggressive_tax_impact=aggressive_tax_impact,
            aggressive_vs_conservative_delta=aggressive_vs_conservative_delta,
            differential=differential,
            requires_flag=requires_flag,
            risk_level=risk_level,
            flag_reason=flag_reason,
        )
        return cr

    def _apply_lump_sum_adjustments(self) -> None:
        """
        Moderate treatment: compute NET annual funding per coin, then distribute
        proportionally to ALL lots for that coin by open_sz.

        This reflects treating the annual net funding as a §163(d) basis adjustment —
        the whole-year net is embedded in each lot proportionally to its size,
        regardless of when individual funding events occurred.
        """
        for coin, group in self.funding_df.groupby("coin"):
            net_payment = group["payment"].sum()
            if net_payment == 0:
                continue

            all_lots = [lot for lot in self.ledger.get_all_lots() if lot.coin == coin]
            if not all_lots:
                continue

            total_sz = sum(lot.open_sz for lot in all_lots)
            if total_sz <= 0:
                continue

            for lot in all_lots:
                frac = lot.open_sz / total_sz
                # negate: paid (negative payment) → positive adj (higher basis, lower gain)
                lot.funding_adj -= net_payment * frac

    def _apply_moderate_adjustments(self) -> None:
        """
        For each funding event, distributes the payment proportionally to all
        open lots for that coin at the time of the funding event.

        A lot's funding_adj accumulates these payments.
        Under the moderate treatment: funding_adj is added to (or subtracted from)
        the lot's effective basis at close, changing the realized gain/loss.

        Proportional allocation: each open lot gets
            funding_event.payment * (lot.remaining_sz / total_open_sz_for_coin)
        """
        for _, event in self.funding_df.iterrows():
            coin = event["coin"]
            event_time = event["time_dt"]
            payment = event["payment"]

            if payment == 0:
                continue

            # Find lots that were open at the time of this funding event
            # A lot is "open at event time" if it was opened before event_time
            # and still has remaining_sz > 0
            open_lots_at_time = [
                lot for lot in self.ledger.get_open_lots(coin)
                if lot.open_time <= event_time
            ]

            # Also include lots that have been closed since but were open then
            # (check closed lots that had remaining_sz > 0 at event_time)
            # Approximation: use all lots for this coin opened before event_time
            all_coin_lots = [
                lot for lot in self.ledger.get_all_lots()
                if lot.coin == coin and lot.open_time <= event_time
            ]

            # For each lot, estimate size at time of funding event
            # Simple: use remaining_sz for open lots, 0 for fully closed lots
            # (closed lots already settled — funding would have been during their open period)
            lots_and_sizes: list[tuple[Lot, float]] = []
            for lot in all_coin_lots:
                # Use the lot's open_sz as the baseline; if it was open at event_time,
                # approximate its size as remaining_sz (open) or 0 (fully closed before event)
                if lot.is_closed:
                    # Check if lot was still open at event_time by looking at close events
                    if lot.close_events:
                        last_close = max(ce.close_time for ce in lot.close_events)
                        if last_close > event_time:
                            # Was still open at event_time — use remaining_sz approximation
                            lots_and_sizes.append((lot, lot.open_sz))
                    # If closed before event_time, skip
                else:
                    lots_and_sizes.append((lot, lot.remaining_sz))

            if not lots_and_sizes:
                continue

            total_sz = sum(sz for _, sz in lots_and_sizes)
            if total_sz <= 0:
                continue

            # Distribute payment proportionally.
            # Sign: paid (negative payment) → positive adj (higher basis, lower gain).
            # basis_adj_fraction: 1.0 = aggressive (full), 0.5 = moderate (§163d haircut).
            for lot, sz in lots_and_sizes:
                lot.funding_adj -= payment * (sz / total_sz) * self.basis_adj_fraction

    def print_summary(self, result: FundingClassification | None = None) -> None:
        """Prints a human-readable summary of the classification."""
        if result is None:
            result = self.classify()

        print(f"=== Funding Classification — Tax Year {result.tax_year} ===")
        print(f"Total events analyzed: {len(self.funding_df)}")
        print(f"Net funding (all coins): ${result.total_net_funding:,.2f}")
        print(f"Flagged coins: {result.flagged_count}")
        if result.section_163d_warning:
            print("WARNING: §163(d) cap may suspend conservative deduction — "
                  "net investment income may be insufficient.")

        print("\nBy coin:")
        for cr in result.coin_results:
            flag_marker = " [FLAGGED]" if cr.requires_flag else ""
            print(f"\n  {cr.coin}{flag_marker}")
            print(f"    Events:        {cr.event_count}")
            print(f"    Paid:          ${cr.total_paid:>12,.2f}")
            print(f"    Received:      ${cr.total_received:>12,.2f}")
            print(f"    Net:           ${cr.net_payment:>12,.2f}")
            if cr.requires_flag:
                print(f"    Risk level:    {cr.risk_level}")
                print(f"    Conservative:  {cr.conservative_tax_impact[:80]}...")
                print(f"    Moderate lots: {cr.moderate_lots_adjusted} lots adjusted")
                print(f"    Flag reason:   {cr.flag_reason}")


# ── Run directly for smoke test ────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.ingestion.fill_parser import load_fills
    from src.ingestion.funding_parser import load_funding
    from src.ledger.lot_ledger import LotLedger

    trades_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample", "trade_history.csv")
    funding_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample", "funding_history.csv")

    if len(sys.argv) > 2:
        trades_path = sys.argv[1]
        funding_path = sys.argv[2]

    print(f"Loading fills: {trades_path}")
    perp, spot = load_fills(trades_path)
    ledger = LotLedger()
    ledger.process_fills(perp)

    print(f"Loading funding: {funding_path}")
    funding_df = load_funding(funding_path)

    classifier = FundingClassifier(ledger, funding_df, tax_year=2025)
    result = classifier.classify()
    classifier.print_summary(result)
