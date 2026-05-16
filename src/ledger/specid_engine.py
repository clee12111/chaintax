"""
specid_engine.py

SpecID (Specific Identification) lot selection optimizer.

IRS rules: taxpayers may identify specific lots at time of sale instead of
defaulting to FIFO. The identification must be made at or before the time of
the sale, ideally by telling the broker which specific lots to close.

For perpetual futures and spot crypto, SpecID is powerful because:
  - Many opens at different prices → wide range of per-lot basis
  - High-volume traders can have 100s of open lots per coin
  - Choosing highest-basis lots first = smallest realized gain
  - Choosing lots strategically can swing ST↔LT treatment

This module:
  1. Analyzes all open lots per coin and shows the tax impact of different selections
  2. Recommends which lots to close for an incoming sell order (three strategies)
  3. Quantifies the dollar savings vs FIFO for each coin
  4. Flags coins where SpecID savings exceed $500 (worth the election paperwork)

Three strategies:
  minimize_gain   — close highest-basis lots first → smallest realized gain/loss
                    Best when the position has an overall gain you want to defer
  maximize_loss   — close lowest-basis lots first → largest realized loss
                    Best for tax-loss harvesting against gains elsewhere
  maximize_lt     — close long-term lots (held ≥365d) before short-term
                    Best when long-term lots exist and have gains (lower rate)

Authority: Rev. Proc. 2010-25; Reg. §1.1012-1(c); IRS Notice 2014-21 (crypto)

Usage:
    from src.ledger.specid_engine import SpecIDEngine
    engine = SpecIDEngine(ledger, valuation_date=date.today())
    report = engine.analyze()
    engine.print_summary(report)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone, timedelta
from typing import Optional

from src.ledger.lot_ledger import LotLedger, Lot


# ── Tax rate constants ─────────────────────────────────────────────────────────
# Federal top rates only — state taxes not modeled here.
SHORT_TERM_RATE = 0.37   # top ordinary income rate (2025)
LONG_TERM_RATE  = 0.20   # top LTCG rate (2025, income >$583,750 MFJ)
NET_INVEST_SURTAX = 0.038  # §1411 NIIT (applies on top of LTCG for HNW)
EFFECTIVE_LT_RATE = LONG_TERM_RATE + NET_INVEST_SURTAX  # 23.8%

SAVINGS_FLAG_THRESHOLD = 500.0   # flag if SpecID saves more than this vs FIFO


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class LotSummary:
    """Snapshot of one open lot, enriched with SpecID-relevant metrics."""
    lot_id: str
    coin: str
    open_time: datetime
    open_px: float
    remaining_sz: float
    cost_basis: float           # for the remaining_sz portion
    basis_per_unit: float       # cost_basis / remaining_sz
    holding_days: int
    is_long_term: bool          # held >= 365 days
    unrealized_gl: float        # (current_px - basis_per_unit) * remaining_sz
    unrealized_gl_pct: float    # unrealized_gl / cost_basis


@dataclass
class SpecIDRecommendation:
    """
    Recommended lot selection for a specific close order.

    Contains three alternatives so the partner can choose based on client situation.
    The 'savings_vs_fifo' field shows how much each strategy saves in estimated
    federal tax compared to default FIFO.
    """
    coin: str
    close_sz: float
    close_px: float
    valuation_date: date

    # Strategy results — each is a list of (lot_id, sz_to_close) tuples
    minimize_gain_lots:   list[tuple[str, float]] = field(default_factory=list)
    maximize_loss_lots:   list[tuple[str, float]] = field(default_factory=list)
    maximize_lt_lots:     list[tuple[str, float]] = field(default_factory=list)
    fifo_lots:            list[tuple[str, float]] = field(default_factory=list)

    # Tax impacts per strategy (estimated federal, not state)
    fifo_gain_loss:           float = 0.0
    minimize_gain_gain_loss:  float = 0.0
    maximize_loss_gain_loss:  float = 0.0
    maximize_lt_gain_loss:    float = 0.0

    fifo_tax:                 float = 0.0
    minimize_gain_tax:        float = 0.0
    maximize_loss_tax:        float = 0.0
    maximize_lt_tax:          float = 0.0

    savings_minimize_gain:    float = 0.0   # fifo_tax - minimize_gain_tax
    savings_maximize_loss:    float = 0.0
    savings_maximize_lt:      float = 0.0
    best_strategy:            str   = ""
    best_savings:             float = 0.0
    requires_flag:            bool  = False


@dataclass
class CoinPositionSummary:
    """All open lots for one coin, with aggregate metrics."""
    coin: str
    total_open_sz: float
    total_cost_basis: float
    lot_count: int
    lots: list[LotSummary] = field(default_factory=list)

    # Aggregates
    unrealized_gl_total: float = 0.0
    lt_lot_count: int = 0
    lt_basis: float = 0.0
    lt_unrealized_gl: float = 0.0
    avg_basis_per_unit: float = 0.0
    highest_basis_per_unit: float = 0.0
    lowest_basis_per_unit: float = 0.0


@dataclass
class SpecIDReport:
    """Full SpecID analysis for all open coins."""
    valuation_date: date
    coins: list[CoinPositionSummary] = field(default_factory=list)
    recommendations: list[SpecIDRecommendation] = field(default_factory=list)
    total_savings_available: float = 0.0  # sum of best_savings across all flagged coins
    flagged_coins: list[str] = field(default_factory=list)


# ── Engine ─────────────────────────────────────────────────────────────────────

class SpecIDEngine:
    """
    Analyzes open positions in a LotLedger for SpecID optimization opportunities.

    current_prices: optional dict of {coin: current_price}
                    Used to compute unrealized G/L and simulate close orders.
                    If None, uses each lot's open_px as a rough proxy (not accurate
                    for current P&L, but still useful for strategy comparison).

    valuation_date: the date as of which holding periods are measured.
                    Defaults to today.
    """

    def __init__(
        self,
        ledger: LotLedger,
        current_prices: Optional[dict[str, float]] = None,
        valuation_date: Optional[date] = None,
    ):
        self.ledger = ledger
        self.current_prices = current_prices or {}
        self.valuation_date = valuation_date or date.today()

    def analyze(self) -> SpecIDReport:
        """
        Runs full SpecID analysis on all open positions.

        For each coin with open lots:
          1. Builds a CoinPositionSummary with all open lots
          2. Simulates closing the ENTIRE position under each strategy
          3. Calculates tax savings vs FIFO
          4. Flags if savings > $500
        """
        report = SpecIDReport(valuation_date=self.valuation_date)
        coins_with_open = {
            coin: lots
            for coin, lots in self.ledger.open_lots.items()
            if lots
        }

        if not coins_with_open:
            return report

        for coin, lots in sorted(coins_with_open.items()):
            current_px = self.current_prices.get(coin)

            # Build position summary
            pos = self._summarize_position(coin, lots, current_px)
            report.coins.append(pos)

            # Simulate closing the full position (useful for planning)
            if current_px and pos.total_open_sz > 0:
                rec = self.recommend_close(coin, pos.total_open_sz, current_px)
                report.recommendations.append(rec)
                if rec.requires_flag:
                    report.flagged_coins.append(coin)
                    report.total_savings_available += rec.best_savings

        return report

    def recommend_close(
        self,
        coin: str,
        close_sz: float,
        close_px: float,
    ) -> SpecIDRecommendation:
        """
        For an incoming close order of `close_sz` at `close_px`,
        returns lot selections for all three strategies plus FIFO,
        with tax impact comparisons.
        """
        open_lots = self.ledger.open_lots.get(coin, [])
        if not open_lots:
            return SpecIDRecommendation(
                coin=coin, close_sz=close_sz, close_px=close_px,
                valuation_date=self.valuation_date,
            )

        # Build lot summaries for sorting
        lot_summaries = [self._lot_summary(lot, close_px) for lot in open_lots]

        fifo_lots,     fifo_gl     = self._select_lots(lot_summaries, close_sz, "fifo")
        min_gain_lots, min_gain_gl = self._select_lots(lot_summaries, close_sz, "minimize_gain")
        max_loss_lots, max_loss_gl = self._select_lots(lot_summaries, close_sz, "maximize_loss")
        max_lt_lots,   max_lt_gl   = self._select_lots(lot_summaries, close_sz, "maximize_lt")

        fifo_tax     = self._estimate_tax(fifo_lots,     lot_summaries, fifo_gl)
        min_gain_tax = self._estimate_tax(min_gain_lots, lot_summaries, min_gain_gl)
        max_loss_tax = self._estimate_tax(max_loss_lots, lot_summaries, max_loss_gl)
        max_lt_tax   = self._estimate_tax(max_lt_lots,   lot_summaries, max_lt_gl)

        savings_min  = fifo_tax - min_gain_tax
        savings_loss = fifo_tax - max_loss_tax
        savings_lt   = fifo_tax - max_lt_tax

        # Best strategy = highest tax savings
        strategies = {
            "minimize_gain":  savings_min,
            "maximize_loss":  savings_loss,
            "maximize_lt":    savings_lt,
        }
        best = max(strategies, key=lambda k: strategies[k])
        best_savings = strategies[best]

        rec = SpecIDRecommendation(
            coin=coin,
            close_sz=close_sz,
            close_px=close_px,
            valuation_date=self.valuation_date,
            fifo_lots=fifo_lots,
            minimize_gain_lots=min_gain_lots,
            maximize_loss_lots=max_loss_lots,
            maximize_lt_lots=max_lt_lots,
            fifo_gain_loss=fifo_gl,
            minimize_gain_gain_loss=min_gain_gl,
            maximize_loss_gain_loss=max_loss_gl,
            maximize_lt_gain_loss=max_lt_gl,
            fifo_tax=fifo_tax,
            minimize_gain_tax=min_gain_tax,
            maximize_loss_tax=max_loss_tax,
            maximize_lt_tax=max_lt_tax,
            savings_minimize_gain=savings_min,
            savings_maximize_loss=savings_loss,
            savings_maximize_lt=savings_lt,
            best_strategy=best,
            best_savings=best_savings,
            requires_flag=(best_savings >= SAVINGS_FLAG_THRESHOLD),
        )
        return rec

    def _select_lots(
        self,
        lot_summaries: list[LotSummary],
        close_sz: float,
        strategy: str,
    ) -> tuple[list[tuple[str, float]], float]:
        """
        Selects which lots to close and how much of each, given a strategy.

        Returns (selection, total_gain_loss) where selection is a list of
        (lot_id, sz_to_close) tuples.

        Note: close_px is passed via lot_summaries (each LotSummary was built
        with close_px as the current_px, so unrealized_gl uses it already).
        We use basis_per_unit vs implied close px = basis_per_unit + unrealized_gl/sz.
        """
        if strategy == "fifo":
            # Oldest first (default)
            ordered = sorted(lot_summaries, key=lambda l: l.open_time)
        elif strategy == "minimize_gain":
            # Highest basis per unit first → smallest gain (or largest loss)
            ordered = sorted(lot_summaries, key=lambda l: -l.basis_per_unit)
        elif strategy == "maximize_loss":
            # Lowest basis per unit first → largest loss
            ordered = sorted(lot_summaries, key=lambda l: l.basis_per_unit)
        elif strategy == "maximize_lt":
            # Long-term lots first (if any), then by basis within each group
            ordered = sorted(
                lot_summaries,
                key=lambda l: (0 if l.is_long_term else 1, -l.basis_per_unit),
            )
        else:
            ordered = lot_summaries[:]

        remaining = close_sz
        selection: list[tuple[str, float]] = []
        total_gl = 0.0

        for ls in ordered:
            if remaining <= 1e-9:
                break
            matched = min(remaining, ls.remaining_sz)
            # Implied close price per unit = basis_per_unit + unrealized_gl_per_unit
            implied_close_px = (
                ls.basis_per_unit + ls.unrealized_gl / ls.remaining_sz
                if ls.remaining_sz > 0 else ls.basis_per_unit
            )
            proceeds_chunk = matched * implied_close_px
            basis_chunk = matched * ls.basis_per_unit
            total_gl += proceeds_chunk - basis_chunk
            selection.append((ls.lot_id, matched))
            remaining -= matched

        return selection, total_gl

    def _estimate_tax(
        self,
        selection: list[tuple[str, float]],
        lot_summaries: list[LotSummary],
        total_gl: float,
    ) -> float:
        """
        Estimates federal tax on a lot selection.

        Splits the gain/loss by ST vs LT based on which lots were selected,
        then applies the appropriate rate.
        """
        lot_map = {ls.lot_id: ls for ls in lot_summaries}
        st_gl = 0.0
        lt_gl = 0.0

        for lot_id, sz in selection:
            ls = lot_map.get(lot_id)
            if ls is None:
                continue
            gl_chunk = sz * (ls.unrealized_gl / ls.remaining_sz) if ls.remaining_sz > 0 else 0
            if ls.is_long_term:
                lt_gl += gl_chunk
            else:
                st_gl += gl_chunk

        # Tax is only on gains; losses offset other gains (simplified: apply to net)
        tax = (max(st_gl, 0) * SHORT_TERM_RATE) + (max(lt_gl, 0) * EFFECTIVE_LT_RATE)
        # Loss value: losses reduce other taxable income at their respective rates
        tax -= (abs(min(st_gl, 0)) * SHORT_TERM_RATE) + (abs(min(lt_gl, 0)) * EFFECTIVE_LT_RATE)
        return tax

    # ── Position summary helpers ───────────────────────────────────────────────

    def _summarize_position(
        self,
        coin: str,
        lots: list[Lot],
        current_px: Optional[float],
    ) -> CoinPositionSummary:
        lot_summaries = [self._lot_summary(lot, current_px) for lot in lots]

        total_sz    = sum(ls.remaining_sz for ls in lot_summaries)
        total_basis = sum(ls.cost_basis   for ls in lot_summaries)
        unreal_gl   = sum(ls.unrealized_gl for ls in lot_summaries)
        lt_lots     = [ls for ls in lot_summaries if ls.is_long_term]
        basis_pu    = [ls.basis_per_unit for ls in lot_summaries if ls.remaining_sz > 0]

        pos = CoinPositionSummary(
            coin=coin,
            total_open_sz=total_sz,
            total_cost_basis=total_basis,
            lot_count=len(lot_summaries),
            lots=sorted(lot_summaries, key=lambda l: l.open_time),
            unrealized_gl_total=unreal_gl,
            lt_lot_count=len(lt_lots),
            lt_basis=sum(ls.cost_basis for ls in lt_lots),
            lt_unrealized_gl=sum(ls.unrealized_gl for ls in lt_lots),
            avg_basis_per_unit=(total_basis / total_sz) if total_sz > 0 else 0,
            highest_basis_per_unit=max(basis_pu) if basis_pu else 0,
            lowest_basis_per_unit=min(basis_pu) if basis_pu else 0,
        )
        return pos

    def _lot_summary(self, lot: Lot, current_px: Optional[float]) -> LotSummary:
        px = current_px if current_px else lot.open_px  # fallback if no price feed
        sz = lot.remaining_sz
        basis_pu = lot.cost_basis / lot.open_sz if lot.open_sz > 0 else 0
        # Scale to remaining_sz (partial close reduces both sz and allocated basis)
        remaining_basis = basis_pu * sz
        unrealized = (px - basis_pu) * sz
        unrealized_pct = unrealized / remaining_basis if remaining_basis > 0 else 0

        holding = (
            datetime.combine(self.valuation_date, datetime.min.time(), tzinfo=timezone.utc)
            - lot.open_time
        ).days

        return LotSummary(
            lot_id=lot.lot_id,
            coin=lot.coin,
            open_time=lot.open_time,
            open_px=lot.open_px,
            remaining_sz=sz,
            cost_basis=remaining_basis,
            basis_per_unit=basis_pu,
            holding_days=holding,
            is_long_term=(holding >= 365),
            unrealized_gl=unrealized,
            unrealized_gl_pct=unrealized_pct,
        )

    # ── Output ─────────────────────────────────────────────────────────────────

    def print_summary(self, report: Optional[SpecIDReport] = None) -> None:
        if report is None:
            report = self.analyze()

        vd = report.valuation_date
        print(f"=== SpecID Analysis as of {vd} ===")
        print(f"Open coins: {len(report.coins)}")
        print(f"Flagged for SpecID election: {len(report.flagged_coins)}")
        print(f"Total SpecID savings available: ${report.total_savings_available:,.2f}")

        for pos in report.coins:
            price_note = (
                f"current px: ${self.current_prices[pos.coin]:,.4f}"
                if pos.coin in self.current_prices
                else "no price feed — unrealized G/L estimated from open px"
            )
            print(f"\n  {pos.coin}  ({pos.lot_count} lots, {price_note})")
            print(f"    Open sz:       {pos.total_open_sz:>14,.2f}")
            print(f"    Total basis:   ${pos.total_cost_basis:>13,.2f}")
            print(f"    Avg basis/unit:${pos.avg_basis_per_unit:>13,.4f}")
            print(f"    Basis range:   ${pos.lowest_basis_per_unit:,.4f} — ${pos.highest_basis_per_unit:,.4f}")
            if pos.lt_lot_count > 0:
                print(f"    Long-term lots:{pos.lt_lot_count:>4}  (basis ${pos.lt_basis:,.2f})")
            print(f"    Unrealized G/L:${pos.unrealized_gl_total:>13,.2f}")

        if report.recommendations:
            print(f"\nSpecID Recommendations (simulating full position close):")
            for rec in report.recommendations:
                flag = " [FLAGGED]" if rec.requires_flag else ""
                print(f"\n  {rec.coin}{flag}")
                print(f"    FIFO:         G/L ${rec.fifo_gain_loss:>12,.2f}  tax ~${rec.fifo_tax:>10,.2f}")
                print(f"    Minimize gain:G/L ${rec.minimize_gain_gain_loss:>12,.2f}  tax ~${rec.minimize_gain_tax:>10,.2f}  save ${rec.savings_minimize_gain:,.2f}")
                print(f"    Maximize loss:G/L ${rec.maximize_loss_gain_loss:>12,.2f}  tax ~${rec.maximize_loss_tax:>10,.2f}  save ${rec.savings_maximize_loss:,.2f}")
                print(f"    Max long-term:G/L ${rec.maximize_lt_gain_loss:>12,.2f}  tax ~${rec.maximize_lt_tax:>10,.2f}  save ${rec.savings_maximize_lt:,.2f}")
                if rec.requires_flag:
                    print(f"    Best: {rec.best_strategy} — estimated savings ${rec.best_savings:,.2f}")
                    print(f"    Action: Elect SpecID in writing before or at time of close.")
                    print(f"    Authority: Rev. Proc. 2010-25; Reg. §1.1012-1(c)")


# ── Retrospective SpecID vs FIFO simulation ────────────────────────────────────

from dataclasses import dataclass as _dc

@_dc
class SpecIDVsFIFOResult:
    """
    Compares realized G/L under FIFO (as-executed) vs optimal SpecID.

    SpecID is prospective — you must identify lots AT time of sale.
    This is a retrospective simulation showing what COULD have been saved.
    Use for planning future tax years and demonstrating SpecID value to clients.
    """
    tax_year:            int
    fifo_net_gl:         float     # actual Form 8949 net G/L
    specid_net_gl:       float     # simulated optimal SpecID net G/L
    specid_savings:      float     # fifo_net_gl - specid_net_gl (positive = SpecID better)
    specid_tax_savings:  float     # estimated tax savings at 37%
    by_coin:             dict      # {coin: {"fifo": float, "specid": float, "savings": float}}
    strategy_used:       str = "maximize_loss"


def simulate_fifo_vs_specid(
    ledger: "LotLedger",
    form_8949_df: "pd.DataFrame",
    perp_fills: "pd.DataFrame",
    tax_year: int = 2025,
    ordinary_rate: float = 0.37,
    max_coins: int = 10,
) -> SpecIDVsFIFOResult:
    """
    Retrospective SpecID vs FIFO simulation.

    Approach:
      - FIFO G/L comes directly from Form 8949 (already computed)
      - SpecID simulation: for each coin, re-match closes against a sorted basis
        pool using maximize_loss strategy (highest-basis lots first)
      - Uses a heap-based O(n log n) algorithm — suitable for large lot counts

    max_coins: limit to the top N coins by close-event count (avoids runaway
               simulation on high-volume coins with thousands of lot matches).
    """
    import heapq
    import pandas as pd

    fifo_total  = float(form_8949_df["gain_loss"].sum()) if not form_8949_df.empty else 0.0
    by_coin: dict = {}

    all_lots = ledger.get_all_lots()

    # Group lots by coin, then rank coins by close-event count (most active first)
    coin_close_counts: dict[str, int] = {}
    coins_lots: dict[str, list] = {}
    for lot in all_lots:
        coin_close_counts[lot.coin] = coin_close_counts.get(lot.coin, 0) + len(lot.close_events)
        coins_lots.setdefault(lot.coin, []).append(lot)

    # Only simulate the top max_coins by activity to keep runtime bounded
    coins_to_sim = sorted(coin_close_counts, key=lambda c: -coin_close_counts[c])[:max_coins]

    for coin in coins_to_sim:
        coin_lots = coins_lots.get(coin, [])
        if not coin_lots:
            continue

        # FIFO G/L for this coin from Form 8949
        if not form_8949_df.empty and "description" in form_8949_df.columns:
            coin_mask = form_8949_df["description"].str.contains(coin, na=False)
            fifo_coin = float(form_8949_df[coin_mask]["gain_loss"].sum())
        else:
            fifo_coin = sum(
                ce.realized_gain_loss
                for lot in coin_lots
                for ce in lot.close_events
                if ce.close_time.year == tax_year
            )

        # Collect all VOLUNTARY close events for this coin in this tax year.
        # Liquidation closes are EXCLUDED: SpecID requires taxpayer identification at
        # time of sale — forced liquidations do not allow lot selection.
        closes = sorted([
            (ce.close_time, ce.close_sz, ce.proceeds / ce.close_sz if ce.close_sz else 0,
             ce.fees_on_close)
            for lot in coin_lots
            for ce in lot.close_events
            if ce.close_time.year == tax_year and not ce.is_liquidation
        ], key=lambda x: x[0])

        if not closes:
            continue

        # Build basis pool sorted by open_time (unlock as closes advance in time)
        opens_by_time = sorted([
            (lot.open_time, lot.open_sz, lot.cost_basis / lot.open_sz if lot.open_sz else 0)
            for lot in coin_lots
            if lot.open_sz > 0
        ], key=lambda x: x[0])  # sorted by open_time ascending

        # Heap-based O(n log n) matching:
        # - available_heap: max-heap by basis/unit (negate for Python min-heap)
        #   entries: (-bpu, remaining_sz)
        # - As we advance through closes in time order, unlock opens whose
        #   open_time ≤ close_time using a pointer.
        available_heap: list = []
        open_idx = 0
        specid_gl = 0.0

        for close_time, close_sz, proceeds_per_unit, fees in closes:
            # Unlock lots that were open before this close
            while open_idx < len(opens_by_time) and opens_by_time[open_idx][0] <= close_time:
                ot, sz, bpu = opens_by_time[open_idx]
                if sz > 1e-9:
                    heapq.heappush(available_heap, (-bpu, sz))  # max-heap: negate bpu
                open_idx += 1

            to_close = close_sz
            partial: list = []  # lots partially consumed this close

            while available_heap and to_close > 1e-9:
                neg_bpu, avail_sz = heapq.heappop(available_heap)
                bpu = -neg_bpu
                matched = min(to_close, avail_sz)
                fee_chunk = (fees * matched / close_sz) if close_sz > 1e-9 else 0.0
                specid_gl += (proceeds_per_unit - bpu) * matched - fee_chunk
                to_close -= matched
                remaining = avail_sz - matched
                if remaining > 1e-9:
                    partial.append((-bpu, remaining))

            # Push back unused portions
            for item in partial:
                heapq.heappush(available_heap, item)

        savings = fifo_coin - specid_gl  # positive = SpecID produces lower G/L (better)
        if abs(savings) > 1.0:
            by_coin[coin] = {
                "fifo":    round(fifo_coin, 2),
                "specid":  round(specid_gl, 2),
                "savings": round(savings, 2),
            }

    specid_total = fifo_total - sum(v["savings"] for v in by_coin.values())
    total_savings = fifo_total - specid_total
    tax_savings   = total_savings * ordinary_rate

    return SpecIDVsFIFOResult(
        tax_year=tax_year,
        fifo_net_gl=round(fifo_total, 2),
        specid_net_gl=round(specid_total, 2),
        specid_savings=round(total_savings, 2),
        specid_tax_savings=round(tax_savings, 2),
        by_coin=by_coin,
    )


# ── Run directly for smoke test ────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.ingestion.fill_parser import load_fills
    from src.ledger.lot_ledger import LotLedger

    path = sys.argv[1] if len(sys.argv) > 1 else "data/hyperliquid_trades_full.csv"
    print(f"Loading: {path}")
    perp, spot = load_fills(path)
    ledger = LotLedger()
    ledger.process_fills(perp)

    # Quick check: are any lots still open?
    open_coins = [c for c, lots in ledger.open_lots.items() if lots]
    print(f"Coins with open lots: {open_coins}")

    if not open_coins:
        print("No open positions to analyze (all lots closed by end of data).")
        print("Running on whale data instead...")
        sys.exit(0)

    engine = SpecIDEngine(ledger)
    report = engine.analyze()
    engine.print_summary(report)
