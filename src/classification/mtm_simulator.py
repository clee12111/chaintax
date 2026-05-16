"""
mtm_simulator.py

§475(f) Mark-to-Market Election Simulator.

§475(f) allows securities traders (and, by IRS guidance, commodities traders
including crypto if properly structured) to elect mark-to-market accounting.
Under MTM:
  - All open positions are deemed sold at FMV on Dec 31
  - All gains and losses — realized AND unrealized — are ORDINARY income/loss
  - No $3,000/year capital loss cap
  - No wash sale rules (§1091 doesn't apply to §475 traders)
  - No short-term vs long-term distinction

KEY LIMITATION: The §475(f) election is PROSPECTIVE ONLY.
It must be filed with the tax return (or extension) for the PRIOR year.
For 2025, the election window closed April 15, 2025.
This simulator shows the HYPOTHETICAL impact — useful for planning 2026.

Qualification: The taxpayer must be a "trader in securities" — active trading,
frequent, substantial, regular. High-volume perpetual futures traders often
qualify. No bright-line test; partner judgment required.

Output:
  MTMResult comparing current capital treatment to hypothetical §475 treatment.
  Includes estimated tax savings/cost differential.

Usage:
    from src.classification.mtm_simulator import MTMSimulator
    sim = MTMSimulator(form_8949_df, perp_fills, spot_fills, tax_year=2025)
    result = sim.simulate()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


# ── Tax rate assumptions ───────────────────────────────────────────────────────
ORDINARY_RATE    = 0.37    # top federal ordinary income rate
ST_CAP_RATE      = 0.37    # short-term cap gains = ordinary rate
LT_CAP_RATE      = 0.238   # 20% LTCG + 3.8% NIIT
CAP_LOSS_CAP     = 3_000   # §1211 annual cap against ordinary income


@dataclass
class MTMResult:
    """Comparison of current capital treatment vs hypothetical §475(f) MTM."""
    tax_year: int

    # Current (capital gains) treatment
    current_st_gain_loss:   float   # from Form 8949 short-term
    current_lt_gain_loss:   float   # from Form 8949 long-term
    current_total_gl:       float
    current_deductible:     float   # actual deductible amount this year (capped at $3K if loss)
    current_tax_impact:     float   # estimated tax on/from realized events
    capital_loss_carryforward: float  # amount that carries forward (if negative)

    # §475(f) hypothetical treatment
    mtm_ordinary_gl:        float   # all gains/losses treated as ordinary
    mtm_tax_impact:         float   # estimated tax under §475
    mtm_vs_current_delta:   float   # positive = §475 is BETTER (saves tax)

    # Trading activity metrics (qualification evidence)
    total_trades:           int
    trading_days:           int
    avg_trades_per_day:     float
    likely_qualifies:       bool    # rough heuristic: >100 trades/year + substantial

    # Narrative
    recommendation:         str = ""
    caveat:                 str = ""

    @property
    def election_deadline_note(self) -> str:
        return (
            f"§475(f) election for {self.tax_year + 1} must be filed by "
            f"April 15, {self.tax_year + 1} (with the {self.tax_year} return or extension)."
        )


class MTMSimulator:
    """
    Simulates §475(f) MTM treatment using realized G/L from Form 8949.

    Note: A full MTM simulation also requires marking open positions at year-end.
    Without year-end prices, this simulator works from realized G/L only —
    i.e., it shows the character (ordinary vs capital) difference on the
    already-realized positions, which is the primary driver for active traders.
    """

    def __init__(
        self,
        form_8949_df: pd.DataFrame,
        perp_fills: pd.DataFrame,
        spot_fills: Optional[pd.DataFrame] = None,
        tax_year: int = 2025,
        year_end_prices: Optional[dict[str, float]] = None,
    ):
        self.form_8949  = form_8949_df
        self.perp       = perp_fills
        self.spot       = spot_fills if spot_fills is not None else pd.DataFrame()
        self.tax_year   = tax_year
        self.ye_prices  = year_end_prices or {}  # {coin: price} — optional MTM of open lots

    def simulate(self) -> MTMResult:
        df = self.form_8949
        if df.empty:
            return self._empty_result()

        # ── Realized G/L from Form 8949 ───────────────────────────────────────
        short_gl = float(df[df["term"] == "SHORT"]["gain_loss"].sum()) if "term" in df.columns \
                   else float(df["gain_loss"].sum())
        long_gl  = float(df[df["term"] == "LONG"]["gain_loss"].sum()) if "term" in df.columns \
                   else 0.0
        total_gl = short_gl + long_gl

        # Current tax impact
        if total_gl >= 0:
            current_tax   = short_gl * ST_CAP_RATE + long_gl * LT_CAP_RATE
            deductible    = total_gl
            carryforward  = 0.0
        else:
            # Net loss: only $3,000/yr deductible against ordinary income
            deductible    = -CAP_LOSS_CAP  # the deduction (negative = reduces income)
            carryforward  = total_gl + CAP_LOSS_CAP  # remainder (negative)
            current_tax   = deductible * ORDINARY_RATE  # tax savings from the $3K deduction

        # ── §475 hypothetical ─────────────────────────────────────────────────
        # Under §475: all realized G/L is ordinary. No $3K cap.
        mtm_ordinary_gl = total_gl  # same dollar amount, different character
        mtm_tax         = mtm_ordinary_gl * ORDINARY_RATE  # all at ordinary rate
        delta           = current_tax - mtm_tax  # positive = §475 is better for the taxpayer
        # (current_tax is a savings if negative; mtm_tax is a bigger savings if more negative)
        # Re-sign for clarity: delta = additional tax benefit of §475 over current
        delta = mtm_tax - current_tax  # negative = §475 reduces tax more (beneficial)

        # ── Trading activity metrics ───────────────────────────────────────────
        all_fills = pd.concat([
            self.perp[["time_dt"]],
            self.spot[["time_dt"]] if not self.spot.empty else pd.DataFrame(),
        ]).dropna()
        all_fills = all_fills[all_fills["time_dt"].dt.year == self.tax_year]
        total_trades  = len(df)
        trading_days  = all_fills["time_dt"].dt.date.nunique() if not all_fills.empty else 0
        avg_per_day   = total_trades / max(trading_days, 1)
        # Rough qualification heuristic: >200 trades, >100 trading days
        likely_qualifies = total_trades >= 200 and trading_days >= 100

        # ── Narrative ─────────────────────────────────────────────────────────
        if total_gl < 0:
            # Loss scenario: §475 is almost always better for large losses
            benefit_usd = abs(delta)
            recommendation = (
                f"§475(f) election would convert ${abs(total_gl):,.0f} of capital loss "
                f"into ordinary loss, fully deductible in {self.tax_year}. "
                f"Under current treatment, only ${CAP_LOSS_CAP:,} is deductible this year "
                f"(${abs(carryforward):,.0f} carries forward). "
                f"Estimated additional tax benefit: ~${benefit_usd:,.0f} at {ORDINARY_RATE:.0%} rate."
            )
        else:
            recommendation = (
                f"With net gain of ${total_gl:,.0f}, §475 election would have INCREASED "
                f"tax by treating all gains as ordinary income. Not recommended in gain years "
                f"unless long-term capital gain rates are not available."
            )

        caveat = (
            f"§475(f) election for {self.tax_year} is PAST (window closed April 15, {self.tax_year}). "
            f"This analysis is for planning purposes. "
            f"For {self.tax_year + 1}, election must be filed with the {self.tax_year} return by "
            f"April 15, {self.tax_year + 1}. "
            f"Qualification as 'trader in securities' requires partner analysis."
        )

        return MTMResult(
            tax_year=self.tax_year,
            current_st_gain_loss=short_gl,
            current_lt_gain_loss=long_gl,
            current_total_gl=total_gl,
            current_deductible=deductible,
            current_tax_impact=current_tax,
            capital_loss_carryforward=carryforward,
            mtm_ordinary_gl=mtm_ordinary_gl,
            mtm_tax_impact=mtm_tax,
            mtm_vs_current_delta=delta,
            total_trades=total_trades,
            trading_days=trading_days,
            avg_trades_per_day=round(avg_per_day, 1),
            likely_qualifies=likely_qualifies,
            recommendation=recommendation,
            caveat=caveat,
        )

    def _empty_result(self) -> MTMResult:
        return MTMResult(
            tax_year=self.tax_year,
            current_st_gain_loss=0, current_lt_gain_loss=0, current_total_gl=0,
            current_deductible=0, current_tax_impact=0, capital_loss_carryforward=0,
            mtm_ordinary_gl=0, mtm_tax_impact=0, mtm_vs_current_delta=0,
            total_trades=0, trading_days=0, avg_trades_per_day=0, likely_qualifies=False,
        )
