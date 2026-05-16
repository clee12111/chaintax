"""
flagged_report.py

Generates the partner-ready flagged items report CSV.

This is the primary output for senior tax review. It surfaces every contested
position with conservative vs moderate treatments, the dollar differential,
and a recommended partner action — compressing 15–30 hours of review to 1–2.

What goes into the flagged report:
  1. Liquidations       — always flagged regardless of dollar amount
  2. Funding (per coin) — flagged if |net payment| > $500 for the tax year
  3. Spot unknowns      — flagged if basis is unknown (no open lot found)

What does NOT go into the flagged report:
  - Routine spot gains/losses with known basis (go to form_8949.py instead)
  - Funding under $500 net/coin (auto-classified conservative)

Output CSV schema (CCH/Lacerte partner review format):
  item_id, transaction_id, item_type, coin, amount_usd,
  conservative_treatment, conservative_tax_impact,
  moderate_treatment, moderate_tax_impact,
  differential, authority_conservative, authority_moderate,
  risk_level, memo_required, form_8275_recommended,
  partner_action, inference_method

Usage:
    python -m src.output.flagged_report
    (reads data/processed/ files, writes output/flagged_report_YYYY.csv)
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion.fill_parser import load_fills
from src.ingestion.funding_parser import load_funding
from src.ledger.lot_ledger import LotLedger
from src.classification.funding_classifier import FundingClassifier
from src.classification.liquidation_classifier import LiquidationClassifier
from src.classification.spot_classifier import SpotClassifier
from src.classification.straddle_detector import StraddleDetector
from src.classification.mtm_simulator import MTMSimulator
from src.ledger.specid_engine import simulate_fifo_vs_specid

OUTPUT_DIR = Path("output")
TAX_YEAR = 2025


# ── Row builder helpers ────────────────────────────────────────────────────────

def _row(
    item_id: str,
    transaction_id: str,
    item_type: str,
    coin: str,
    amount_usd: float,
    conservative_treatment: str,
    conservative_tax_impact: str,
    moderate_treatment: str,
    moderate_tax_impact: str,
    differential: float,
    authority_conservative: str,
    authority_moderate: str,
    risk_level: str,
    memo_required: bool,
    form_8275_recommended: bool,
    partner_action: str,
    inference_method: str,
    **extra,               # optional extra fields (e.g. aggressive_treatment for funding)
) -> dict:
    base = {
        "item_id":                  item_id,
        "transaction_id":           transaction_id,
        "item_type":                item_type,
        "coin":                     coin,
        "amount_usd":               round(amount_usd, 2),
        "conservative_treatment":   conservative_treatment,
        "conservative_tax_impact":  conservative_tax_impact,
        "moderate_treatment":       moderate_treatment,
        "moderate_tax_impact":      moderate_tax_impact,
        "differential":             round(differential, 2),
        "authority_conservative":   authority_conservative,
        "authority_moderate":       authority_moderate,
        "risk_level":               risk_level,
        "memo_required":            memo_required,
        "form_8275_recommended":    form_8275_recommended,
        "partner_action":           partner_action,
        "inference_method":         inference_method,
    }
    base.update(extra)
    return base


# ── Liquidation rows ───────────────────────────────────────────────────────────

def _liquidation_rows(
    ledger: LotLedger,
    perp: pd.DataFrame,
    tax_year: int,
    manually_flagged_closes: list | None = None,
) -> list[dict]:
    """
    Flagged rows for:
      1. True ADL events (is_liquidation=True) → HIGH risk
      2. Voluntary closes within 5 min before an ADL → PRE_LIQUIDATION_CLOSE, MEDIUM risk

    ADL events are aggregated by (coin, date, cascade) to avoid thousands of rows.
    Pre-liq closes are aggregated by (coin, adl_date).
    """
    from src.classification.liquidation_classifier import LiquidationClassifier
    from datetime import timezone

    flags = manually_flagged_closes or [
        ("XPL", datetime(2025, 10, 11, 18, 25, 2, tzinfo=timezone.utc))
    ]

    classifier = LiquidationClassifier(
        ledger, perp,
        tax_year=tax_year,
        manually_flagged_closes=flags,
    )
    liq_class = classifier.classify()

    if not liq_class.results:
        return []

    # Group by (coin, date, cascade_type) to avoid flooding the report
    # with hundreds of lot-level rows for one position.
    groups: dict[tuple, list] = {}
    for r in liq_class.results:
        date_key = r.close_time.strftime("%Y-%m-%d")
        cascade_key = r.cascade_tag.tag_type if r.cascade_tag else "NONE"
        key = (r.coin, date_key, cascade_key)
        groups.setdefault(key, []).append(r)

    rows = []
    for (coin, date_str, cascade_key), group in sorted(groups.items()):
        total_conservative = sum(r.conservative_loss for r in group)
        total_moderate = sum(r.moderate_loss for r in group)
        differential = abs(total_conservative - total_moderate)
        lot_count = len(group)
        term = group[0].conservative_term if group else "SHORT_TERM"

        cascade_note = ""
        if cascade_key != "NONE":
            cascade_note = f" [{cascade_key}]"

        txn_id = f"LIQ_{coin}_{date_str.replace('-','')}"

        form_8275 = differential >= 500 or True  # always recommend for liquidations

        if total_conservative == total_moderate:
            mark_note = " (mark price unavailable — conservative = fill price; provide mark price to quantify differential)"
        else:
            mark_note = ""

        con_abs = abs(total_conservative)
        mod_abs = abs(total_moderate)
        rows.append(_row(
            item_id=f"FLAG_{str(uuid.uuid4())[:8].upper()}",
            transaction_id=txn_id,
            item_type=f"LIQUIDATION{cascade_note}",
            coin=coin,
            amount_usd=mod_abs,
            conservative_treatment=(
                f"Capital loss ${con_abs:,.2f} ({term.replace('_',' ').title()})"
            ),
            conservative_tax_impact=(
                f"${con_abs:,.2f} capital loss. "
                f"Short-term losses offset short-term gains first; "
                f"net capital loss limited to $3,000/yr against ordinary income; "
                f"remainder carries forward.{mark_note}"
            ),
            moderate_treatment=f"Ordinary loss ${mod_abs:,.2f} under §165(c)(2)",
            moderate_tax_impact=(
                f"${mod_abs:,.2f} ordinary loss fully deductible against all income "
                f"(wages, business income, etc.). Much more valuable for HNW clients. "
                f"Requires Form 8275 + position memo."
            ),
            differential=differential,
            authority_conservative="§1001, §1211, §1212; Rev. Rul. 93-80",
            authority_moderate="§165(c)(2); Cornish v. Commissioner; economic substance doctrine",
            risk_level="HIGH",
            memo_required=True,
            form_8275_recommended=form_8275,
            partner_action=(
                "REQUIRED — select capital (conservative) or ordinary (moderate) treatment. "
                "If moderate elected, prepare position memo and attach Form 8275."
            ),
            inference_method=f"Direct API fill data; {lot_count} lot(s) closed",
        ))

    # ── Pre-liquidation close rows (MEDIUM) ──────────────────────────────────
    for plc in liq_class.pre_liq_closes:
        cascade_note = f" [{plc.cascade_tag.tag_type}]" if plc.cascade_tag else ""
        adl_date_str = plc.adl_time.strftime("%Y-%m-%d")
        txn_id = f"PRE_LIQ_{plc.coin}_{adl_date_str.replace('-','')}"
        rows.append(_row(
            item_id=f"FLAG_{str(uuid.uuid4())[:8].upper()}",
            transaction_id=txn_id,
            item_type=f"PRE_LIQUIDATION_CLOSE{cascade_note}",
            coin=plc.coin,
            amount_usd=abs(plc.total_pnl),
            conservative_treatment=(
                f"Capital loss ~${abs(plc.total_pnl):,.2f} (voluntary close before ADL)"
            ),
            conservative_tax_impact=(
                f"~${abs(plc.total_pnl):,.2f} capital loss. {plc.close_count} voluntary close(s) "
                f"within 5 min before ADL at {plc.adl_time.strftime('%H:%M UTC')}. "
                f"Treated as normal §1001 capital loss. Safer default."
            ),
            moderate_treatment=(
                f"Ordinary loss ~${abs(plc.total_pnl):,.2f} under §165(c)(2) — "
                f"coerced by imminent margin call"
            ),
            moderate_tax_impact=(
                f"~${abs(plc.total_pnl):,.2f} ordinary loss if partner can demonstrate "
                f"closes were economically coerced by margin call pressure. "
                f"Weaker authority than true ADL. Requires partner judgment + Form 8275."
            ),
            # Differential: ordinary vs capital loss in a GAIN year is minimal
            # (capital losses fully absorbed against gains at same rate).
            # Primary residual difference = §1411 NIIT (3.8%): ordinary losses
            # reduce NII differently than capital losses. Use 5% as conservative estimate.
            differential=abs(plc.total_pnl) * 0.05,
            authority_conservative="§1001; Rev. Rul. 93-80",
            authority_moderate="§165(c)(2); coercion argument — partner must document",
            risk_level="MEDIUM",
            memo_required=False,
            form_8275_recommended=True,
            partner_action=(
                "REVIEW: Determine if these voluntary closes were economically coerced by "
                "imminent margin call. If yes, §165(c)(2) argument may apply — prepare "
                "supporting facts memo. Otherwise, report as capital loss on Form 8949."
            ),
            inference_method=(
                f"{plc.close_count} voluntary close(s) within 5 min before ADL; "
                f"closedPnl from API fills; cascade: {plc.cascade_tag.tag_type if plc.cascade_tag else 'none'}"
            ),
        ))

    return rows


# ── Funding rows ───────────────────────────────────────────────────────────────

def _funding_rows(
    ledger: LotLedger,
    funding: pd.DataFrame,
    tax_year: int,
) -> list[dict]:
    """One flagged row per coin with |net funding| > $500 in the tax year."""
    classifier = FundingClassifier(
        ledger, funding, tax_year=tax_year, apply_moderate_adjustments=False
    )
    result = classifier.classify()

    rows = []
    for cr in result.coin_results:
        if not cr.requires_flag:
            continue

        txn_id = f"FUND_{cr.coin}_{tax_year}"

        paid_abs = abs(cr.total_paid)       # total_paid is stored negative; abs for display
        recv_abs = abs(cr.total_received)

        if cr.net_payment < 0:
            # Net paid — most common case (long in high-funding environment)
            con_impact = (
                f"${paid_abs:,.2f} deductible as investment expense under §163(d). "
                f"Deduction capped at net investment income — may be partially suspended "
                f"if client has low investment income in {tax_year}. Excess carries forward."
            )
            mod_impact = (
                f"${paid_abs:,.2f} increases cost basis of open lots "
                f"(no §163(d) cap). Recognized as larger capital loss at close. "
                f"Deferred but uncapped — moderate is equal or better than conservative."
            )
            con_treatment = f"§163(d) investment expense deduction  ${paid_abs:,.2f}"
            mod_treatment = f"Basis increase ${paid_abs:,.2f} on open perp lots (deferred)"
        else:
            # Net received — conservative recognizes income now; moderate defers via basis
            con_impact = (
                f"${recv_abs:,.2f} recognized as investment income in {tax_year}. "
                f"Included in net investment income for §163(d) calculation."
            )
            mod_impact = (
                f"${recv_abs:,.2f} reduces cost basis of open lots (deferred). "
                f"Recognized as smaller capital gain at close — avoids current-year income inclusion."
            )
            con_treatment = f"Investment income ${recv_abs:,.2f} recognized in {tax_year} under §61"
            mod_treatment = f"Basis decrease ${recv_abs:,.2f} on open perp lots (deferred)"

        # Differential: max of (con vs mod) and (agg vs con)
        # Con vs mod is a timing difference; agg vs con is the §163(d) suspension risk
        con_mod_diff = abs(cr.net_payment) * 0.37   # rough 37% rate on suspended deduction
        agg_con_diff = cr.aggressive_vs_conservative_delta
        best_diff = max(con_mod_diff, agg_con_diff)

        rows.append(_row(
            item_id=f"FLAG_{str(uuid.uuid4())[:8].upper()}",
            transaction_id=txn_id,
            item_type="FUNDING_PAYMENT",
            coin=cr.coin,
            amount_usd=abs(cr.net_payment),
            conservative_treatment=con_treatment,
            conservative_tax_impact=con_impact,
            moderate_treatment=mod_treatment,
            moderate_tax_impact=mod_impact,
            differential=best_diff,
            authority_conservative="§163(d); §61; Rev. Rul. 78-149",
            authority_moderate="Economic substance doctrine; §1012 cost basis",
            risk_level=cr.risk_level,
            memo_required=(cr.risk_level == "HIGH"),
            form_8275_recommended=(abs(cr.net_payment) >= 5000),
            partner_action=(
                "SELECT TREATMENT: (A) §163(d) investment expense — verify net investment "
                "income is sufficient to absorb deduction; or (B) basis adjustment — no cap, "
                "deferred to close; or (C) §165(c)(2) ordinary expense — most aggressive, "
                "no Form 8275 precedent. Recommend (B) for HNW clients."
            ),
            inference_method=f"{cr.event_count} funding events; API data",
            # Aggressive scenario extra fields
            aggressive_treatment=cr.aggressive_treatment,
            aggressive_tax_impact=cr.aggressive_tax_impact,
            aggressive_delta=round(agg_con_diff, 2),
        ))

    return rows


# ── Unknown basis rows ─────────────────────────────────────────────────────────

def _unknown_basis_rows(
    spot_ledger: LotLedger,
    spot: pd.DataFrame,
    tax_year: int,
) -> list[dict]:
    """
    Flags spot disposal events where basis is unknown (position opened before
    the CSV export window — prior-year carryover basis required).
    """
    rows = []

    # Unmatched sells: in the ledger warnings, group by coin
    unknown: dict[str, int] = {}
    for w in spot_ledger.warnings:
        # Warning format includes coin name
        for part in w.split():
            # Look for "for COIN:" pattern
            pass
        # Simpler: parse "for {coin}" from warning string
        if "for " in w:
            after = w.split("for ")[1]
            coin = after.split()[0].rstrip(":")
            unknown[coin] = unknown.get(coin, 0) + 1

    for coin, count in sorted(unknown.items()):
        rows.append(_row(
            item_id=f"FLAG_{str(uuid.uuid4())[:8].upper()}",
            transaction_id=f"SPOT_UNKNOWN ({coin})",
            item_type="SPOT_UNKNOWN_BASIS",
            coin=coin,
            amount_usd=0.0,  # dollar impact unknown until basis established
            conservative_treatment="FIFO basis from prior-year carryover required",
            conservative_tax_impact=(
                f"{count} disposal event(s) for {coin} have no matching open lot in the export window. "
                f"Basis unknown — consult prior-year return or request full history from Hyperliquid."
            ),
            moderate_treatment="Same as conservative — basis must be established before classification",
            moderate_tax_impact="Cannot calculate until prior-year basis provided.",
            differential=0.0,
            authority_conservative="§1001; §1012; Reg. §1.1012-1",
            authority_moderate="N/A until basis established",
            risk_level="MEDIUM",
            memo_required=False,
            form_8275_recommended=False,
            partner_action=(
                f"OBTAIN PRIOR-YEAR BASIS for {coin} — {count} unmatched disposal(s). "
                f"Request full transaction history from Hyperliquid or use prior return."
            ),
            inference_method="Ledger warning: close without matching open lot",
        ))

    return rows


# ── Straddle rows ─────────────────────────────────────────────────────────────

def _straddle_rows(
    perp: pd.DataFrame,
    spot: pd.DataFrame,
    tax_year: int,
) -> list[dict]:
    """One flagged row per detected straddle (or correlated pair)."""
    detector = StraddleDetector(perp, spot if not spot.empty else None, tax_year=tax_year)
    result   = detector.detect()
    rows = []
    for r in result.results:
        # Skip correlated-pair stradddles — weakest §1092 argument; generates noise
        # because deferred exposure proxies off whichever correlated coin had the big move.
        if r.straddle_type == "CORRELATED_STRADDLE":
            continue
        if r.straddle_type == "SAME_COIN_STRADDLE":
            con_treatment = f"§1092 straddle — loss on {r.coin_long} leg deferred"
            con_impact    = (
                f"Loss deferred to extent of unrecognized gain on offsetting leg. "
                f"§1092 straddle rules apply — net loss may not be currently deductible."
            )
            mod_treatment = "Argue positions not 'offsetting' — limited authority for crypto perps"
            mod_impact    = (
                f"If taxpayer can show positions were not entered as offsets, §1092 may not apply. "
                f"Very difficult to sustain without strong economic substance argument."
            )
            authority_con = "§1092; Reg. §1.1092(b)-1T"
            authority_mod = "§1092(c)(2)(A) — requires 'offsetting' positions; fact-dependent"
        elif r.straddle_type == "SPOT_VS_PERP_STRADDLE":
            con_treatment = f"§1092 straddle — long {r.coin_long} spot + short perp"
            con_impact    = (
                f"Long spot + short perp in same coin = classic §1092 straddle. "
                f"Loss on either leg deferred to extent of gain on offsetting leg. "
                f"Notice 2003-54 analogous authority."
            )
            mod_treatment = "Separate asset classes argument (spot vs derivative)"
            mod_impact    = (
                f"Taxpayer may argue that spot and perpetual futures are not 'substantially "
                f"identical' positions. Weak argument — IRS typically looks through to underlying. "
                f"Requires Form 8275 + detailed analysis."
            )
            authority_con = "§1092; Notice 2003-54; Rev. Rul. 78-182"
            authority_mod = "§1092(c)(2) — 'substantially similar or related' — fact-dependent"
        else:  # CORRELATED_STRADDLE
            con_treatment = f"Potential §1092 straddle — long {r.coin_long} + short {r.coin_short}"
            con_impact    = (
                f"Correlated crypto assets may be 'substantially similar or related' under §1092(c). "
                f"If so, losses deferred. Fact-intensive analysis required."
            )
            mod_treatment = "Distinct assets — §1092 does not apply"
            mod_impact    = (
                f"BTC and ETH (or other pairs) may be distinct enough that §1092 does not apply. "
                f"Better argument than same-coin straddle, but not settled law."
            )
            authority_con = "§1092(c)(2) — 'substantially similar or related'"
            authority_mod = "No direct authority; partner judgment required"

        rows.append(_row(
            item_id=f"FLAG_{str(uuid.uuid4())[:8].upper()}",
            transaction_id=f"STRADDLE_{r.coin_long}_{r.coin_short}_{tax_year}",
            item_type=f"STRADDLE_{r.straddle_type}",
            coin=f"{r.coin_long}/{r.coin_short}",
            amount_usd=r.deferred_loss_exposure,
            conservative_treatment=con_treatment,
            conservative_tax_impact=con_impact,
            moderate_treatment=mod_treatment,
            moderate_tax_impact=mod_impact,
            differential=r.deferred_loss_exposure * 0.37,
            authority_conservative=authority_con,
            authority_moderate=authority_mod,
            risk_level=r.risk_level,
            memo_required=(r.risk_level == "HIGH"),
            form_8275_recommended=True,
            partner_action=(
                f"REVIEW {r.overlap_days}-day overlap ({r.overlap_start.strftime('%Y-%m-%d')} to "
                f"{r.overlap_end.strftime('%Y-%m-%d') if r.overlap_end else 'open'}). "
                f"Determine if §1092 straddle rules apply. If yes, identify deferred losses "
                f"and prepare disclosure."
            ),
            inference_method=(
                f"Position overlap detected: {r.description}; "
                f"{r.overlap_days} day(s); type: {r.straddle_type}"
            ),
        ))
    return rows


# ── §475(f) MTM rows ──────────────────────────────────────────────────────────

def _mtm_rows(
    form_8949_df: pd.DataFrame,
    perp: pd.DataFrame,
    spot: pd.DataFrame,
    tax_year: int,
) -> list[dict]:
    """
    One flagged row if §475(f) election would materially benefit the client.
    Only generated when net G/L is negative (loss year) — gain years rarely benefit.
    """
    if form_8949_df.empty:
        return []

    sim    = MTMSimulator(form_8949_df, perp, spot, tax_year=tax_year)
    result = sim.simulate()

    # Only flag if: net loss AND meaningful tax benefit AND likely qualifies
    if result.current_total_gl >= 0:
        return []
    if abs(result.mtm_vs_current_delta) < 500:
        return []

    benefit = abs(result.mtm_vs_current_delta)
    qualifies_str = "likely qualifies" if result.likely_qualifies else "qualification uncertain"

    return [_row(
        item_id=f"FLAG_{str(uuid.uuid4())[:8].upper()}",
        transaction_id=f"SEC475_MTM_{tax_year}",
        item_type="SEC475_MTM_OPPORTUNITY",
        coin="ALL",
        amount_usd=abs(result.current_total_gl),
        conservative_treatment=(
            f"Current: ${abs(result.current_total_gl):,.0f} capital loss — "
            f"only ${3000:,}/yr deductible; ${abs(result.capital_loss_carryforward):,.0f} carries forward"
        ),
        conservative_tax_impact=(
            f"Net loss of ${abs(result.current_total_gl):,.0f}. "
            f"Under §1211, only $3,000/yr deductible against ordinary income. "
            f"${abs(result.capital_loss_carryforward):,.0f} capital loss carryforward."
        ),
        moderate_treatment=(
            f"§475(f) hypothetical: ${abs(result.mtm_ordinary_gl):,.0f} fully deductible "
            f"as ordinary loss — no $3K cap"
        ),
        moderate_tax_impact=(
            f"Under §475(f) MTM: entire ${abs(result.mtm_ordinary_gl):,.0f} ordinary loss "
            f"deductible in {tax_year}. Estimated additional benefit: ~${benefit:,.0f}. "
            f"Trader {qualifies_str} ({result.total_trades:,} trades, {result.trading_days} days)."
        ),
        differential=benefit,
        authority_conservative="§1211; §1212 — capital loss cap and carryforward",
        authority_moderate="§475(f); Rev. Proc. 99-17; trader-in-securities election",
        risk_level="HIGH" if benefit >= 25_000 else "MEDIUM",
        memo_required=True,
        form_8275_recommended=False,  # election-based, not a disclosure
        partner_action=(
            f"PLANNING: §475(f) election for {tax_year + 1} must be filed by April 15, "
            f"{tax_year + 1}. Analyze trader qualification ({result.total_trades:,} trades, "
            f"{result.trading_days} active days). Potential benefit: ~${benefit:,.0f}."
        ),
        inference_method=(
            f"{result.total_trades:,} Form 8949 rows; {result.trading_days} trading days; "
            f"avg {result.avg_trades_per_day} trades/day"
        ),
    )]


# ── SpecID vs FIFO rows ────────────────────────────────────────────────────────

def _specid_rows(
    ledger: LotLedger,
    form_8949_df: pd.DataFrame,
    perp: pd.DataFrame,
    tax_year: int,
) -> list[dict]:
    """
    One flagged row if SpecID would have materially improved the realized G/L.
    Only meaningful when there's a mix of high/low basis lots.
    """
    if form_8949_df.empty:
        return []

    result = simulate_fifo_vs_specid(ledger, form_8949_df, perp, tax_year=tax_year)

    if result.specid_tax_savings < 5_000:  # only flag when SpecID savings are material
        return []

    top_coins = sorted(result.by_coin.items(), key=lambda x: -x[1]["savings"])[:3]
    top_str   = "; ".join(f"{c}: ${v['savings']:,.0f}" for c, v in top_coins)
    # Apply 80% execution haircut: documenting lot IDs at time of each voluntary
    # close has real friction; 80% capture rate is a conservative realistic estimate.
    tax_sav   = round(result.specid_tax_savings * 0.80)

    return [_row(
        item_id=f"FLAG_{str(uuid.uuid4())[:8].upper()}",
        transaction_id=f"SPECID_VS_FIFO_{tax_year}",
        item_type="SPECID_OPPORTUNITY",
        coin="MULTI",
        amount_usd=abs(result.fifo_net_gl),
        conservative_treatment=(
            f"FIFO (as-executed): net G/L ${result.fifo_net_gl:,.0f}"
        ),
        conservative_tax_impact=(
            f"Realized G/L under default FIFO lot matching: ${result.fifo_net_gl:,.0f}. "
            f"All closes matched to oldest open lots first. Forced liquidations excluded."
        ),
        moderate_treatment=(
            f"SpecID (voluntary closes only): ~${tax_sav:,.0f} tax savings available "
            f"for {tax_year + 1}"
        ),
        moderate_tax_impact=(
            f"PLANNING ITEM — SpecID cannot be applied retroactively to {tax_year}. "
            f"Simulation excludes forced liquidations (SpecID requires taxpayer lot identification). "
            f"Voluntary closes only: ${result.specid_savings:,.0f} G/L improvement, "
            f"~${tax_sav:,.0f} tax savings at 37%. Top coins: {top_str}."
        ),
        differential=tax_sav,
        authority_conservative="§1012; FIFO default",
        authority_moderate="Rev. Proc. 2010-25; Reg. §1.1012-1(c) — SpecID election",
        risk_level="HIGH" if tax_sav >= 25_000 else "MEDIUM",
        memo_required=False,
        form_8275_recommended=False,
        partner_action=(
            f"PLANNING: Elect SpecID for {tax_year + 1} to capture ~${tax_sav:,.0f} in tax savings. "
            f"Election required at time of each sale. "
            f"Top coins: {', '.join(c for c, _ in top_coins)}."
        ),
        inference_method=(
            f"Retrospective simulation (voluntary closes only, liquidations excluded): "
            f"FIFO vs maximize-loss SpecID on {len(result.by_coin)} coin(s)"
        ),
    )]


# ── Main report builder ────────────────────────────────────────────────────────

def build_flagged_report(
    trades_path: str,
    funding_path: str,
    tax_year: int = TAX_YEAR,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Runs the full pipeline and writes the flagged items report CSV.

    Returns the report DataFrame (also written to output/).
    """
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ── Load and process data ─────────────────────────────────────────────────
    print(f"Loading fills: {trades_path}")
    perp, spot = load_fills(trades_path)

    print("Processing perp fills through lot ledger...")
    perp_ledger = LotLedger()
    perp_ledger.process_fills(perp)

    print("Processing spot fills through lot ledger...")
    spot_ledger = LotLedger()
    spot_ledger.process_fills(spot, source="SPOT")

    print(f"Loading funding: {funding_path}")
    funding = load_funding(funding_path)

    # ── Build flagged rows ────────────────────────────────────────────────────
    print("Classifying liquidations...")
    liq_rows = _liquidation_rows(perp_ledger, perp, tax_year)

    print("Classifying funding...")
    fund_rows = _funding_rows(perp_ledger, funding, tax_year)

    print("Checking spot unknown basis...")
    basis_rows = _unknown_basis_rows(spot_ledger, spot, tax_year)

    all_rows = liq_rows + fund_rows + basis_rows

    if not all_rows:
        print("No flagged items found.")
        return pd.DataFrame()

    report = pd.DataFrame(all_rows)

    # Sort: HIGH first, then by differential descending
    risk_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    report["_risk_sort"] = report["risk_level"].map(risk_order).fillna(3)
    report = report.sort_values(["_risk_sort", "differential"], ascending=[True, False])
    report = report.drop(columns=["_risk_sort"]).reset_index(drop=True)

    # Write output
    if output_path is None:
        output_path = str(OUTPUT_DIR / f"flagged_report_{tax_year}.csv")

    report.to_csv(output_path, index=False)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"FLAGGED ITEMS REPORT — Tax Year {tax_year}")
    print(f"{'='*55}")
    print(f"Total flagged items:  {len(report)}")
    print(f"  Liquidations:       {len(liq_rows)}")
    print(f"  Funding:            {len(fund_rows)}")
    print(f"  Unknown basis:      {len(basis_rows)}")
    print(f"\nRisk breakdown:")
    for risk in ["HIGH", "MEDIUM", "LOW"]:
        count = len(report[report["risk_level"] == risk])
        if count:
            print(f"  {risk}: {count}")
    print(f"\nForm 8275 recommended: {report['form_8275_recommended'].sum()} items")
    print(f"Memo required:         {report['memo_required'].sum()} items")

    high_diff = report[report["differential"] > 0].nlargest(5, "differential")
    if len(high_diff) > 0:
        print(f"\nTop items by dollar differential:")
        for _, r in high_diff.iterrows():
            print(f"  {r['coin']:<8} {r['item_type']:<25} differential: ${r['differential']:>12,.2f}")

    print(f"\nReport saved: {output_path}")
    return report


# ── Run directly ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    trades = "data/hyperliquid_trades_full.csv"
    funding = "data/hyperliquid_funding_full.csv"

    if len(sys.argv) > 2:
        trades = sys.argv[1]
        funding = sys.argv[2]

    build_flagged_report(trades, funding, tax_year=TAX_YEAR)
