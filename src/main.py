"""
src/main.py — ChainTax Pipeline Runner

Runs the full classification pipeline for one client and writes:
  output/{client}/{year}/flagged_report_{year}.csv
  output/{client}/{year}/form_8949_{year}.csv          (moderate, canonical)
  output/{client}/{year}/form_8949_{year}_conservative.csv
  output/{client}/{year}/form_8949_{year}_moderate.csv
  output/{client}/{year}/form_8949_{year}_aggressive.csv
  output/{client}/{year}/treatment_comparison_{year}.csv
  output/{client}/{year}/{client}_ChainTax_Report_{year}.pdf  (with --pdf/--full)
  postprocess/fees/{client}_fees.csv                          (with --full, skip with --no-fees)
  postprocess/fees/{client}_fees_summary.txt                  (with --full, skip with --no-fees)

Input:  data/processed/{client}/perp_fills.csv
        data/processed/{client}/spot_fills.csv
        data/processed/{client}/funding.csv

Usage:
  python -m src.main trader
  python -m src.main trader --full
  python -m src.main wynn --full --no-fees

Options:
  --year        Tax year to report (default: 2025)
  --pdf         Generate PDF of flagged report
  --full        Run everything: flagged report + Form 8949 (all 3 treatments) + fees + PDF
  --no-fees     Skip fee extraction (postprocess/fee_extractor)
  --no-straddle Skip §1092 straddle detection
  --no-specid   Skip SpecID vs FIFO simulation
"""

import sys
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingestion.fill_parser import load_fills
from src.ingestion.funding_parser import load_funding
from src.ledger.lot_ledger import LotLedger
from src.classification.funding_classifier import FundingClassifier
from src.classification.liquidation_classifier import LiquidationClassifier
from src.classification.spot_classifier import SpotClassifier

from src.output.flagged_report import build_flagged_report
from src.output.form_8949 import build_form_8949
from src.output.pdf_export import generate_flagged_pdf

from postprocess.fee_extractor import extract_fees

from config import CLIENT_CONFIG


def run_pipeline(
    client: str,
    tax_year: int = 2025,
    generate_pdf: bool = False,
    enable_fees: bool = True,
    enable_straddle: bool = True,
    enable_specid: bool = True,
) -> None:
    """
    Loads processed data for `client` and runs the full classification pipeline.
    Auto-runs all 3 funding treatments and writes a comparison CSV.
    Moderate is the canonical form_8949_{year}.csv.
    """
    processed_dir = ROOT / "data" / "processed" / client
    output_dir    = ROOT / "output" / client / str(tax_year)

    perp_path    = processed_dir / "perp_fills.csv"
    spot_path    = processed_dir / "spot_fills.csv"
    funding_path = processed_dir / "funding.csv"

    for p in [perp_path, spot_path]:
        if not p.exists():
            print(f"ERROR: {p} not found.")
            print(f"Run first:  python -m src.ingestion.ingest_hyperliquid {client}")
            sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    config = CLIENT_CONFIG.get(client, {"manually_flagged_closes": []})

    # Compute step count for progress labels
    n_steps = 4 + (1 if enable_fees else 0) + (1 if generate_pdf else 0)
    step = [0]  # mutable so inner helpers can read current step

    def _label(title: str) -> str:
        step[0] += 1
        return f"[{step[0]}/{n_steps}] {title}"

    print(f"\n{'='*60}")
    print(f"ChainTax Pipeline — client: {client}  year: {tax_year}  (all 3 treatments)")
    print(f"{'='*60}")

    # ── [1] Flagged report ────────────────────────────────────────────────────
    print(f"\n{_label('Building flagged items report...')}")
    flagged_out = str(output_dir / f"flagged_report_{tax_year}.csv")

    flagged = _build_flagged(
        perp_path=str(perp_path),
        spot_path=str(spot_path),
        funding_path=str(funding_path) if funding_path.exists() else None,
        tax_year=tax_year,
        manually_flagged_closes=config["manually_flagged_closes"],
        output_path=flagged_out,
        enable_straddle=enable_straddle,
        enable_specid=enable_specid,
    )

    # Append EVM bridge events to flagged report (non-taxable, LOW risk)
    try:
        from postprocess.merger import get_bridge_flagged_rows, FLAGGED_COLS
        bridge_rows = get_bridge_flagged_rows(client)
        if bridge_rows:
            import csv as _csv
            with open(flagged_out, "a", newline="", encoding="utf-8") as _f:
                _w = _csv.DictWriter(_f, fieldnames=FLAGGED_COLS)
                for row in bridge_rows:
                    _w.writerow({k: row.get(k, "") for k in FLAGGED_COLS})
            print(f"  Appended {len(bridge_rows)} BRIDGE events to flagged report (non-taxable)")
    except Exception as e:
        print(f"  NOTE: Bridge rows skipped — {e}")

    # ── [2-4] Form 8949 — all 3 treatments ────────────────────────────────────
    gl_by_treatment: dict[str, dict] = {}
    form_df = None
    net_gl = st_gl = lt_gl = 0.0

    for treatment in ("conservative", "moderate", "aggressive"):
        print(f"\n{_label(f'Building Form 8949 ({treatment})...')}")
        t_out = str(output_dir / f"form_8949_{tax_year}_{treatment}.csv")
        df_t = _build_8949(
            perp_path=str(perp_path),
            spot_path=str(spot_path),
            funding_path=str(funding_path) if funding_path.exists() else None,
            tax_year=tax_year,
            funding_treatment=treatment,
            manually_flagged_closes=config["manually_flagged_closes"],
            output_path=t_out,
        )
        _net = float(df_t["gain_loss"].sum()) if df_t is not None and not df_t.empty else 0.0
        _st  = float(df_t[df_t["term"] == "SHORT"]["gain_loss"].sum()) if df_t is not None and not df_t.empty else 0.0
        _lt  = float(df_t[df_t["term"] == "LONG"]["gain_loss"].sum()) if df_t is not None and not df_t.empty else 0.0
        gl_by_treatment[treatment] = {"net_gl": _net, "st_gl": _st, "lt_gl": _lt}
        if treatment == "moderate":
            form_df = df_t
            net_gl, st_gl, lt_gl = _net, _st, _lt
            # Canonical form_8949 = moderate
            import shutil as _sh
            _sh.copy2(t_out, str(output_dir / f"form_8949_{tax_year}.csv"))

    # Write treatment comparison CSV
    _cmp_path = output_dir / f"treatment_comparison_{tax_year}.csv"
    _cmp_rows = []
    _con = gl_by_treatment.get("conservative", {})
    _mod = gl_by_treatment.get("moderate", {})
    _agg = gl_by_treatment.get("aggressive", {})
    for t, g in gl_by_treatment.items():
        _vs_con = g["net_gl"] - _con.get("net_gl", 0)
        _cmp_rows.append({
            "treatment": t,
            "net_gl":    round(g["net_gl"], 2),
            "st_gl":     round(g["st_gl"],  2),
            "lt_gl":     round(g["lt_gl"],  2),
            "vs_conservative": round(_vs_con, 2),
        })
    pd.DataFrame(_cmp_rows).to_csv(_cmp_path, index=False)
    def _delta(v): return f"({'+' if v>=0 else ''}{v:,.0f})"
    print(f"\n  Treatment comparison: {_cmp_path.name}")
    print(f"    Conservative: ${_con.get('net_gl', 0):,.0f}")
    _d_mod = _mod.get('net_gl', 0) - _con.get('net_gl', 0)
    _d_agg = _agg.get('net_gl', 0) - _con.get('net_gl', 0)
    print(f"    Moderate:     ${_mod.get('net_gl', 0):,.0f}  {_delta(_d_mod)}")
    print(f"    Aggressive:   ${_agg.get('net_gl', 0):,.0f}  {_delta(_d_agg)}")

    form_out = str(output_dir / f"form_8949_{tax_year}.csv")

    # ── [3] Fee extraction ────────────────────────────────────────────────────
    fee_summary = None
    if enable_fees:
        print(f"\n{_label('Extracting deductible fees...')}")
        try:
            fee_summary = extract_fees(client, tax_year=tax_year)
        except Exception as e:
            print(f"  WARNING: Fee extraction failed — {e}")

    # ── [N] PDF export ────────────────────────────────────────────────────────
    pdf_out         = str(output_dir / f"{client}_ChainTax_Report_{tax_year}.pdf")
    pdf_out_generic = str(output_dir / f"flagged_report_{tax_year}.pdf")

    if generate_pdf:
        print(f"\n{_label('Building flagged report PDF...')}")
        pdf_kwargs = dict(tax_year=tax_year, net_gl=net_gl, st_gl=st_gl, lt_gl=lt_gl,
                          gl_by_treatment=gl_by_treatment)
        for path in [pdf_out, pdf_out_generic]:
            try:
                generate_flagged_pdf(flagged_out, path, **pdf_kwargs)
                print(f"  Saved: {path}")
            except PermissionError as e:
                print(f"\n  ERROR: {e}")
                if path == pdf_out:
                    pdf_out = None
            except Exception as e:
                print(f"  WARNING: PDF generation failed ({Path(path).name}) — {e}")
                if path == pdf_out:
                    pdf_out = None

    # ── Final summary ─────────────────────────────────────────────────────────
    high_n     = 0
    med_n      = 0
    total_diff = 0.0
    net_gl     = 0.0
    if flagged is not None and not flagged.empty:
        high_n     = int((flagged["risk_level"] == "HIGH").sum())
        med_n      = int((flagged["risk_level"] == "MEDIUM").sum())
        total_diff = flagged["differential"].sum()
    if form_df is not None and not form_df.empty:
        net_gl = form_df["gain_loss"].sum()

    print(f"\n{'='*60}")
    print(f"Pipeline complete — {client.upper()}  |  Tax Year {tax_year}")
    print(f"{'='*60}")
    print(f"  Flagged:     {high_n} HIGH  {med_n} MEDIUM  |  ${total_diff:,.0f} differential")
    print(f"  Net G/L:     ${net_gl:,.0f}  (ST: ${st_gl:,.0f}  LT: ${lt_gl:,.0f})")

    # Fee summary block
    if fee_summary:
        exch  = fee_summary.get("exchange_total", 0)
        perp  = fee_summary.get("perp_total", 0)
        spot  = fee_summary.get("spot_total", 0)
        paid  = fee_summary.get("funding_paid", 0)
        recv  = fee_summary.get("funding_recv", 0)
        net   = fee_summary.get("net_funding", 0)
        maxd  = fee_summary.get("max_deductible", 0)
        cnt   = fee_summary.get("exchange_count", 0)
        print(f"\n  Deductible Fees ({tax_year}):")
        print(f"    Exchange fees  (§1001):     ${exch:>12,.2f}  [{cnt:,} events]")
        print(f"      Perp:                     ${perp:>12,.2f}")
        print(f"      Spot:                     ${spot:>12,.2f}")
        print(f"    Funding paid   (§163(d)):   ${paid:>12,.2f}  [conservative cap applies — verify NII]")
        print(f"    Funding recv   (income):    ${recv:>12,.2f}")
        print(f"    Net funding:                ${net:>12,.2f}")
        print(f"    ----------------------------------------")
        print(f"    Max deductible (con):       ${maxd:>12,.2f}  [exchange fees already in 8949 basis]")
    elif enable_fees:
        print(f"\n  Deductible Fees: no data")

    # Unified events summary (HL + EVM merge)
    try:
        from postprocess.merger import get_unified_summary
        u = get_unified_summary(client, tax_year)
        print(f"\n  Unified events: {u['total']:,} "
              f"(HL: {u['hl']:,} | EVM: {u['evm']:,} | Bridge: {u['bridge']} non-taxable)")
    except Exception as e:
        print(f"\n  Unified events: (run evm_parser.py first — {e})")

    print(f"\n  Output: {output_dir}")
    print(f"  {Path(flagged_out).name}")
    print(f"  {Path(form_out).name}")
    if generate_pdf and pdf_out:
        print(f"  {Path(pdf_out).name}")
        print(f"  {Path(pdf_out_generic).name}")
    if fee_summary:
        print(f"  postprocess/fees/{client}_fees.csv")
        print(f"  postprocess/fees/{client}_fees_summary.txt")
    print(f"{'='*60}")


# ── Internal pipeline helpers ──────────────────────────────────────────────────

def _load_data(perp_path: str, spot_path: str, funding_path: str | None):
    """Loads processed CSVs back into DataFrames the pipeline expects."""
    perp = pd.read_csv(perp_path, parse_dates=["time_dt"])
    spot = pd.read_csv(spot_path, parse_dates=["time_dt"])

    perp["time_dt"] = pd.to_datetime(perp["time_dt"], utc=True, format="ISO8601")
    spot["time_dt"] = pd.to_datetime(spot["time_dt"], utc=True, format="ISO8601")

    for col in ["is_open", "is_long", "is_liquidation"]:
        if col in perp.columns:
            perp[col] = perp[col].astype(bool)
    for col in ["is_open", "is_dust"]:
        if col in spot.columns:
            spot[col] = spot[col].astype(bool)

    funding = pd.DataFrame()
    if funding_path and Path(funding_path).exists():
        funding = pd.read_csv(funding_path, parse_dates=["time_dt"])
        funding["time_dt"] = pd.to_datetime(funding["time_dt"], utc=True, format="ISO8601")
        for col in ["is_paid", "is_received"]:
            if col in funding.columns:
                funding[col] = funding[col].astype(bool)

    return perp, spot, funding


def _build_flagged(
    perp_path, spot_path, funding_path,
    tax_year, manually_flagged_closes, output_path,
    enable_straddle: bool = True,
    enable_specid: bool = True,
) -> pd.DataFrame:
    """Runs flagged report from processed CSVs."""
    from src.output.flagged_report import (
        _liquidation_rows, _funding_rows, _unknown_basis_rows,
        _straddle_rows, _mtm_rows, _specid_rows,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    perp, spot, funding = _load_data(perp_path, spot_path, funding_path)

    print(f"    Loading {len(perp):,} perp fills into lot ledger...")
    perp_ledger = LotLedger()
    perp_ledger.process_fills(perp)
    spot_ledger = LotLedger()
    spot_ledger.process_fills(spot, source="SPOT")

    print("    Classifying liquidations...")
    liq_rows = _liquidation_rows(perp_ledger, perp, tax_year,
                                  manually_flagged_closes=manually_flagged_closes)
    fund_rows = []
    if not funding.empty:
        print("    Classifying funding payments...")
        fund_rows = _funding_rows(perp_ledger, funding, tax_year)
    basis_rows = _unknown_basis_rows(spot_ledger, spot, tax_year)

    print("    Building in-memory Form 8949 for simulators...")
    from src.output.form_8949 import _perp_rows as _f8949_perp, _spot_rows as _f8949_spot
    f8949_rows = _f8949_perp(perp_ledger, funding, tax_year, "moderate") + \
                 _f8949_spot(spot_ledger, spot, tax_year)
    form_8949_df = pd.DataFrame(f8949_rows) if f8949_rows else pd.DataFrame()

    mtm_rows = _mtm_rows(form_8949_df, perp, spot, tax_year)

    if enable_straddle:
        print(f"    Running straddle detection ({len(perp):,} fills)...")
        straddle_rows = _straddle_rows(perp, spot, tax_year)
    else:
        print("    Straddle detection skipped (--no-straddle).")
        straddle_rows = []

    if enable_specid:
        n_lots = sum(len(lots) for lots in perp_ledger.open_lots.values())
        print(f"    Running SpecID simulation ({n_lots:,} open lots, top-10 coins)...")
        specid_rows = _specid_rows(perp_ledger, form_8949_df, perp, tax_year)
    else:
        print("    SpecID simulation skipped (--no-specid).")
        specid_rows = []

    all_rows = liq_rows + fund_rows + basis_rows + straddle_rows + mtm_rows + specid_rows
    if not all_rows:
        print("  No flagged items.")
        return pd.DataFrame()

    report = pd.DataFrame(all_rows)
    risk_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    report["_s"] = report["risk_level"].map(risk_order).fillna(3)
    report = report.sort_values(["_s", "differential"], ascending=[True, False])
    report = report.drop(columns=["_s"]).reset_index(drop=True)
    report.to_csv(output_path, index=False)

    print(f"  Total flagged items: {len(report)}")
    for risk in ["HIGH", "MEDIUM", "LOW"]:
        n = len(report[report["risk_level"] == risk])
        if n:
            print(f"    {risk}: {n}")
    print(f"  Form 8275 recommended: {report['form_8275_recommended'].sum()}")
    for itype in ["STRADDLE", "SEC475", "SPECID", "PRE_LIQ"]:
        n = len(report[report["item_type"].str.startswith(itype)])
        if n:
            print(f"  {itype} items: {n}")
    print(f"  Saved: {output_path}")
    return report


def _build_8949(
    perp_path, spot_path, funding_path,
    tax_year, funding_treatment, manually_flagged_closes, output_path,
):
    """Runs Form 8949 from processed CSVs."""
    from src.output.form_8949 import _perp_rows, _spot_rows

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    perp, spot, funding = _load_data(perp_path, spot_path, funding_path)

    perp_ledger = LotLedger()
    perp_ledger.process_fills(perp)
    spot_ledger = LotLedger()
    spot_ledger.process_fills(spot, source="SPOT")

    liq_classifier = LiquidationClassifier(
        perp_ledger, perp,
        tax_year=tax_year,
        manually_flagged_closes=manually_flagged_closes,
    )
    liq_classifier.classify()

    if funding_treatment == "moderate" and not funding.empty:
        fc = FundingClassifier(
            perp_ledger, funding, tax_year=tax_year,
            apply_moderate_adjustments=True, allocation="lump_sum",
        )
        fc.classify()
    elif funding_treatment == "aggressive" and not funding.empty:
        fc = FundingClassifier(
            perp_ledger, funding, tax_year=tax_year,
            apply_moderate_adjustments=True, allocation="per_event",
        )
        fc.classify()

    perp_r = _perp_rows(perp_ledger, funding, tax_year, funding_treatment)
    spot_r  = _spot_rows(spot_ledger, spot, tax_year)

    all_rows = perp_r + spot_r
    if not all_rows:
        print("  No reportable events.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["_sort"] = pd.to_datetime(df["date_sold"], format="%m/%d/%Y")
    df = df.sort_values(["term", "_sort"]).drop(columns=["_sort"]).reset_index(drop=True)
    df.to_csv(output_path, index=False)

    short = df[df["term"] == "SHORT"]
    long_ = df[df["term"] == "LONG"]
    print(f"  Total rows: {len(df):,}")
    print(f"    Short-term (Box B): {len(short):,}  net G/L: ${short['gain_loss'].sum():,.2f}")
    print(f"    Long-term  (Box E): {len(long_):,}  net G/L: ${long_['gain_loss'].sum():,.2f}")
    print(f"  Saved: {output_path}")
    return df


# ── CLI entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ChainTax Pipeline Runner")
    parser.add_argument("client",        help="Client label, e.g. 'whale' or 'wynn'")
    parser.add_argument("--year",        type=int, default=2025, help="Tax year (default: 2025)")
    parser.add_argument("--pdf",         action="store_true", help="Generate PDF of flagged report")
    parser.add_argument("--full",        action="store_true", help="Run everything: flagged + 8949 (all 3) + fees + PDF")
    parser.add_argument("--no-fees",     action="store_true", help="Skip fee extraction")
    parser.add_argument("--no-straddle", action="store_true", help="Skip §1092 straddle detection")
    parser.add_argument("--no-specid",   action="store_true", help="Skip SpecID vs FIFO simulation")
    args = parser.parse_args()
    run_pipeline(
        args.client,
        tax_year=args.year,
        generate_pdf=args.pdf or args.full,
        enable_fees=not args.no_fees,
        enable_straddle=not args.no_straddle,
        enable_specid=not args.no_specid,
    )


if __name__ == "__main__":
    main()
