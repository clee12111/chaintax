"""
fee_extractor.py — Extract deductible trading fees from processed Hyperliquid data.

Sources:
    data/processed/{client}/perp_fills.csv   → exchange fees (§1001 cost basis)
    data/processed/{client}/spot_fills.csv   → exchange fees (§1001 cost basis)
    data/processed/{client}/funding.csv      → funding paid (§163(d)) / received (income)

Outputs:
    postprocess/fees/{client}_fees.csv          — row-level detail
    postprocess/fees/{client}_fees_summary.txt  — human-readable summary

Usage:
    python postprocess/fee_extractor.py whale [--year 2025]
    python postprocess/fee_extractor.py wynn --year 2025

    Or import:
        from postprocess.fee_extractor import extract_fees
        summary = extract_fees("whale", tax_year=2025)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_DIR    = Path(__file__).parent.parent          # ChainTax/
DATA_DIR    = BASE_DIR / "data" / "processed"
OUT_DIR     = BASE_DIR / "postprocess" / "fees"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time_dt"] = pd.to_datetime(df["time_dt"], format="mixed", utc=True)
    return df


def _filter_year(df: pd.DataFrame, year: int) -> pd.DataFrame:
    return df[df["time_dt"].dt.year == year].copy()


# ---------------------------------------------------------------------------
# Core extractor
# ---------------------------------------------------------------------------

def extract_fees(client: str, tax_year: int = 2025) -> dict:
    """
    Extract all deductible fees for client in tax_year.
    Returns summary dict. Writes CSV + TXT to postprocess/fees/.
    """
    client_dir = DATA_DIR / client
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nExtracting fees for '{client}' (tax year {tax_year})...")

    COLS = ["date", "timestamp", "fee_type", "subtype", "coin",
            "amount_usd", "direction", "authority", "notes"]
    parts = []  # list of DataFrames to concat

    # ------------------------------------------------------------------
    # 1. Perp exchange fees
    # ------------------------------------------------------------------
    perp_path = client_dir / "perp_fills.csv"
    perp_total = 0.0
    perp_count = 0
    if perp_path.exists():
        df = _filter_year(_load(perp_path), tax_year)
        df = df[df["fee"].notna() & (df["fee"] != 0)].copy()
        if not df.empty:
            perp_out = pd.DataFrame({
                "date":       df["time_dt"].dt.date.astype(str),
                "timestamp":  df["time_dt"].astype(str),
                "fee_type":   "exchange_fee",
                "subtype":    "perp",
                "coin":       df["coin"].values,
                "amount_usd": df["fee"].round(8).values,
                "direction":  df["dir"].values if "dir" in df.columns else "",
                "authority":  "§1001 cost basis / proceeds",
                "notes":      "deductible via basis — already in Form 8949",
            })
            parts.append(perp_out)
        perp_total = float(df["fee"].sum())
        perp_count = len(df)
    else:
        print(f"  [warn] {perp_path} not found — skipping perp fees")

    # ------------------------------------------------------------------
    # 2. Spot exchange fees
    # NOTE: Hyperliquid spot fee column is in TOKEN units (not USD).
    #       USD fee = fee * px (fill price).
    # ------------------------------------------------------------------
    spot_path = client_dir / "spot_fills.csv"
    spot_total = 0.0
    spot_count = 0
    if spot_path.exists():
        df = _filter_year(_load(spot_path), tax_year)
        df = df[df["fee"].notna() & (df["fee"] != 0)].copy()
        if not df.empty:
            # Spot fee convention: Buy → token units × px = USD; Sell → already USD
            df["fee_usd"] = np.where(
                df["dir"] == "Buy",
                df["fee"] * df["px"],
                df["fee"],
            )
            spot_out = pd.DataFrame({
                "date":       df["time_dt"].dt.date.astype(str),
                "timestamp":  df["time_dt"].astype(str),
                "fee_type":   "exchange_fee",
                "subtype":    "spot",
                "coin":       df["coin"].values,
                "amount_usd": df["fee_usd"].round(8).values,
                "direction":  df["dir"].values if "dir" in df.columns else "",
                "authority":  "§1001 cost basis / proceeds",
                "notes":      "deductible via basis — already in Form 8949",
            })
            parts.append(spot_out)
        spot_total = float(df["fee_usd"].sum()) if "fee_usd" in df.columns else 0.0
        spot_count = len(df)
    else:
        print(f"  [warn] {spot_path} not found — skipping spot fees")

    # ------------------------------------------------------------------
    # 3. Funding payments (paid = deductible) and received (income)
    # ------------------------------------------------------------------
    fund_path = client_dir / "funding.csv"
    funding_paid_total = 0.0
    funding_recv_total = 0.0
    funding_count = 0
    if fund_path.exists():
        df = _filter_year(_load(fund_path), tax_year)
        df = df[df["payment"].notna() & (df["payment"] != 0)].copy()
        if not df.empty:
            is_paid = df["payment"] < 0
            fund_out = pd.DataFrame({
                "date":       df["time_dt"].dt.date.astype(str),
                "timestamp":  df["time_dt"].astype(str),
                "fee_type":   np.where(is_paid, "funding_paid", "funding_received"),
                "subtype":    "funding",
                "coin":       df["coin"].values,
                "amount_usd": df["payment"].abs().round(8).values,
                "direction":  np.where(is_paid, "paid", "received"),
                "authority":  np.where(is_paid,
                                  "§163(d) investment expense",
                                  "§61 ordinary income"),
                "notes":      np.where(is_paid,
                                  "NII cap applies (conservative) — verify net investment income",
                                  "reportable income"),
            })
            parts.append(fund_out)
            funding_paid_total = float(df.loc[is_paid, "payment"].abs().sum())
            funding_recv_total = float(df.loc[~is_paid, "payment"].sum())
            funding_count = len(df)
    else:
        print(f"  [warn] {fund_path} not found — skipping funding")

    # ------------------------------------------------------------------
    # EVM fees — read fee_usd from unified merged CSV (currently gas=$0;
    # populated when eth_getTransactionReceipt gas data is added)
    # ------------------------------------------------------------------
    unified_path = BASE_DIR / "postprocess" / "unified" / f"{client}_merged.csv"
    evm_gas_total = 0.0
    evm_gas_count = 0
    if unified_path.exists():
        try:
            _m = pd.read_csv(unified_path, usecols=["source", "fee_usd", "date",
                                                      "timestamp", "event_type",
                                                      "asset", "tx_hash"],
                             low_memory=False)
            _evm = _m[(_m["source"] == "evm") & (pd.to_numeric(_m["fee_usd"], errors="coerce").fillna(0) > 0)]
            if not _evm.empty:
                _evm = _evm.copy()
                _evm["fee_usd_num"] = pd.to_numeric(_evm["fee_usd"], errors="coerce").fillna(0)
                evm_gas_total = float(_evm["fee_usd_num"].sum())
                evm_gas_count = len(_evm)
                evm_out = pd.DataFrame({
                    "date":       _evm["date"].values,
                    "timestamp":  _evm["timestamp"].values,
                    "fee_type":   "evm_gas",
                    "subtype":    _evm["event_type"].values,
                    "coin":       "ETH",
                    "amount_usd": _evm["fee_usd_num"].round(8).values,
                    "direction":  "paid",
                    "authority":  "§162 / §212 transaction cost",
                    "notes":      "EVM gas fee — deductible as investment transaction cost",
                })
                parts.append(evm_out)
        except Exception as _e:
            print(f"  [warn] EVM fee read failed: {_e}")

    # ------------------------------------------------------------------
    # Write detail CSV
    # ------------------------------------------------------------------
    out_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    csv_path = OUT_DIR / f"{client}_fees.csv"
    out_df[COLS].to_csv(csv_path, index=False, encoding="utf-8")
    print(f"  Wrote: {csv_path}")
    print(f"  Rows in detail CSV: {len(out_df)}")

    # ------------------------------------------------------------------
    # Build summary
    # ------------------------------------------------------------------
    exchange_total = perp_total + spot_total
    exchange_count = perp_count + spot_count
    net_funding    = funding_recv_total - funding_paid_total
    hl_deductible  = exchange_total + funding_paid_total
    total_with_evm = hl_deductible + evm_gas_total

    evm_gas_note = (f"[{evm_gas_count} events]" if evm_gas_count
                    else "[gas receipt data not yet fetched — run eth_getTransactionReceipt]")

    summary_lines = [
        f"Deductible Fees Summary — {client.upper()}  |  Tax Year {tax_year}",
        "=" * 60,
        "",
        "  HL Fees:",
        f"  Exchange fees  (§1001):     ${exchange_total:>12,.2f}  [{exchange_count} events]",
        f"    Perp:                     ${perp_total:>12,.2f}",
        f"    Spot:                     ${spot_total:>12,.2f}",
        "",
        f"  Funding paid   (§163(d)):   ${funding_paid_total:>12,.2f}  [conservative cap applies — verify NII]",
        f"  Funding recv   (income):    ${funding_recv_total:>12,.2f}",
        f"  Net funding:                ${net_funding:>12,.2f}",
        "",
        "  EVM Fees:",
        f"  EVM gas        (§162/212):  ${evm_gas_total:>12,.2f}  {evm_gas_note}",
        "",
        "  " + "-" * 42,
        f"  HL deductible  (con):       ${hl_deductible:>12,.2f}  [exchange fees already in 8949 basis]",
        f"  Total deductible (HL+EVM):  ${total_with_evm:>12,.2f}",
        "",
        "  Notes:",
        "  - Exchange fees deducted via Form 8949 basis/proceeds (not separate line item).",
        "  - Funding paid: §163(d) investment expense — deductible only to extent of NII.",
        "  - EVM gas: §162/§212 transaction cost — requires tx receipt data to populate.",
        "  - Conservative: treat funding as §163(d). Moderate/Aggressive: embed in lot basis.",
        "",
        f"  Detail CSV: {csv_path}",
        f"  Rows: {len(out_df)}",
    ]

    txt_path = OUT_DIR / f"{client}_fees_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))
    print(f"  Wrote: {txt_path}")
    print(f"  Total deductible (HL+EVM): ${total_with_evm:,.2f}")

    return {
        "exchange_total":  exchange_total,
        "exchange_count":  exchange_count,
        "perp_total":      perp_total,
        "spot_total":      spot_total,
        "funding_paid":    funding_paid_total,
        "funding_recv":    funding_recv_total,
        "net_funding":     net_funding,
        "max_deductible":  hl_deductible,      # key main.py reads — HL only (unchanged)
        "evm_gas_total":   evm_gas_total,
        "total_with_evm":  total_with_evm,
        "row_count":       len(out_df),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract deductible fees from processed HL data.")
    parser.add_argument("client",        help="Client name (e.g. whale, wynn, scalper)")
    parser.add_argument("--year", "-y",  type=int, default=2025, help="Tax year (default: 2025)")
    args = parser.parse_args()

    summary = extract_fees(args.client, tax_year=args.year)

    print("\n  Deductible Fees Summary:")
    print(f"    Exchange fees  (§1001):     ${summary['exchange_total']:>12,.2f}  [{summary['exchange_count']} events]")
    print(f"      Perp:                     ${summary['perp_total']:>12,.2f}")
    print(f"      Spot:                     ${summary['spot_total']:>12,.2f}")
    print(f"    Funding paid   (§163(d)):   ${summary['funding_paid']:>12,.2f}")
    print(f"    Funding recv   (income):    ${summary['funding_recv']:>12,.2f}")
    print(f"    Net funding:                ${summary['net_funding']:>12,.2f}")
    print(f"    Max deductible (con):       ${summary['max_deductible']:>12,.2f}")
