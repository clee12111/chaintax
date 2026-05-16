"""
memo_template.py

Auto-populates a partner-ready position memo (.docx) for a contested tax position.

Used for: any item where the partner elected the moderate treatment and Form 8275
is required — primarily liquidations and large funding positions.

What gets auto-populated:
  - Header: Client Ref, Matter, Prepared By, Date
  - Facts: transaction details (coin, date, amounts, fill price)
  - Issue: the contested classification question
  - Authorities: both conservative and moderate treatments with citations
  - Differential: dollar impact comparison

What is intentionally LEFT BLANK (partner completes):
  - Analysis: partner's reasoning for the selected position
  - Conclusion: partner's sign-off
  - Partner signature block

Format: clean single-column Word document, 11pt Calibri, standard memo structure.
Can be attached to Form 8275 as the "reasonable basis" supporting statement.

Usage:
    from src.output.memo_template import generate_memo, MemoData
    from src.output.flagged_report import build_flagged_report

    report = build_flagged_report(...)
    for _, item in report.iterrows():
        if item['memo_required']:
            data = MemoData.from_flagged_row(item, client_ref="MATTER-001")
            generate_memo(data, output_path="output/whale/memo_ETH_LIQ.docx")
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


# ── Memo data structure ────────────────────────────────────────────────────────

@dataclass
class MemoData:
    """
    All the information needed to populate a position memo.
    Constructed from a flagged_report row or manually.
    """
    # Header
    client_ref:   str          # e.g. "MATTER-2025-001" (no real client name)
    matter:       str          # e.g. "Hyperliquid Perp Liquidation — ETH"
    prepared_by:  str          = "ChainTax Pipeline"
    memo_date:    date         = field(default_factory=date.today)

    # Position metadata
    item_type:    str          = ""     # "LIQUIDATION", "FUNDING_PAYMENT", etc.
    coin:         str          = ""
    tax_year:     int          = 2025
    transaction_date: str      = ""     # human-readable, e.g. "October 10, 2025"
    transaction_id:   str      = ""

    # Dollar amounts
    amount_usd:         float  = 0.0
    conservative_amount:float  = 0.0
    moderate_amount:    float  = 0.0
    differential:       float  = 0.0

    # Treatment text
    issue:                  str = ""
    conservative_treatment: str = ""
    conservative_impact:    str = ""
    moderate_treatment:     str = ""
    moderate_impact:        str = ""
    authority_conservative: str = ""
    authority_moderate:     str = ""

    # Flags
    form_8275_recommended: bool = True
    risk_level:            str  = "HIGH"

    @classmethod
    def from_flagged_row(
        cls,
        row: "pd.Series",
        client_ref: str = "MATTER-[NUMBER]",
        prepared_by: str = "ChainTax Pipeline",
    ) -> "MemoData":
        """Constructs MemoData from a row of the flagged_report DataFrame."""
        item_type = str(row.get("item_type", ""))
        coin      = str(row.get("coin", ""))
        txn_id    = str(row.get("transaction_id", ""))

        # Parse date from transaction_id (e.g. "LIQ_ETH_20251010" → "October 10, 2025")
        txn_date = ""
        for part in txn_id.split("_"):
            if len(part) == 8 and part.isdigit():
                try:
                    d = datetime.strptime(part, "%Y%m%d")
                    txn_date = d.strftime("%B %d, %Y")
                except ValueError:
                    pass

        if not txn_date:
            txn_date = "[DATE]"

        # Parse tax year from transaction_id (e.g. "LIQ_ETH_20251010" → 2025)
        try:
            tax_year = int(str(row.get("transaction_id", "2025"))[-8:-4])
            if tax_year < 2000 or tax_year > 2099:
                tax_year = 2025
        except Exception:
            tax_year = 2025

        # Build issue statement
        if "LIQUIDATION" in item_type:
            issue = (
                f"Whether the {tax_year} involuntary close of the taxpayer's {coin} perpetual "
                f"futures position constitutes (A) a capital loss under §1001 and Rev. Rul. 93-80, "
                f"or (B) an ordinary loss under §165(c)(2) on the theory that the loss arose from "
                f"a transaction entered into for profit."
            )
        elif "FUNDING" in item_type:
            issue = (
                f"Whether {coin} perpetual futures funding payments in {tax_year} should be "
                f"treated as (A) investment expenses deductible under §163(d), or (B) adjustments "
                f"to the cost basis of the underlying open lots under the economic substance doctrine."
            )
        else:
            issue = f"[DESCRIBE THE CONTESTED POSITION FOR {coin}]"

        matter = f"{coin} {item_type.split('[')[0].strip().title().replace('_', ' ')} — Tax Year {tax_year}"

        return cls(
            client_ref=client_ref,
            matter=matter,
            prepared_by=prepared_by,
            memo_date=date.today(),
            item_type=item_type,
            coin=coin,
            tax_year=tax_year,
            transaction_date=txn_date,
            transaction_id=txn_id,
            amount_usd=float(row.get("amount_usd", 0)),
            conservative_amount=float(row.get("amount_usd", 0)),
            moderate_amount=float(row.get("amount_usd", 0)),
            differential=float(row.get("differential", 0)),
            issue=issue,
            conservative_treatment=str(row.get("conservative_treatment", "")),
            conservative_impact=str(row.get("conservative_tax_impact", "")),
            moderate_treatment=str(row.get("moderate_treatment", "")),
            moderate_impact=str(row.get("moderate_tax_impact", "")),
            authority_conservative=str(row.get("authority_conservative", "")),
            authority_moderate=str(row.get("authority_moderate", "")),
            form_8275_recommended=bool(row.get("form_8275_recommended", True)),
            risk_level=str(row.get("risk_level", "HIGH")),
        )


# ── Document builder ───────────────────────────────────────────────────────────

def generate_memo(data: MemoData, output_path: str) -> str:
    """
    Generates a .docx position memo from MemoData.

    Returns the output path on success.
    Raises ImportError if python-docx is not installed.
    Raises RuntimeError if output directory doesn't exist.
    """
    if not DOCX_AVAILABLE:
        raise ImportError("python-docx is required: pip install python-docx")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()

    # ── Page margins ─────────────────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin    = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin   = Inches(1.25)
        section.right_margin  = Inches(1.25)

    # ── Title ─────────────────────────────────────────────────────────────────
    title = doc.add_heading("POSITION MEMORANDUM", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_heading_style(title, size=14, bold=True)

    doc.add_paragraph()  # spacer

    # ── Header block ──────────────────────────────────────────────────────────
    _add_header_table(doc, data)
    doc.add_paragraph()

    # ── Sections ──────────────────────────────────────────────────────────────
    _add_section(doc, "FACTS", _build_facts(data))
    _add_section(doc, "ISSUE", data.issue)
    _add_section(doc, "AUTHORITIES", _build_authorities(data))
    _add_section(doc, "TREATMENT COMPARISON", _build_comparison(data))

    # ── Partner-to-complete sections (blank) ──────────────────────────────────
    _add_section(doc, "ANALYSIS", "[PARTNER COMPLETES — Apply facts to authorities above.]")
    _add_section(doc, "CONCLUSION", "[PARTNER COMPLETES — State the selected position and basis.]")

    if data.form_8275_recommended:
        _add_section(
            doc, "FORM 8275 DISCLOSURE",
            "This memorandum is prepared to support a Form 8275 (Disclosure Statement) "
            "to be attached to the taxpayer's federal income tax return. The position "
            "disclosed herein has a reasonable basis within the meaning of Reg. §1.6662-3(b)(3)."
        )

    # ── Signature block ───────────────────────────────────────────────────────
    doc.add_paragraph()
    sig = doc.add_paragraph()
    sig.add_run("Prepared by: ").bold = True
    sig.add_run(data.prepared_by)
    sig.add_run(f"     Date: {data.memo_date.strftime('%B %d, %Y')}")

    doc.add_paragraph()
    partner_sig = doc.add_paragraph()
    partner_sig.add_run("Partner review / sign-off: ").bold = True
    partner_sig.add_run("_________________________________     Date: ___________")

    doc.save(str(out))
    return str(out)


# ── Section builders ───────────────────────────────────────────────────────────

def _build_facts(data: MemoData) -> str:
    lines = []
    if data.coin:
        lines.append(f"Cryptocurrency/asset: {data.coin} perpetual futures (Hyperliquid DEX)")
    if data.transaction_date:
        lines.append(f"Transaction date: {data.transaction_date}")
    if data.amount_usd:
        lines.append(f"Amount at issue: ${data.amount_usd:,.2f}")
    if data.transaction_id:
        lines.append(f"Transaction reference: {data.transaction_id}")
    lines.append(f"Tax year: {data.tax_year}")
    lines.append("")
    lines.append("[PARTNER — add any additional facts: position size, margin type, "
                 "reason for close, market conditions, client instructions.]")
    return "\n".join(lines)


def _build_authorities(data: MemoData) -> str:
    parts = []
    if data.authority_conservative:
        parts.append(f"Conservative position: {data.conservative_treatment}\n"
                     f"Authority: {data.authority_conservative}\n"
                     f"Impact: {data.conservative_impact}")
    if data.authority_moderate:
        parts.append(f"\nModerate position: {data.moderate_treatment}\n"
                     f"Authority: {data.authority_moderate}\n"
                     f"Impact: {data.moderate_impact}")
    return "\n\n".join(parts) if parts else "[PARTNER — cite applicable authorities.]"


def _build_comparison(data: MemoData) -> str:
    lines = [
        f"{'Treatment':<30} {'Tax Impact':>20}",
        "-" * 52,
        f"{'Conservative:':<30} {data.conservative_impact[:40]:>20}",
        f"{'Moderate:':<30} {data.moderate_impact[:40]:>20}",
        f"{'Dollar differential:':<30} ${data.differential:>18,.2f}",
    ]
    if data.differential >= 5000:
        lines.append("\nNOTE: Differential exceeds $5,000. Form 8275 strongly recommended.")
    return "\n".join(lines)


# ── Formatting helpers ─────────────────────────────────────────────────────────

def _add_section(doc: "Document", heading: str, body: str) -> None:
    h = doc.add_heading(heading, level=2)
    _set_heading_style(h, size=11, bold=True, underline=True)
    p = doc.add_paragraph(body)
    p.runs[0].font.size = Pt(11) if p.runs else None
    doc.add_paragraph()  # spacer


def _add_header_table(doc: "Document", data: MemoData) -> None:
    table = doc.add_table(rows=4, cols=2)
    table.style = "Table Grid"

    rows_data = [
        ("Client Ref:", data.client_ref),
        ("Matter:",     data.matter),
        ("Prepared By:",data.prepared_by),
        ("Date:",       data.memo_date.strftime("%B %d, %Y")),
    ]
    for i, (label, value) in enumerate(rows_data):
        row = table.rows[i]
        row.cells[0].text = label
        row.cells[1].text = value
        row.cells[0].paragraphs[0].runs[0].bold = True
        # Narrow label column
        row.cells[0].width = Inches(1.5)
        row.cells[1].width = Inches(4.0)


def _set_heading_style(
    para, size: int = 12, bold: bool = True, underline: bool = False
) -> None:
    for run in para.runs:
        run.font.size = Pt(size)
        run.bold = bold
        run.underline = underline
        run.font.color.rgb = RGBColor(0, 0, 0)


# ── Batch generation ───────────────────────────────────────────────────────────

def generate_memos_from_report(
    report_path: str,
    output_dir: str,
    client_ref_prefix: str = "MATTER",
    prepared_by: str = "ChainTax Pipeline",
) -> list[str]:
    """
    Reads a flagged_report CSV and generates a memo for every row
    where memo_required is True.

    Returns a list of generated file paths.
    """
    df = pd.read_csv(report_path)
    memo_rows = df[df["memo_required"] == True]  # noqa: E712

    if memo_rows.empty:
        print("No memo-required items in report.")
        return []

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    for i, (_, row) in enumerate(memo_rows.iterrows(), start=1):
        client_ref = f"{client_ref_prefix}-{i:03d}"
        data = MemoData.from_flagged_row(row, client_ref=client_ref, prepared_by=prepared_by)
        safe_name = f"memo_{row['coin']}_{row['item_type'].split('[')[0].strip()}.docx".replace(" ", "_")
        out_path = str(out_dir / safe_name)
        try:
            generate_memo(data, out_path)
            generated.append(out_path)
            print(f"  Generated: {out_path}")
        except Exception as e:
            print(f"  ERROR generating {out_path}: {e}")

    return generated


# ── Run directly ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    report_path = sys.argv[1] if len(sys.argv) > 1 else "output/whale/flagged_report_2025.csv"
    output_dir  = sys.argv[2] if len(sys.argv) > 2 else str(Path(report_path).parent / "memos")

    print(f"Generating memos from: {report_path}")
    print(f"Output directory:      {output_dir}")
    paths = generate_memos_from_report(report_path, output_dir)
    print(f"\nDone. {len(paths)} memo(s) generated.")
