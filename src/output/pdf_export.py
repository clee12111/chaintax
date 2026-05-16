"""
pdf_export.py

Partner-ready PDF of the flagged items report.
Cover/summary page + one compact card per item.

Usage:
    from src.output.pdf_export import generate_flagged_pdf
    generate_flagged_pdf("output/whale/2025/flagged_report_2025.csv",
                         "output/whale/2025/flagged_report_2025.pdf",
                         client_ref="MATTER-001", tax_year=2025)

CLI:
    python -m src.output.pdf_export output/whale/2025/flagged_report_2025.csv
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
    TableStyle, KeepTogether,
)


# ── Palette ────────────────────────────────────────────────────────────────────
_RED    = colors.HexColor("#C0392B")
_RED_BG = colors.HexColor("#FDEDEC")
_ORG    = colors.HexColor("#D35400")
_ORG_BG = colors.HexColor("#FEF5EC")
_DARK   = colors.HexColor("#1C1C1E")
_MID    = colors.HexColor("#555555")
_LIGHT  = colors.HexColor("#F2F2F7")
_RULE   = colors.HexColor("#D1D1D6")
_WHITE  = colors.white
_GREEN  = colors.HexColor("#1A7A4A")


def _risk_palette(risk: str):
    """Returns (bar_color, bg_color, text_color) for a risk level."""
    if risk == "HIGH":
        return _RED, _RED_BG, _RED
    if risk == "MEDIUM":
        return _ORG, _ORG_BG, _ORG
    return colors.HexColor("#8E8E93"), _LIGHT, _MID


# ── Styles ─────────────────────────────────────────────────────────────────────

def _S():
    return {
        "doc_title": ParagraphStyle("doc_title",
            fontName="Helvetica-Bold", fontSize=20, leading=24,
            textColor=_DARK, alignment=TA_CENTER, spaceAfter=4),
        "doc_sub": ParagraphStyle("doc_sub",
            fontName="Helvetica", fontSize=10, leading=13,
            textColor=_MID, alignment=TA_CENTER, spaceAfter=2),
        "section": ParagraphStyle("section",
            fontName="Helvetica-Bold", fontSize=11, leading=13,
            textColor=_DARK, spaceBefore=10, spaceAfter=6),
        "tbl_head": ParagraphStyle("tbl_head",
            fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=_WHITE),
        "tbl_cell": ParagraphStyle("tbl_cell",
            fontName="Helvetica", fontSize=8, leading=11, textColor=_DARK),
        "tbl_cell_bold": ParagraphStyle("tbl_cell_bold",
            fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=_DARK),
        # Card styles
        "card_coin": ParagraphStyle("card_coin",
            fontName="Helvetica-Bold", fontSize=13, leading=15, textColor=_WHITE),
        "card_type": ParagraphStyle("card_type",
            fontName="Helvetica", fontSize=9, leading=11, textColor=_WHITE),
        "card_label": ParagraphStyle("card_label",
            fontName="Helvetica-Bold", fontSize=7, leading=9,
            textColor=_MID, spaceAfter=2),
        "card_body": ParagraphStyle("card_body",
            fontName="Helvetica", fontSize=8, leading=11, textColor=_DARK),
        "card_body_bold": ParagraphStyle("card_body_bold",
            fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=_DARK),
        "diff_big": ParagraphStyle("diff_big",
            fontName="Helvetica-Bold", fontSize=22, leading=26,
            textColor=_RED, alignment=TA_CENTER),
        "diff_label": ParagraphStyle("diff_label",
            fontName="Helvetica-Bold", fontSize=7, leading=9,
            textColor=_MID, alignment=TA_CENTER, spaceAfter=2),
        "diff_note": ParagraphStyle("diff_note",
            fontName="Helvetica", fontSize=7, leading=9,
            textColor=_MID, alignment=TA_CENTER),
        "action_label": ParagraphStyle("action_label",
            fontName="Helvetica-Bold", fontSize=7, leading=9,
            textColor=_MID, spaceAfter=2),
        "action_body": ParagraphStyle("action_body",
            fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=_DARK),
        "badge": ParagraphStyle("badge",
            fontName="Helvetica-Bold", fontSize=8, leading=10,
            textColor=_WHITE, alignment=TA_CENTER),
        "footer": ParagraphStyle("footer",
            fontName="Helvetica", fontSize=7, leading=9,
            textColor=_MID, alignment=TA_CENTER),
    }


# ── Short text helpers ─────────────────────────────────────────────────────────

def _short_treatment(text: str, item_type: str, side: str) -> str:
    """Returns a 1-line treatment summary instead of the full paragraph."""
    itype = item_type.upper()
    if "LIQUIDATION" in itype:
        if side == "con":
            return "Capital loss  \u2014  subject to $3,000/yr ordinary income cap; excess carries forward"
        else:
            return "Ordinary loss  \u2014  fully deductible against all income (Form 8275 required)"
    if "FUNDING" in itype:
        if side == "con":
            return "\u00a7163(d) investment expense  \u2014  capped at net investment income; may carry forward"
        elif side == "mod":
            return "Basis adjustment  \u2014  no \u00a7163(d) cap; deferred and recognized as larger loss at close"
        else:  # agg
            return "\u00a7165(c)(2) ordinary expense  \u2014  fully deductible, no cap; highest audit risk"
    if "BASIS" in itype or "UNKNOWN" in itype:
        return "Basis unknown  \u2014  prior-year carryover required; conservative assumption is $0 basis"
    if "BRIDGE" in itype:
        if side == "con":
            return "Non-taxable transfer  \u2014  same beneficial owner (confirm); no gain/loss recognized"
        else:
            return "Non-taxable  \u2014  internal transfer between HL and EVM wallet; confirm ownership"
    # Fallback: let ReportLab wrap — only hard-cap at 200 chars
    return text[:200].rstrip() + ("\u2026" if len(text) > 200 else "")


def _short_authority(con: str, mod: str) -> str:
    """Compact authority line: Con / Mod."""
    con_s = con[:120].rstrip() if con else "\u2014"
    mod_s = mod[:120].rstrip() if mod else "\u2014"
    return f"Con: {con_s}   |   Mod: {mod_s}"


def _short_action(text: str, item_type: str = "", f8275: bool = False,
                  memo_req: bool = False) -> str:
    """Returns a punchy, directive action line based on item type."""
    itype = item_type.upper()
    if "LIQUIDATION" in itype:
        return (
            "Select treatment: capital loss (conservative) OR ordinary loss (moderate). "
            "If moderate \u2192 prepare position memo + attach Form 8275."
        )
    if "FUNDING" in itype:
        return (
            "Select: (A) \u00a7163(d) deduction \u2014 verify NII headroom; "
            "(B) basis adjustment \u2014 no cap, recommended for HNW; "
            "(C) \u00a7165(c)(2) ordinary \u2014 aggressive, Form 8275 required."
        )
    if "BASIS" in itype or "UNKNOWN" in itype:
        return "Obtain prior-year basis documentation. Do not file without confirmed basis."
    if "STRADDLE" in itype:
        return (
            "Review overlap period. Determine if \u00a71092 applies. "
            "If yes, identify deferred losses and prepare Form 8275 disclosure."
        )
    if "BRIDGE" in itype:
        return (
            "Confirm same beneficial owner on both sides. "
            "If confirmed, no tax event. Document in file for IRS inquiry response."
        )
    if "SPECID" in itype:
        return (
            "Elect SpecID for next tax year to capture available savings. "
            "Election required at time of each sale — document lot IDs."
        )
    if "475" in itype or "MTM" in itype:
        return (
            "Analyze §475(f) trader qualification for next year election. "
            "Election due April 15 — file with timely return or extension."
        )
    # Generic fallback — let ReportLab wrap; hard-cap only at 300 chars
    return text[:300].rstrip() + ("\u2026" if len(text) > 300 else "")


# ── Executive summary page ────────────────────────────────────────────────────

def _exec_summary(df: pd.DataFrame, client_ref: str, tax_year: int,
                  net_gl: float, st_gl: float, lt_gl: float, S: dict,
                  gl_by_treatment: dict | None = None) -> list:
    """
    Standalone first page — the one a partner hands to a client or reads in
    the first 60 seconds. Big numbers, top 3 risks, clear call to action.
    """
    story = []
    story.append(Spacer(1, 0.3 * inch))

    # ── Letterhead strip ──────────────────────────────────────────────────────
    lh_data = [[
        Paragraph("ChainTax", ParagraphStyle("lh_brand", fontName="Helvetica-Bold",
            fontSize=16, textColor=_WHITE, leading=18)),
        Paragraph(
            f"{client_ref}  \u2022  Tax Year {tax_year}  \u2022  CONFIDENTIAL",
            ParagraphStyle("lh_sub", fontName="Helvetica", fontSize=9,
                textColor=colors.HexColor("#AAAAAA"), leading=11, alignment=TA_RIGHT)),
    ]]
    lh_t = Table(lh_data, colWidths=[2.5*inch, 3.8*inch])
    lh_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), _DARK),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(lh_t)
    story.append(Spacer(1, 0.25 * inch))

    story.append(Paragraph("Executive Summary", ParagraphStyle("es_title",
        fontName="Helvetica-Bold", fontSize=22, leading=26,
        textColor=_DARK, spaceAfter=4)))
    story.append(Paragraph(
        "Contested positions requiring partner election before filing.",
        ParagraphStyle("es_sub", fontName="Helvetica", fontSize=10,
            textColor=_MID, leading=13, spaceAfter=0)))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Hyperliquid + EVM merged with non-taxable bridge handling.",
        ParagraphStyle("es_sub2", fontName="Helvetica", fontSize=9,
            textColor=_MID, leading=11, spaceAfter=0)))
    story.append(Spacer(1, 0.2 * inch))
    story.append(HRFlowable(width="100%", thickness=1, color=_DARK))
    story.append(Spacer(1, 0.2 * inch))

    # ── Big-number KPIs ───────────────────────────────────────────────────────
    high_n  = int((df["risk_level"] == "HIGH").sum())
    med_n   = int((df["risk_level"] == "MEDIUM").sum())
    f8275_n = int(df["form_8275_recommended"].sum()) if "form_8275_recommended" in df else 0
    diff    = df["differential"].sum() if "differential" in df else 0

    def _kpi(label, value, color=_DARK, note=""):
        return [
            Paragraph(label, ParagraphStyle("kl", fontName="Helvetica-Bold",
                fontSize=7, textColor=_MID, leading=9, alignment=TA_CENTER)),
            Paragraph(str(value), ParagraphStyle("kv", fontName="Helvetica-Bold",
                fontSize=26, textColor=color, leading=30, alignment=TA_CENTER)),
            Paragraph(note, ParagraphStyle("kn", fontName="Helvetica", fontSize=7,
                textColor=_MID, leading=9, alignment=TA_CENTER)),
        ]

    gl_str   = f"${net_gl:,.0f}"
    gl_color = _GREEN if net_gl >= 0 else _RED

    kpi_data = [[
        _kpi("FLAGGED ITEMS", len(df)),
        _kpi("HIGH PRIORITY", high_n, _RED),
        _kpi("FORM 8275 REQ.", f8275_n, _ORG),
        _kpi("NET G/L (8949)", gl_str, gl_color),
        _kpi("TOTAL DIFFERENTIAL", f"${diff:,.0f}", _DARK, "conservative vs. moderate"),
    ]]
    kpi_t = Table(kpi_data, colWidths=[1.26*inch] * 5)
    kpi_t.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("INNERGRID",     (0, 0), (-1, -1), 0.5, _RULE),
        ("BOX",           (0, 0), (-1, -1), 0.5, _RULE),
        ("BACKGROUND",    (1, 0), (1, 0),   _RED_BG),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(kpi_t)
    story.append(Spacer(1, 0.3 * inch))

    # ── Top 3 risks ───────────────────────────────────────────────────────────
    story.append(Paragraph("Top 3 Items by Dollar Impact", ParagraphStyle("t3h",
        fontName="Helvetica-Bold", fontSize=11, textColor=_DARK,
        leading=13, spaceAfter=8)))

    top3 = df.nlargest(3, "differential") if "differential" in df.columns else df.head(3)
    top3_rows = [["", "Item", "Type", "Differential", "Risk", "Required Action"]]
    for i, (_, row) in enumerate(top3.iterrows(), 1):
        risk  = str(row.get("risk_level", ""))
        diff_v = float(row.get("differential", 0))
        amt_v  = float(row.get("amount_usd", 0))
        itype  = str(row.get("item_type", ""))
        diff_display = f"${diff_v:,.0f}" if diff_v > 0 else f"${amt_v:,.0f}*"
        action_short = _short_action("", item_type=itype)[:60]
        top3_rows.append([
            str(i),
            str(row.get("coin", "")),
            itype[:20],
            diff_display,
            risk,
            action_short,
        ])

    top3_t = Table(top3_rows,
        colWidths=[0.2*inch, 0.6*inch, 1.5*inch, 1.0*inch, 0.7*inch, 2.3*inch])
    top3_style = [
        ("BACKGROUND",    (0, 0), (-1, 0),  _DARK),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  _WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [_LIGHT, _WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.5, _RULE),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ALIGN",         (3, 0), (3, -1),  "RIGHT"),
    ]
    for i, (_, row) in enumerate(top3.iterrows(), 1):
        risk = str(row.get("risk_level", ""))
        _, _, txt_c = _risk_palette(risk)
        top3_style += [
            ("TEXTCOLOR", (4, i), (4, i), txt_c),
            ("FONTNAME",  (4, i), (4, i), "Helvetica-Bold"),
        ]
    top3_t.setStyle(TableStyle(top3_style))
    story.append(top3_t)

    story.append(Spacer(1, 0.08 * inch))
    story.append(Paragraph(
        "* Amount at issue shown; differential pending mark price.",
        ParagraphStyle("fn", fontName="Helvetica", fontSize=7,
            textColor=_MID, leading=9)))
    story.append(Spacer(1, 0.25 * inch))

    # ── Call-to-action box ────────────────────────────────────────────────────
    cta_data = [[Paragraph(
        f"<b>Partner review required.</b>  {high_n} HIGH-priority item(s) require "
        f"treatment election before filing.  {f8275_n} Form 8275 disclosure(s) needed.  "
        "See item detail pages for conservative vs. moderate analysis.",
        ParagraphStyle("cta", fontName="Helvetica", fontSize=9,
            textColor=_DARK, leading=13),
    )]]
    cta_t = Table(cta_data, colWidths=[6.3*inch])
    cta_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), colors.HexColor("#FFF9E6")),
        ("BOX",           (0, 0), (-1, -1), 1.0, _ORG),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(cta_t)
    story.append(Spacer(1, 0.18 * inch))

    # ── 3-Treatment Comparison Table ──────────────────────────────────────────
    if gl_by_treatment:
        story.append(Paragraph("Funding Treatment Comparison", ParagraphStyle("trt_h",
            fontName="Helvetica-Bold", fontSize=11, textColor=_DARK,
            leading=13, spaceAfter=6)))
        _con_gl = gl_by_treatment.get("conservative", {}).get("net_gl", 0.0)
        _mod_gl = gl_by_treatment.get("moderate",     {}).get("net_gl", 0.0)
        _agg_gl = gl_by_treatment.get("aggressive",   {}).get("net_gl", 0.0)
        _con_st = gl_by_treatment.get("conservative", {}).get("st_gl",  0.0)
        _mod_st = gl_by_treatment.get("moderate",     {}).get("st_gl",  0.0)
        _agg_st = gl_by_treatment.get("aggressive",   {}).get("st_gl",  0.0)
        _con_lt = gl_by_treatment.get("conservative", {}).get("lt_gl",  0.0)
        _mod_lt = gl_by_treatment.get("moderate",     {}).get("lt_gl",  0.0)
        _agg_lt = gl_by_treatment.get("aggressive",   {}).get("lt_gl",  0.0)

        _th = ParagraphStyle("tth", fontName="Helvetica-Bold", fontSize=8,
                             leading=10, textColor=_WHITE)
        _tc = ParagraphStyle("ttc", fontName="Helvetica", fontSize=8,
                             leading=11, textColor=_DARK)
        _tcb = ParagraphStyle("ttcb", fontName="Helvetica-Bold", fontSize=8,
                              leading=11, textColor=_DARK)
        _tcg = ParagraphStyle("ttcg", fontName="Helvetica-Bold", fontSize=8,
                              leading=11, textColor=_GREEN)

        def _gl_c(v): return _tcg if v >= 0 else ParagraphStyle(
            "ttcr", fontName="Helvetica-Bold", fontSize=8, leading=11, textColor=_RED)

        def _delta_str(v):
            return f"+${v:,.0f}" if v > 0 else f"-${abs(v):,.0f}" if v < 0 else "--"

        trt_rows = [[
            Paragraph("Treatment",      _th),
            Paragraph("Net G/L (8949)", _th),
            Paragraph("Short-term",     _th),
            Paragraph("Long-term",      _th),
            Paragraph("vs Conservative",_th),
            Paragraph("Notes",          _th),
        ]]
        _trt_data = [
            ("Conservative", _con_gl, _con_st, _con_lt, 0.0,
             "Sec. 163(d) deduction; NII cap applies"),
            ("Moderate (rec.)", _mod_gl, _mod_st, _mod_lt, _mod_gl - _con_gl,
             "Basis adjustment; no cap; recommended"),
            ("Aggressive", _agg_gl, _agg_st, _agg_lt, _agg_gl - _con_gl,
             "Sec. 165(c)(2) ordinary; Form 8275 req."),
        ]
        for name, ng, sg, lg, vs, note in _trt_data:
            is_mod = "Moderate" in name
            _name_s = ParagraphStyle("tn", fontName="Helvetica-Bold" if is_mod else "Helvetica",
                                     fontSize=8, leading=11, textColor=_GREEN if is_mod else _DARK)
            trt_rows.append([
                Paragraph(name, _name_s),
                Paragraph(f"${ng:,.0f}", _gl_c(ng)),
                Paragraph(f"${sg:,.0f}", _tc),
                Paragraph(f"${lg:,.0f}", _tc),
                Paragraph(_delta_str(vs), _tcb if vs != 0 else _tc),
                Paragraph(note, _tc),
            ])

        trt_t = Table(trt_rows,
            colWidths=[1.1*inch, 1.1*inch, 0.9*inch, 0.9*inch, 1.05*inch, 1.45*inch])
        trt_style = [
            ("BACKGROUND",    (0, 0), (-1, 0),  _DARK),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("GRID",          (0, 0), (-1, -1), 0.5, _RULE),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [_LIGHT, _WHITE]),
            ("BACKGROUND",    (0, 2), (-1, 2),  colors.HexColor("#EAFAF1")),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("ALIGN",         (1, 0), (4, -1),  "RIGHT"),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]
        trt_t.setStyle(TableStyle(trt_style))
        story.append(trt_t)
        story.append(Spacer(1, 0.1 * inch))

    _note_style = ParagraphStyle("es_note", fontName="Helvetica", fontSize=8,
        textColor=_MID, leading=11, alignment=TA_LEFT)
    story.append(Paragraph(
        f"Cost basis detail: <b>form_8949_{tax_year}.csv</b>  \u2022  "
        f"Full event timeline (HL + EVM + bridges): <b>unified_merged.csv</b>",
        _note_style,
    ))
    story.append(Spacer(1, 0.12 * inch))

    # ── Year-End Tax Projection ───────────────────────────────────────────────
    story.append(Paragraph("Year-End Tax Projection", ParagraphStyle("yep_h",
        fontName="Helvetica-Bold", fontSize=11, textColor=_DARK,
        leading=13, spaceAfter=6)))

    ST_RATE = 0.37
    LT_RATE = 0.238
    est_tax_st = st_gl * ST_RATE if st_gl > 0 else st_gl * ST_RATE
    est_tax_lt = lt_gl * LT_RATE if lt_gl > 0 else lt_gl * LT_RATE
    est_tax    = est_tax_st + est_tax_lt

    # Check for §475 MTM row in the report
    mtm_rows = df[df["item_type"].str.contains("SEC475", na=False)] if "item_type" in df.columns else pd.DataFrame()
    mtm_benefit = float(mtm_rows["differential"].iloc[0]) if not mtm_rows.empty else None

    # Current treatment projection
    if st_gl != 0 or lt_gl != 0:
        st_line = f"Short-term G/L: <b>${st_gl:,.0f}</b> @ 37% = <b>${est_tax_st:,.0f}</b>"
        lt_line = (f"  |  Long-term G/L: <b>${lt_gl:,.0f}</b> @ 23.8% = <b>${est_tax_lt:,.0f}</b>"
                   if lt_gl != 0 else "")
        gl_line = f"{st_line}{lt_line}"
        total_line = f"Estimated federal tax on realized positions: <b>${est_tax:,.0f}</b>"
    else:
        gl_line    = f"Net realized G/L: <b>${net_gl:,.0f}</b>"
        total_line = f"Estimated federal tax (37%): <b>${net_gl * ST_RATE:,.0f}</b>"
        est_tax    = net_gl * ST_RATE

    proj_note = (
        f"<b>Note:</b> Projection covers realized positions only (Form 8949). "
        f"Unrealized open-position G/L and contested items above are excluded."
    )

    if mtm_benefit is not None:
        mtm_line = (
            f"§475(f) MTM election for {tax_year+1}: est. ${mtm_benefit:,.0f} additional benefit "
            f"(full ordinary loss deduction vs. $3,000/yr cap). See flagged items for details."
        )
    else:
        mtm_line = None

    proj_style = ParagraphStyle("proj", fontName="Helvetica", fontSize=8,
        leading=12, textColor=_DARK)
    proj_bold  = ParagraphStyle("proj_b", fontName="Helvetica-Bold", fontSize=8,
        leading=12, textColor=_DARK)
    proj_note_s = ParagraphStyle("proj_n", fontName="Helvetica", fontSize=7,
        leading=10, textColor=_MID)

    proj_left = [
        Paragraph(gl_line,    proj_style),
        Spacer(1, 4),
        Paragraph(total_line, proj_bold),
        Spacer(1, 6),
        Paragraph(proj_note,  proj_note_s),
    ]

    # Right column: MTM note or "no planning flags"
    if mtm_line:
        mtm_hdr = Paragraph("§475(f) PLANNING FLAG", ParagraphStyle("mtm_h",
            fontName="Helvetica-Bold", fontSize=7, leading=9, textColor=_ORG, spaceAfter=3))
        proj_right = [mtm_hdr, Paragraph(mtm_line, proj_note_s)]
    else:
        proj_right = [Paragraph(
            "No §475(f) planning flag triggered for this client.",
            proj_note_s)]

    proj_data = [[proj_left, proj_right]]
    proj_t = Table(proj_data, colWidths=[3.8*inch, 2.5*inch])
    proj_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), colors.HexColor("#F0F4FF")),
        ("BOX",           (0, 0), (-1, -1), 0.5, _RULE),
        ("LINEAFTER",     (0, 0), (0, 0),   0.5, _RULE),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(proj_t)

    story.append(PageBreak())
    return story


# ── Cover page ─────────────────────────────────────────────────────────────────

def _cover(df: pd.DataFrame, client_ref: str, tax_year: int, S: dict) -> list:
    story = []
    story.append(Spacer(1, 0.35 * inch))
    story.append(Paragraph("Item Index", ParagraphStyle("idx_title",
        fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=_DARK, spaceAfter=4)))
    story.append(Paragraph(
        f"{client_ref}  \u2022  Tax Year {tax_year}  \u2022  {len(df)} flagged items",
        ParagraphStyle("idx_sub", fontName="Helvetica", fontSize=9,
            textColor=_MID, leading=11, spaceAfter=0)))
    story.append(Spacer(1, 0.12 * inch))
    story.append(HRFlowable(width="100%", thickness=1, color=_DARK))
    story.append(Spacer(1, 0.18 * inch))

    # Cell styles for wrapping
    _ic  = ParagraphStyle("ic",  fontName="Helvetica",      fontSize=8, leading=11, textColor=_DARK)
    _icb = ParagraphStyle("icb", fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=_WHITE)

    idx_rows = [[
        Paragraph("#",            _icb),
        Paragraph("Transaction",  _icb),
        Paragraph("Coin",         _icb),
        Paragraph("Type",         _icb),
        Paragraph("Differential", _icb),
        Paragraph("Risk",         _icb),
        Paragraph("Action",       _icb),
    ]]
    for i, (_, row) in enumerate(df.iterrows(), 1):
        risk    = str(row.get("risk_level", ""))
        itype   = str(row.get("item_type", ""))
        bar, bg, txt_c = _risk_palette(risk)
        diff_v  = float(row.get("differential", 0))
        diff_str = f"${diff_v:,.0f}" if diff_v else "(pending)"
        _ic_risk = ParagraphStyle("icr", fontName="Helvetica-Bold",
                                  fontSize=8, leading=11, textColor=txt_c)
        # BRIDGE aggregate: compact one-liner in Transaction column
        if itype == "BRIDGE":
            amt   = float(row.get("amount_usd", 0))
            m     = amt / 1_000_000
            amt_s = f"~${m:.0f}M" if m >= 1 else f"~${amt:,.0f}"
            txn_display    = Paragraph(
                f"{row.get('transaction_id', '')} \u00b7 {amt_s}", _ic)
            action_display = "confirm ownership"
        else:
            txn_display    = Paragraph(str(row.get("transaction_id", ""))[:38], _ic)
            action_display = (
                "Memo + 8275" if row.get("memo_required") and row.get("form_8275_recommended") else
                "8275" if row.get("form_8275_recommended") else
                "Review"
            )
        idx_rows.append([
            Paragraph(str(i),         _ic),
            txn_display,
            Paragraph(str(row.get("coin", "")), _ic),
            Paragraph(itype[:18],     _ic),
            Paragraph(diff_str,       _ic),
            Paragraph(risk,           _ic_risk),
            Paragraph(action_display, _ic),
        ])

    idx_t = Table(idx_rows,
        colWidths=[0.25*inch, 1.9*inch, 0.55*inch, 1.35*inch, 0.9*inch, 0.7*inch, 0.85*inch])
    idx_style = [
        ("BACKGROUND",    (0, 0), (-1, 0),  _DARK),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  _WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [_LIGHT, _WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.5, _RULE),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ALIGN",         (4, 0), (4, -1),  "RIGHT"),
    ]
    # Risk column colouring
    for i, (_, row) in enumerate(df.iterrows(), 1):
        risk = str(row.get("risk_level", ""))
        bar, bg, txt_c = _risk_palette(risk)
        idx_style += [
            ("TEXTCOLOR",  (5, i), (5, i), txt_c),
            ("FONTNAME",   (5, i), (5, i), "Helvetica-Bold"),
            ("BACKGROUND", (5, i), (5, i), bg),
        ]
    idx_t.setStyle(TableStyle(idx_style))
    story.append(idx_t)

    story.append(PageBreak())
    return story


# ── Item card ──────────────────────────────────────────────────────────────────

def _item_card(row: "pd.Series", num: int, S: dict) -> list:
    risk     = str(row.get("risk_level", "MEDIUM"))
    coin     = str(row.get("coin", ""))
    itype    = str(row.get("item_type", ""))
    txn_id   = str(row.get("transaction_id", ""))
    diff     = float(row.get("differential", 0))
    amount   = float(row.get("amount_usd", 0))
    f8275    = bool(row.get("form_8275_recommended", False))
    memo_req = bool(row.get("memo_required", False))

    bar_c, bg_c, txt_c = _risk_palette(risk)

    # ── Header bar ────────────────────────────────────────────────────────────
    badges = []
    if f8275:
        badges.append("FORM 8275")
    if memo_req:
        badges.append("MEMO")
    badge_str = "  ".join(badges)

    hdr_data = [[
        [Paragraph(f"{coin}", S["card_coin"]),
         Paragraph(f"{itype}  \u2014  {txn_id}", S["card_type"])],
        Paragraph(badge_str, S["badge"]) if badge_str else Paragraph("", S["badge"]),
        Paragraph(f"\u25cf {risk}", S["badge"]),
    ]]
    hdr_t = Table(hdr_data, colWidths=[3.5*inch, 1.4*inch, 1.4*inch])
    hdr_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), bar_c),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING",   (0, 0), (0, 0),   10),
        ("LEFTPADDING",   (1, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("BACKGROUND",    (1, 0), (1, 0),
            colors.HexColor("#A93226") if risk == "HIGH" else colors.HexColor("#BA4A00")),
        ("BACKGROUND",    (2, 0), (2, 0),
            colors.HexColor("#922B21") if risk == "HIGH" else colors.HexColor("#A04000")),
        ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
    ]))

    # ── Body: treatment | differential | action ───────────────────────────────
    con_text = _short_treatment(
        str(row.get("conservative_treatment", "")), itype, "con")
    mod_text = _short_treatment(
        str(row.get("moderate_treatment", "")), itype, "mod")
    auth_str = _short_authority(
        str(row.get("authority_conservative", "")),
        str(row.get("authority_moderate", "")))
    action_str = _short_action(str(row.get("partner_action", "")),
                               item_type=itype, f8275=f8275, memo_req=memo_req)

    # Differential display
    is_liquidation = "LIQUIDATION" in itype.upper()
    if diff > 0:
        diff_str   = f"${diff:,.0f}"
        diff_label = "DIFFERENTIAL"
        diff_note  = ""
        diff_c     = txt_c
        diff_size  = 20
    elif is_liquidation and amount > 0:
        # No mark price yet — show the full loss amount in large red
        diff_str   = f"${amount:,.0f}"
        diff_label = "LOSS AT ISSUE"
        diff_note  = "differential pending\nmark price required"
        diff_c     = _RED
        diff_size  = 18
    else:
        diff_str   = f"${amount:,.0f}"
        diff_label = "AMOUNT AT ISSUE"
        diff_note  = "differential pending"
        diff_c     = _MID
        diff_size  = 18

    diff_style = ParagraphStyle("dv", fontName="Helvetica-Bold",
        fontSize=diff_size, leading=diff_size + 4, textColor=diff_c, alignment=TA_CENTER)

    is_funding = "FUNDING" in itype.upper()
    if is_funding:
        agg_text  = _short_treatment("", itype, "agg")
        agg_delta = float(row.get("aggressive_delta", 0) or 0)
        net_amt   = float(row.get("amount_usd", 0))
        # §163(d) cap delta label: how much MORE the aggressive path saves vs. conservative
        # when the §163(d) cap fully binds (worst case)
        agg_delta_label = (
            f"AGGRESSIVE  \u2014  +${agg_delta:,.0f} vs. Con if cap binds"
            if agg_delta > 0 else "AGGRESSIVE"
        )
        # Mod vs Con: a timing difference — deferred to close, no §163(d) cap
        mod_label = "MODERATE  \u2014  RECOMMENDED  (no §163(d) cap)"
        treat_col = [
            Paragraph("CONSERVATIVE", S["card_label"]),
            Paragraph(con_text, S["card_body"]),
            Spacer(1, 5),
            Paragraph(mod_label, S["card_label"]),
            Paragraph(mod_text, S["card_body"]),
            Spacer(1, 5),
            Paragraph(agg_delta_label, S["card_label"]),
            Paragraph(agg_text, S["card_body"]),
            Spacer(1, 5),
            Paragraph("AUTHORITY", S["card_label"]),
            Paragraph(auth_str, ParagraphStyle("auth", fontName="Helvetica",
                fontSize=7, leading=9, textColor=_MID)),
        ]
    else:
        treat_col = [
            Paragraph("CONSERVATIVE", S["card_label"]),
            Paragraph(con_text, S["card_body"]),
            Spacer(1, 6),
            Paragraph("MODERATE", S["card_label"]),
            Paragraph(mod_text, S["card_body"]),
            Spacer(1, 6),
            Paragraph("AUTHORITY", S["card_label"]),
            Paragraph(auth_str, ParagraphStyle("auth", fontName="Helvetica",
                fontSize=7, leading=9, textColor=_MID)),
        ]

    if is_funding and agg_delta > 0:
        # Two-tier delta: aggressive upside (avoids §163(d) cap) + mod vs con (timing)
        timing_note = "Mod vs Con: timing\ndeferred to lot close"
        diff_col = [
            Spacer(1, 4),
            Paragraph("AGG vs CON UPSIDE", S["diff_label"]),
            Paragraph(f"${agg_delta:,.0f}", ParagraphStyle("dv_agg",
                fontName="Helvetica-Bold", fontSize=18, leading=22,
                textColor=_RED, alignment=TA_CENTER)),
            Spacer(1, 2),
            Paragraph("if \u00a7163(d) cap fully binds", S["diff_note"]),
            Spacer(1, 10),
            Paragraph("MOD vs CON", S["diff_label"]),
            Paragraph(timing_note, ParagraphStyle("dv_mod",
                fontName="Helvetica", fontSize=7, leading=10,
                textColor=_MID, alignment=TA_CENTER)),
        ]
    else:
        diff_col = [
            Spacer(1, 8),
            Paragraph(diff_label, S["diff_label"]),
            Paragraph(diff_str, diff_style),
            Spacer(1, 4),
            Paragraph(diff_note, S["diff_note"]),
        ]

    action_col = [
        Paragraph("PARTNER ACTION", S["action_label"]),
        Paragraph(action_str, S["action_body"]),
        Spacer(1, 8),
        Paragraph(f"Amount at issue: ${amount:,.0f}", ParagraphStyle(
            "amt", fontName="Helvetica", fontSize=7, textColor=_MID, leading=9)),
    ]

    body_data = [[treat_col, diff_col, action_col]]
    body_t = Table(body_data, colWidths=[3.2*inch, 1.5*inch, 1.6*inch])
    body_t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), bg_c),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LINEAFTER",     (0, 0), (0, 0),   0.5, _RULE),
        ("LINEAFTER",     (1, 0), (1, 0),   0.5, _RULE),
        ("ALIGN",         (1, 0), (1, 0),   "CENTER"),
        ("VALIGN",        (1, 0), (1, 0),   "MIDDLE"),
    ]))

    # Left accent bar (thick colored strip)
    accent_data = [[""]]
    accent_t = Table(accent_data, colWidths=[0.12 * inch], rowHeights=[None])
    accent_t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bar_c),
        ("TOPPADDING",    (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
    ]))

    # Outer wrapper: accent | content
    outer_data = [[accent_t, [hdr_t, body_t]]]
    outer_t = Table(outer_data, colWidths=[0.12*inch, 6.18*inch])
    outer_t.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
        ("TOPPADDING",    (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("BOX",           (0, 0), (-1, -1), 0.5, _RULE),
    ]))

    return [KeepTogether([outer_t]), Spacer(1, 0.18 * inch)]


# ── Main export ────────────────────────────────────────────────────────────────

def generate_flagged_pdf(
    report_path: str,
    output_path: str,
    client_ref: str = "MATTER-[NUMBER]",
    tax_year: int = 2025,
    net_gl: float = 0.0,
    st_gl: float = 0.0,
    lt_gl: float = 0.0,
    gl_by_treatment: dict | None = None,
) -> str:
    df = pd.read_csv(report_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temp file in the same directory first so the build never
    # touches the destination until it's complete.  Then atomically replace.
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".pdf", dir=out_path.parent)
    os.close(tmp_fd)

    try:
        doc = SimpleDocTemplate(
            tmp_path, pagesize=letter,
            leftMargin=0.65*inch, rightMargin=0.65*inch,
            topMargin=0.65*inch, bottomMargin=0.65*inch,
        )
        S = _S()
        story = _exec_summary(df, client_ref, tax_year, net_gl, st_gl, lt_gl, S,
                               gl_by_treatment=gl_by_treatment)
        story += _cover(df, client_ref, tax_year, S)
        # LOW-risk rows appear in the Item Index only — no detail card needed
        card_rows = df[df["risk_level"].str.upper() != "LOW"]
        for i, (_, row) in enumerate(card_rows.iterrows(), 1):
            story += _item_card(row, i, S)
        story.append(Spacer(1, 0.2 * inch))
        disclaimer_data = [[Paragraph(
            "Generated by ChainTax  \u2022  For tax professional use only  \u2022  "
            "Partner review required before filing",
            ParagraphStyle("disc", fontName="Helvetica-Bold", fontSize=7, leading=9,
                textColor=_WHITE, alignment=TA_CENTER),
        )]]
        disc_t = Table(disclaimer_data, colWidths=[6.3 * inch])
        disc_t.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, -1), _DARK),
            ("TOPPADDING",    (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING",   (0, 0), (-1, -1), 10),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ]))
        story.append(disc_t)
        doc.build(story)
    except Exception:
        # Clean up temp file if build itself fails
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    # Delete old file first — on Windows, os.replace() can silently fail or be
    # blocked when the destination is open in a PDF viewer.  Deleting first
    # ensures we don't accidentally leave a stale file in place.
    if out_path.exists():
        try:
            out_path.unlink()
        except PermissionError:
            # File is locked (open in viewer).  Save new PDF as _new.pdf and
            # raise a clear, actionable error.
            fallback = str(out_path.with_stem(out_path.stem + "_new"))
            shutil.move(tmp_path, fallback)
            raise PermissionError(
                f"'{out_path.name}' is open in a PDF viewer — close it, then re-run.\n"
                f"  Updated PDF saved here in the meantime: {fallback}"
            )

    shutil.move(tmp_path, output_path)

    return output_path


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    report = sys.argv[1] if len(sys.argv) > 1 else "output/whale/2025/flagged_report_2025.csv"
    out    = sys.argv[2] if len(sys.argv) > 2 else report.replace(".csv", ".pdf")
    ref    = sys.argv[3] if len(sys.argv) > 3 else "MATTER-[NUMBER]"
    year   = int(sys.argv[4]) if len(sys.argv) > 4 else 2025
    print(f"Generating: {out}")
    generate_flagged_pdf(report, out, client_ref=ref, tax_year=year)
    print("Done.")
