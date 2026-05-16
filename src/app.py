"""
src/app.py -- ChainTax Streamlit webapp

Run:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent  # src/ -> ChainTax/

# -- Page config ----------------------------------------------------------------

st.set_page_config(
    page_title="ChainTax",
    page_icon="chain",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -- Custom CSS -----------------------------------------------------------------
st.markdown("""
<style>
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

.ct-header {
    background: linear-gradient(135deg, #1C1C1E 0%, #2C2C2E 100%);
    border-radius: 12px;
    padding: 1.4rem 2rem 1.2rem;
    margin-bottom: 1.4rem;
    display: flex;
    align-items: baseline;
    gap: 1rem;
}
.ct-header h1 { color: #FFFFFF; font-size: 1.7rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
.ct-header span { color: #8E8E93; font-size: 0.85rem; font-weight: 400; }

h2, h3 { letter-spacing: -0.3px; }

[data-testid="stMetric"] {
    background: #F2F2F7;
    border-radius: 10px;
    padding: 0.7rem 1rem;
}
[data-testid="stMetricLabel"] { font-size: 0.72rem; color: #6E6E73; font-weight: 500; }
[data-testid="stMetricValue"] { font-size: 1.25rem; font-weight: 700; color: #1C1C1E; }

[data-testid="stButton"] > button[kind="primary"] {
    background: #1C1C1E; border: none; border-radius: 8px;
    color: #FFFFFF; font-weight: 600; letter-spacing: 0.2px;
}
[data-testid="stButton"] > button[kind="primary"]:hover { background: #3A3A3C; }
[data-testid="stDownloadButton"] > button { border-radius: 8px; font-weight: 500; }
[data-testid="stDataFrame"] th { background: #1C1C1E !important; color: #FFFFFF !important; }
hr { border-top: 1px solid #E5E5EA; margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

# -- Brand header ---------------------------------------------------------------
st.markdown(
    '<div class="ct-header">'
    '<h1>ChainTax</h1>'
    '<span>Partner-ready crypto tax analysis -- Hyperliquid + EVM</span>'
    '</div>',
    unsafe_allow_html=True,
)

# -- Inputs ---------------------------------------------------------------------

with st.container(border=True):
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    with col1:
        client = st.text_input(
            "Client",
            value="",
            help="Must match a folder in data/processed/ (e.g. whale, wynn)",
            placeholder="whale / wynn",
        )
    with col2:
        tax_year = st.selectbox("Tax Year", [2025, 2024], index=0)
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        view_btn = st.button("View Results", type="primary", use_container_width=True)
    with col4:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("Re-run Pipeline", use_container_width=True)

# -- Pipeline execution ---------------------------------------------------------

_PROGRESS = {
    "[1/6]":                    0.05,
    "Loading":                  0.10,
    "Classifying liquidations": 0.25,
    "Classifying funding":      0.35,
    "Building in-memory":       0.45,
    "Running straddle":         0.55,
    "Running SpecID":           0.65,
    "Total flagged":            0.70,
    "[2/6]":                    0.72,
    "[3/6]":                    0.80,
    "[4/6]":                    0.87,
    "Treatment comparison":     0.90,
    "[5/6]":                    0.93,
    "[6/6]":                    0.96,
    "Pipeline complete":        1.00,
}


def _run_pipeline(client: str, tax_year: int) -> tuple[bool, list[str]]:
    cmd = [
        sys.executable, "-m", "src.main",
        client,
        "--year", str(tax_year),
        "--full",
    ]
    progress_bar = st.progress(0.0, text="Starting pipeline...")
    log_box = st.expander("Pipeline log", expanded=False)
    log_lines: list[str] = []

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=ROOT,
    )
    for raw in proc.stdout:
        line = raw.rstrip()
        log_lines.append(line)
        for marker, pct in _PROGRESS.items():
            if marker in line:
                progress_bar.progress(pct, text=line.strip())
                break
    proc.wait()

    with log_box:
        st.code("\n".join(log_lines), language="")

    if proc.returncode != 0:
        progress_bar.empty()
        return False, log_lines

    progress_bar.progress(1.0, text="Done.")
    return True, log_lines


# -- Results display ------------------------------------------------------------

def _show_results(client: str, tax_year: int) -> None:
    out_dir     = ROOT / "output" / client / str(tax_year)
    flagged_csv = out_dir / f"flagged_report_{tax_year}.csv"
    form_csv    = out_dir / f"form_8949_{tax_year}.csv"
    branded_pdf = out_dir / f"{client}_ChainTax_Report_{tax_year}.pdf"
    generic_pdf = out_dir / f"flagged_report_{tax_year}.pdf"

    if not flagged_csv.exists():
        st.warning("No output files found -- did the pipeline run successfully?")
        return

    df      = pd.read_csv(flagged_csv)
    form_df = pd.read_csv(form_csv) if form_csv.exists() else pd.DataFrame()

    high_n     = int((df["risk_level"] == "HIGH").sum())
    med_n      = int((df["risk_level"] == "MEDIUM").sum())
    f8275_n    = int(df["form_8275_recommended"].sum()) if "form_8275_recommended" in df.columns else 0
    total_diff = float(df["differential"].sum())         if "differential" in df.columns else 0.0

    # -- Load metrics: prefer live source files, fall back to summary.json -----
    merged_csv   = ROOT / "postprocess" / "unified" / f"{client}_merged.csv"
    fees_csv     = ROOT / "postprocess" / "fees"    / f"{client}_fees.csv"
    summary_json = out_dir / "summary.json"

    hl_count = evm_count = bridge_count = 0
    hl_fees = evm_fees = funding_paid = 0.0
    net_gl = st_gl = lt_gl = 0.0
    _using_summary = False

    if merged_csv.exists():
        m = pd.read_csv(merged_csv, usecols=["source", "event_type"])
        hl_count     = int((m["source"] == "hyperliquid").sum())
        evm_count    = int((m["source"] == "evm").sum())
        bridge_count = int((m["event_type"] == "BRIDGE").sum())

    if fees_csv.exists():
        f = pd.read_csv(fees_csv)
        hl_fees      = float(f.loc[f["fee_type"] == "exchange_fee", "amount_usd"].sum())
        evm_fees     = float(f.loc[f["fee_type"] == "evm_gas",      "amount_usd"].sum())
        funding_paid = float(f.loc[f["fee_type"] == "funding_paid", "amount_usd"].sum())

    if not form_df.empty:
        net_gl = float(form_df["gain_loss"].sum())
        st_gl  = float(form_df[form_df["term"] == "SHORT"]["gain_loss"].sum())
        lt_gl  = float(form_df[form_df["term"] == "LONG"]["gain_loss"].sum())

    # Guard 1: master files absent (fresh clone) — read counts/fees from summary.json
    if (hl_count == 0 or hl_fees == 0.0) and summary_json.exists():
        with open(summary_json) as _fh:
            _sm = json.load(_fh).get("metrics", {})
        if hl_count == 0:
            hl_count     = _sm.get("hl_events", 0)
            evm_count    = _sm.get("evm_events", 0)
            bridge_count = _sm.get("bridges", 0)
        if hl_fees == 0.0:
            hl_fees      = _sm.get("hl_fees", 0.0)
            evm_fees     = _sm.get("evm_gas_fees", 0.0)
            funding_paid = _sm.get("funding_paid", 0.0)

    # Guard 2: pruned form_8949 produces misleading sum — use summary.json for Net G/L
    if summary_json.exists():
        with open(summary_json) as _fh:
            _sm2 = json.load(_fh).get("metrics", {})
        if "net_gl" in _sm2:
            net_gl = _sm2["net_gl"]
            st_gl  = _sm2.get("st_gl", st_gl)
            lt_gl  = _sm2.get("lt_gl", lt_gl)

    # -- Executive Summary (always visible, outside tabs) -----------------------
    st.subheader(f"Executive Summary -- {client.upper()} {tax_year}")

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("HL Events",           f"{hl_count:,}",           help="Hyperliquid fills + funding rows")
    r1c2.metric("EVM Events",          f"{evm_count:,}",          help="On-chain transfers, swaps, bridges")
    r1c3.metric("Non-taxable Bridges", f"{bridge_count:,}",       help="HL <-> EVM same-owner USDC transfers")
    r1c4.metric("Flagged Items",       f"{high_n} HIGH / {med_n} MED",
                help="Items requiring partner review or Form 8275")

    st.markdown("<br>", unsafe_allow_html=True)

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Net G/L -- Form 8949",  f"${net_gl:,.0f}",
                help=f"Short-term ${st_gl:,.0f} | Long-term ${lt_gl:,.0f}")
    r2c2.metric("HL Exchange Fees",      f"${hl_fees:,.0f}",      help="Sec. 1001 -- embedded in basis")
    r2c3.metric("Funding Paid (163d)",   f"${funding_paid:,.0f}", help="Subject to NII cap (conservative)")
    r2c4.metric("EVM Gas Fees",          f"${evm_fees:,.0f}",     help="Sec. 162/212 investment transaction cost")

    if not form_df.empty:
        est_tax = st_gl * 0.37 + lt_gl * 0.238
        st.divider()
        st.caption("Year-End Federal Tax Projection (Form 8949 positions only -- state tax not included)")
        pc1, pc2, pc3, pc4 = st.columns(4)
        pc1.metric("Short-term G/L",   f"${st_gl:,.0f}",   help="Ordinary rate -- 37% for HNW")
        pc2.metric("Long-term G/L",    f"${lt_gl:,.0f}",   help="Preferred rate -- 23.8% incl. NIIT")
        pc3.metric("Est. Federal Tax", f"${est_tax:,.0f}",  help="ST x 37% + LT x 23.8%")
        pc4.metric("Form 8275 Items",  f"{f8275_n}",        help="Items where disclosure is recommended")

    # -- 3-Treatment Comparison Table (from treatment_comparison CSV) -----------
    cmp_csv = out_dir / f"treatment_comparison_{tax_year}.csv"
    if cmp_csv.exists():
        st.divider()
        st.markdown("**Funding Treatment Comparison — Net G/L (Form 8949)**")
        cmp_raw = pd.read_csv(cmp_csv)
        _LABELS = {
            "conservative": "Conservative",
            "moderate":     "Moderate (Rec.)",
            "aggressive":   "Aggressive",
        }
        _NOTES = {
            "conservative": "Sec. 163(d) deduction -- NII cap applies",
            "moderate":     "Basis adjustment -- no cap; deferred to close",
            "aggressive":   "Sec. 165(c)(2) ordinary expense -- Form 8275 required",
        }
        cmp_rows = []
        for _, r in cmp_raw.iterrows():
            t = str(r["treatment"])
            ng = float(r["net_gl"])
            sg = float(r["st_gl"])
            lg = float(r["lt_gl"])
            vs = float(r["vs_conservative"])
            cmp_rows.append({
                "Treatment":     _LABELS.get(t, t),
                "Net G/L":       f"${ng:,.0f}",
                "Short-term":    f"${sg:,.0f}",
                "Long-term":     f"${lg:,.0f}",
                "vs Conservative": f"+${vs:,.0f}" if vs > 0 else ("--" if vs == 0 else f"-${abs(vs):,.0f}"),
                "Notes":         _NOTES.get(t, ""),
                "_treatment":    t,
            })
        cmp_df = pd.DataFrame(cmp_rows)

        def _style_cmp(df: pd.DataFrame) -> pd.DataFrame:
            styles = pd.DataFrame("", index=df.index, columns=df.columns)
            for i in df.index:
                t = df.at[i, "_treatment"]
                if t == "moderate":
                    styles.loc[i, :] = "background-color: #EAFAF1; font-weight: 600"
                elif t == "aggressive":
                    styles.at[i, "vs Conservative"] = "color: #C0392B; font-weight: 700"
            return styles

        st.dataframe(
            cmp_df.style.apply(_style_cmp, axis=None).hide(axis="columns", subset=["_treatment"]),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Treatment":      st.column_config.TextColumn("Treatment",       width="medium"),
                "Net G/L":        st.column_config.TextColumn("Net G/L (8949)", width="small"),
                "Short-term":     st.column_config.TextColumn("Short-term",      width="small"),
                "Long-term":      st.column_config.TextColumn("Long-term",       width="small"),
                "vs Conservative":st.column_config.TextColumn("vs Conservative", width="small"),
                "Notes":          st.column_config.TextColumn("Notes",           width="large"),
            },
        )
        st.caption(
            "All three treatments computed in a single run. "
            "**Moderate (green)** is the canonical Form 8949 filing position. "
            "Aggressive requires Form 8275 disclosure."
        )

    st.divider()

    # -- Tabs -------------------------------------------------------------------
    tab_flagged, tab_funding, tab_benefit, tab_export = st.tabs([
        "Flagged Items", "Funding Analysis", "Tax Benefit Summary", "Export"
    ])

    # ── Tab 1: Flagged Items ───────────────────────────────────────────────────
    with tab_flagged:
        display_cols = [
            "risk_level", "item_type", "coin", "differential",
            "conservative_treatment", "moderate_treatment", "partner_action",
        ]
        show_df = df[[c for c in display_cols if c in df.columns]].copy()
        if "differential" in show_df.columns:
            show_df["differential"] = show_df["differential"].apply(
                lambda x: f"${float(x):,.0f}" if pd.notna(x) and str(x) != "" else "--"
            )

        def _row_color(row):
            if row.get("risk_level") == "HIGH":
                return ["background-color: #FDEDEC"] * len(row)
            if row.get("risk_level") == "MEDIUM":
                return ["background-color: #FEF5EC"] * len(row)
            return [""] * len(row)

        st.dataframe(
            show_df.style.apply(_row_color, axis=1),
            use_container_width=True,
            hide_index=True,
            column_config={
                "risk_level":             st.column_config.TextColumn("Risk",         width="small"),
                "item_type":              st.column_config.TextColumn("Type",         width="medium"),
                "coin":                   st.column_config.TextColumn("Coin",         width="small"),
                "differential":           st.column_config.TextColumn("Differential", width="small"),
                "conservative_treatment": st.column_config.TextColumn("Conservative", width="large"),
                "moderate_treatment":     st.column_config.TextColumn("Moderate",     width="large"),
                "partner_action":         st.column_config.TextColumn("Action",       width="large"),
            },
        )

    # ── Tab 2: Funding Analysis ────────────────────────────────────────────────
    with tab_funding:
        funding_df = (
            df[df["item_type"] == "FUNDING_PAYMENT"].copy()
            if "item_type" in df.columns else pd.DataFrame()
        )

        if funding_df.empty:
            st.info("No funding payment items for this client / year.")
        else:
            st.caption(
                "All three treatments are computed from a single pipeline run. "
                "The comparison table above shows the net G/L impact of each election."
            )

            rows = []
            for _, r in funding_df.iterrows():
                net       = float(r.get("amount_usd", 0))
                agg_delta = float(r.get("aggressive_delta", 0) or 0)
                rows.append({
                    "Coin":        r["coin"],
                    "Net Funding": f"${net:,.0f}",
                    "Conservative": str(r.get("conservative_treatment", "--")),
                    "Moderate":    str(r.get("moderate_treatment", "--")),
                    "Aggressive":  str(r.get("aggressive_treatment", "--")),
                    "Agg vs Con":  f"${agg_delta:,.0f}" if agg_delta else "--",
                    "Risk":        str(r.get("risk_level", "")),
                })

            cmp_df = pd.DataFrame(rows)

            def _style_funding(df: pd.DataFrame) -> pd.DataFrame:
                """Cell-level styles: risk row bg, green Moderate col, red Agg delta."""
                styles = pd.DataFrame("", index=df.index, columns=df.columns)

                # Row background by risk level
                for i in df.index:
                    risk = df.at[i, "Risk"]
                    bg = "#FDEDEC" if risk == "HIGH" else "#FEF5EC" if risk == "MEDIUM" else ""
                    if bg:
                        styles.loc[i, :] = f"background-color: {bg}"

                # Moderate column: green highlight (overrides row bg)
                styles["Moderate"] = "background-color: #EAFAF1; font-weight: 600"

                # Agg vs Con: red bold if positive
                for i in df.index:
                    val = df.at[i, "Agg vs Con"]
                    if val != "--":
                        try:
                            v = float(str(val).replace("$", "").replace(",", ""))
                            if v > 0:
                                styles.at[i, "Agg vs Con"] = "color: #C0392B; font-weight: 700"
                        except (ValueError, TypeError):
                            pass

                return styles

            st.dataframe(
                cmp_df.style.apply(_style_funding, axis=None),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Coin":         st.column_config.TextColumn("Coin",              width="small"),
                    "Net Funding":  st.column_config.TextColumn("Net Funding",       width="small"),
                    "Conservative": st.column_config.TextColumn("Conservative",      width="large"),
                    "Moderate":     st.column_config.TextColumn("Moderate (Rec.)",   width="large"),
                    "Aggressive":   st.column_config.TextColumn("Aggressive",        width="large"),
                    "Agg vs Con":   st.column_config.TextColumn("Agg vs Con Delta",  width="small"),
                    "Risk":         st.column_config.TextColumn("Risk",              width="small"),
                },
            )

            st.caption(
                "**Conservative:** Sec. 163(d) deduction -- capped at net investment income; may carry forward.  \n"
                "**Moderate (green):** Basis adjustment -- no cap; deferred to close; recommended for HNW.  \n"
                "**Aggressive:** Sec. 165(c)(2) ordinary expense -- fully deductible now; Form 8275 required.  \n"
                "**Agg vs Con Delta (red):** Estimated additional benefit if Sec. 163(d) cap fully binds."
            )

    # ── Tab 3: Tax Benefit Summary ─────────────────────────────────────────────
    with tab_benefit:
        funding_df2 = (
            df[df["item_type"] == "FUNDING_PAYMENT"].copy()
            if "item_type" in df.columns else pd.DataFrame()
        )

        if funding_df2.empty:
            st.info("No funding data available -- tax benefit analysis requires funding payment rows.")
        else:
            total_funding_paid = float(funding_df2["amount_usd"].astype(float).sum())
            total_agg_delta    = float(funding_df2["aggressive_delta"].fillna(0).astype(float).sum())
            total_differential = float(funding_df2["differential"].fillna(0).astype(float).sum())
            high_funding_coins = funding_df2[funding_df2["risk_level"] == "HIGH"]["coin"].tolist()

            # Summary callout
            st.markdown(
                f"""
                <div style="background:#F0F4FF;border-left:4px solid #1C1C1E;
                            border-radius:6px;padding:1rem 1.2rem;margin-bottom:1rem">
                <b>Treatment Election Summary</b><br>
                This client paid <b>${total_funding_paid:,.0f}</b> net funding in {tax_year}.
                Under <b>Conservative</b> treatment (Sec. 163(d)), this deduction is capped at
                net investment income -- any excess suspends and carries forward.
                Under <b>Moderate</b> (basis adjustment), the full amount embeds into lot basis
                with no cap -- deferred but guaranteed at close.
                Under <b>Aggressive</b> (Sec. 165(c)(2)), it is deducted as an ordinary expense
                immediately -- highest benefit, no settled authority, Form 8275 required.
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Key metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Total Funding Paid",
                f"${total_funding_paid:,.0f}",
                help="Sum of net funding paid across all flagged coins",
            )
            m2.metric(
                "163(d) Suspension Risk",
                f"${total_funding_paid * 0.37:,.0f}",
                help="Tax value at risk if NII insufficient to absorb Sec. 163(d) deduction (@ 37%)",
            )
            m3.metric(
                "Moderate vs Con (timing)",
                f"${total_differential:,.0f}",
                help="Estimated benefit of Moderate over Conservative if 163(d) cap partially binds",
            )
            m4.metric(
                "Aggressive Extra Benefit",
                f"${total_agg_delta:,.0f}",
                help="Additional benefit of Aggressive over Conservative if 163(d) cap fully binds",
            )

            st.divider()

            # Per-coin benefit table
            st.markdown("**Per-Coin Breakdown**")
            benefit_rows = []
            for _, r in funding_df2.iterrows():
                net       = float(r.get("amount_usd", 0))
                agg_delta = float(r.get("aggressive_delta", 0) or 0)
                diff      = float(r.get("differential", 0) or 0)
                risk      = str(r.get("risk_level", ""))
                tax_at_risk = net * 0.37

                benefit_rows.append({
                    "Coin":              r["coin"],
                    "Net Funding":       f"${net:,.0f}",
                    "Con Tax at Risk":   f"${tax_at_risk:,.0f}",
                    "Mod Benefit":       f"${diff:,.0f}" if diff else "--",
                    "Agg Extra Benefit": f"${agg_delta:,.0f}" if agg_delta > 0 else "--",
                    "Recommended":       "Moderate" if risk in ("HIGH", "MEDIUM") else "Conservative",
                    "Risk":              risk,
                })

            benefit_df = pd.DataFrame(benefit_rows)

            def _benefit_row_style(row):
                risk = row.get("Risk", "")
                bg = "#FDEDEC" if risk == "HIGH" else "#FEF5EC" if risk == "MEDIUM" else ""
                return [f"background-color: {bg}"] * len(row) if bg else [""] * len(row)

            def _rec_style(val):
                if val == "Moderate":
                    return "background-color: #EAFAF1; font-weight: 700; color: #1A7A4A"
                return ""

            styled_benefit = (
                benefit_df.style
                .apply(_benefit_row_style, axis=1)
                .map(_rec_style, subset=["Recommended"])
            )

            st.dataframe(
                styled_benefit,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Coin":              st.column_config.TextColumn("Coin",             width="small"),
                    "Net Funding":       st.column_config.TextColumn("Net Funding",      width="small"),
                    "Con Tax at Risk":   st.column_config.TextColumn("Con. Tax at Risk", width="small",
                                         help="Tax value at risk if Sec. 163(d) cap binds (@ 37%)"),
                    "Mod Benefit":       st.column_config.TextColumn("Mod. Benefit",     width="small",
                                         help="Estimated timing benefit of Moderate over Conservative"),
                    "Agg Extra Benefit": st.column_config.TextColumn("Agg. Extra",       width="small",
                                         help="Additional benefit of Aggressive over Moderate if cap fully binds"),
                    "Recommended":       st.column_config.TextColumn("Recommended",      width="small"),
                    "Risk":              st.column_config.TextColumn("Risk",             width="small"),
                },
            )

            # Recommendation box
            if high_funding_coins:
                rec_coins = ", ".join(high_funding_coins)
                st.success(
                    f"**Recommendation: Moderate (basis adjustment)** for {rec_coins}.  \n"
                    f"Aggressive treatment embeds funding into lot basis per-event, avoiding the "
                    f"Sec. 163(d) cap -- potential additional benefit **${total_agg_delta:,.0f}** "
                    f"if the cap fully binds. However, Aggressive has no settled authority and "
                    f"requires Form 8275. Moderate captures the same economic result with lower risk."
                )
            else:
                st.info(
                    "No HIGH-risk funding coins. Conservative or Moderate treatment is appropriate."
                )

    # ── Tab 4: Export ─────────────────────────────────────────────────────────
    with tab_export:
        e1, e2, e3 = st.columns(3)

        pdf_file = branded_pdf if branded_pdf.exists() else generic_pdf
        if pdf_file.exists():
            with open(pdf_file, "rb") as fh:
                e1.download_button(
                    label="Partner PDF Report",
                    data=fh.read(),
                    file_name=pdf_file.name,
                    mime="application/pdf",
                    use_container_width=True,
                    type="primary",
                )
        else:
            e1.button("Partner PDF Report", disabled=True, use_container_width=True,
                      help="Run the pipeline to generate the PDF.")

        if flagged_csv.exists():
            with open(flagged_csv, "rb") as fh:
                e2.download_button(
                    label="Flagged Items CSV",
                    data=fh.read(),
                    file_name=flagged_csv.name,
                    mime="text/csv",
                    use_container_width=True,
                )

        if form_csv.exists():
            with open(form_csv, "rb") as fh:
                e3.download_button(
                    label="Form 8949 CSV",
                    data=fh.read(),
                    file_name=form_csv.name,
                    mime="text/csv",
                    use_container_width=True,
                )

        # Supplemental files
        merged_out = out_dir / "unified_merged.csv"
        if merged_out.exists():
            st.markdown("<br>", unsafe_allow_html=True)
            with open(merged_out, "rb") as fh:
                st.download_button(
                    label="Unified Event Timeline (HL + EVM merged)",
                    data=fh.read(),
                    file_name=merged_out.name,
                    mime="text/csv",
                    use_container_width=True,
                )


# -- Summary regeneration after Re-run Pipeline --------------------------------

def _regenerate_summary(client: str, tax_year: int) -> None:
    """Rebuild summary.json from freshly-generated full-data pipeline outputs."""
    import datetime as _dt

    out_dir    = ROOT / "output" / client / str(tax_year)
    merged_csv = ROOT / "postprocess" / "unified" / f"{client}_merged.csv"
    fees_csv   = ROOT / "postprocess" / "fees"    / f"{client}_fees.csv"
    cmp_csv    = out_dir / f"treatment_comparison_{tax_year}.csv"
    flag_csv   = out_dir / f"flagged_report_{tax_year}.csv"

    metrics: dict = {}

    if merged_csv.exists():
        m = pd.read_csv(merged_csv, usecols=["source", "event_type"])
        metrics["hl_events"]  = int((m["source"] == "hyperliquid").sum())
        metrics["evm_events"] = int((m["source"] == "evm").sum())
        metrics["bridges"]    = int((m["event_type"] == "BRIDGE").sum())

    if fees_csv.exists():
        f = pd.read_csv(fees_csv)
        metrics["hl_fees"]      = round(float(f.loc[f["fee_type"] == "exchange_fee", "amount_usd"].sum()), 2)
        metrics["evm_gas_fees"] = round(float(f.loc[f["fee_type"] == "evm_gas",      "amount_usd"].sum()), 2)
        metrics["funding_paid"] = round(float(f.loc[f["fee_type"] == "funding_paid", "amount_usd"].sum()), 2)

    if cmp_csv.exists():
        cmp = pd.read_csv(cmp_csv)
        mod = cmp[cmp["treatment"] == "moderate"]
        if not mod.empty:
            metrics["net_gl"] = round(float(mod.iloc[0]["net_gl"]), 2)
            metrics["st_gl"]  = round(float(mod.iloc[0]["st_gl"]), 2)
            metrics["lt_gl"]  = round(float(mod.iloc[0]["lt_gl"]), 2)

    if flag_csv.exists():
        df = pd.read_csv(flag_csv)
        if "form_8275_recommended" in df.columns:
            metrics["form_8275_items"] = int(df["form_8275_recommended"].sum())

    if metrics:
        summary = {
            "client": client,
            "tax_year": tax_year,
            "generated_at": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
            "note": "Auto-generated after pipeline run.",
            "metrics": metrics,
        }
        with open(out_dir / "summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)


# -- Main flow ------------------------------------------------------------------

def _demo_caption(client: str, tax_year: int) -> None:
    """Show a one-time explanatory caption for the shipped wynn demo data."""
    if client != "wynn":
        return
    sj = ROOT / "output" / client / str(tax_year) / "summary.json"
    hl = 538_740
    evm = 2_887
    if sj.exists():
        _m = json.load(open(sj)).get("metrics", {})
        hl  = _m.get("hl_events", hl)
        evm = _m.get("evm_events", evm)
    st.caption(
        f"Demo data: {hl:,} HL events and {evm:,} EVM events from a public "
        "Hyperliquid whale wallet. Headline metrics are precomputed from the "
        "full dataset; transaction-level CSVs are sampled (~3,500 rows) to keep "
        "the repo small. Click **Re-run Pipeline** (5-10 min) to regenerate from raw data."
    )


def _has_cached_results(c: str, y: int) -> bool:
    return (ROOT / "output" / c / str(y) / f"flagged_report_{y}.csv").exists()


def _cached_date_label(c: str, y: int) -> str:
    """Return human-readable mtime of flagged_report CSV for the cache banner."""
    import datetime as _dt
    p = ROOT / "output" / c / str(y) / f"flagged_report_{y}.csv"
    if p.exists():
        ts = p.stat().st_mtime
        return _dt.datetime.fromtimestamp(ts).strftime("%b %d, %Y at %H:%M")
    return ""


if view_btn:
    if not client.strip():
        st.error("Enter a client name.")
    else:
        client = client.strip().lower()
        if _has_cached_results(client, tax_year):
            st.caption(
                f"Showing cached results from {_cached_date_label(client, tax_year)}. "
                "Click **Re-run Pipeline** to regenerate from raw data."
            )
            _demo_caption(client, tax_year)
            _show_results(client, tax_year)
        else:
            st.info(
                f"No cached results for **{client}** {tax_year}. "
                "Click **Re-run Pipeline** to compute."
            )

elif run_btn:
    if not client.strip():
        st.error("Enter a client name.")
    else:
        client = client.strip().lower()
        processed_dir = ROOT / "data" / "processed" / client
        if not processed_dir.exists():
            st.error(
                f"No processed data found for **{client}**.  \n"
                f"Run first: `python -m src.ingestion.ingest_hyperliquid {client}`"
            )
        else:
            ok, _ = _run_pipeline(client, tax_year)
            if ok:
                _regenerate_summary(client, tax_year)
                st.success(f"Pipeline complete -- {client.upper()} {tax_year}")
                _show_results(client, tax_year)
            else:
                st.error("Pipeline failed -- see log above.")

elif client.strip() and _has_cached_results(client.strip().lower(), tax_year):
    client = client.strip().lower()
    st.caption(
        f"Showing cached results from {_cached_date_label(client, tax_year)}. "
        "Click **Re-run Pipeline** to regenerate from raw data."
    )
    _demo_caption(client, tax_year)
    _show_results(client, tax_year)
