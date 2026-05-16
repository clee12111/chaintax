"""
evm_parser.py — Normalize Alchemy / DeBank / Zerion CSV exports to unified EVM rows.

Unified row schema:
    timestamp   int     Unix seconds UTC
    wallet      str
    chain       str     e.g. "ethereum", "arbitrum"
    tx_hash     str
    type        str     swap / inflow / outflow / unknown
    token_in    str     token received into wallet
    amount_in   float
    token_out   str     token sent out of wallet
    amount_out  float
    usd_value   float
    to_addr     str
    from_addr   str

Dust filter: rows with |usd_value| < DUST_THRESHOLD_USD are dropped.
             usd_value == 0 → KEEP (Alchemy never returns USD values).

Output: postprocess/unified/{client}_evm.csv

CLI:
    python postprocess/evm_parser.py wynn data/alchemy_raw/0x5078c2_6bedb6/transactions.csv --source alchemy
    python postprocess/evm_parser.py whale data/debank_whale.csv --source debank
"""

import csv
import sys
import datetime
import argparse
from collections import defaultdict
from pathlib import Path

DUST_THRESHOLD_USD = 5.0

BASE_DIR = Path(__file__).parent.parent
OUT_DIR  = BASE_DIR / "postprocess" / "unified"

# ---------------------------------------------------------------------------
# Known DeFi contract addresses → classification
# Add more as needed; keys must be lowercase.
# ---------------------------------------------------------------------------
DEFI_CONTRACTS: dict[str, str] = {
    # DEX / aggregators
    "0x9008d19f58aabd9ed0d60971565aa8510560ab41": "swap",   # CoW Protocol settlement
    "0xe592427a0aece92de3edee1f18e0157c05861564": "swap",   # Uniswap v3 SwapRouter
    "0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45": "swap",   # Uniswap v3 Router02
    "0x1111111254eeb25477b68fb85ed929f73a960582": "swap",   # 1inch v5
    "0x1111111254760f7ab3d16433cf18b26d26e340a5": "swap",   # 1inch v4
    "0x111111125421ca6dc452d289314280a0f8842a65": "swap",   # 1inch v6
    "0xd51a44d3fae010294c616388b506acda1bfaae46": "swap",   # Curve TriCrypto2
    "0xbebc44782c7db0a1a60cb6fe97d0b483032ff1c7": "swap",   # Curve 3pool
    "0x99a58482bd75cbab83b27ec03ca68ff489b5788f": "swap",   # Curve zap depositor
    "0xdef1c0ded9bec7f1a1670819833240f027b25eff": "swap",   # 0x ExchangeProxy
    "0xba12222222228d8ba445958a75a0704d566bf2c8": "swap",   # Balancer v2 Vault
    "0x1b02da8cb0d097eb8d57a175b88c7d8b47997506": "swap",   # SushiSwap Router
    # Uniswap v3 LP (NonfungiblePositionManager)
    "0xc36442b4a4522e871399cd717abdd847ab11fe88": "lp_add",
    # Uniswap v2 LP (Router02)
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d": "swap",
    # Balancer weighted pool factory
    "0x8e9aa87e45e92bad84d5f8dd1bff34fb92637de9": "lp_add",
    # Lido staking
    "0xae7ab96520de3a18e5e111b5eaab095312d7fe84": "stake",  # Lido stETH
    "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0": "stake",  # wstETH wrapper
    # Rocket Pool
    "0xdd3f50f8a6cafbe9b31a427582963f465e745af8": "stake",  # rETH deposit pool
    # Convex Finance
    "0xf403c135812408bfbe8713b5a23a04b3d48aae31": "stake",  # Convex Booster
    "0xcf50b810e57ac33b91dcf525c6ddd9881b139332": "unstake", # Convex withdrawal
    # Aave v3
    "0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2": "lend",   # Aave v3 Pool (deposit = lend)
    # Aave v2
    "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9": "lend",   # Aave v2 LendingPool
    # Compound v3 (Comet)
    "0xc3d688b66703497daa19211eedff47f25384cdc3": "lend",   # Compound v3 USDC
    # Compound v2
    "0x4ddc2d193948926d02f9b1fe9e1daa0718270ed5": "lend",   # cETH
    "0x5d3a536e4d6dbd6114cc1ead35777bab948e3643": "lend",   # cDAI
    # Maker DSS (flash loan / borrow)
    "0x9759a6ac90977b93b58547b4a71c78317f391a28": "borrow", # Maker DssCdpManager
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_timestamp(ts):
    """Normalize timestamp to Unix seconds. Returns None on failure."""
    if ts is None or ts == "":
        return None
    try:
        return int(float(ts))
    except Exception:
        pass
    try:
        dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except Exception:
        pass
    try:
        dt = datetime.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
        return int(dt.timestamp())
    except Exception:
        return None


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return 0.0


def is_dust(tx):
    usd = tx.get("usd_value", 0)
    if usd == 0:
        return False   # unknown value (e.g. Alchemy) — keep, never silently drop
    return abs(usd) < DUST_THRESHOLD_USD


# ---------------------------------------------------------------------------
# Normalizers
# ---------------------------------------------------------------------------

def normalize_debank(row, wallet, chain):
    """Normalize one DeBank CSV row."""
    return {
        "timestamp":  parse_timestamp(row.get("Time")),
        "wallet":     wallet,
        "chain":      row.get("Chain") or chain,
        "tx_hash":    row.get("Tx") or row.get("Tx Hash") or row.get("tx_hash", ""),
        "type":       row.get("Type", "").lower(),
        "token_in":   row.get("Token In") or row.get("Receive Token", ""),
        "amount_in":  safe_float(row.get("Amount In") or row.get("Receive Amount")),
        "token_out":  row.get("Token Out") or row.get("Send Token", ""),
        "amount_out": safe_float(row.get("Amount Out") or row.get("Send Amount")),
        "usd_value":  safe_float(row.get("USD Value")),
        "to_addr":    (row.get("To") or "").lower(),
        "from_addr":  (row.get("From") or "").lower(),
    }


def normalize_zerion(row, wallet, chain):
    """Normalize one Zerion CSV row."""
    return {
        "timestamp":  parse_timestamp(row.get("Date")),
        "wallet":     wallet,
        "chain":      chain,
        "tx_hash":    row.get("Transaction Hash", ""),
        "type":       row.get("Operation", "").lower(),
        "token_in":   row.get("Asset In", ""),
        "amount_in":  safe_float(row.get("Amount In")),
        "token_out":  row.get("Asset Out", ""),
        "amount_out": safe_float(row.get("Amount Out")),
        "usd_value":  safe_float(row.get("Value USD")),
    }


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify_transaction(tx):
    """
    Classify type only when not already set by the source.
    Alchemy (and DeBank) already set correct inflow/outflow — trust them.
    Convention: token_in/amount_in = received; token_out/amount_out = sent.
    """
    if tx.get("type") in ("swap", "inflow", "outflow"):
        return tx   # source already set a valid type — do not override
    has_in  = tx.get("amount_in",  0) > 0
    has_out = tx.get("amount_out", 0) > 0
    if has_in and has_out:
        tx["type"] = "swap"
    elif has_in:
        tx["type"] = "inflow"    # received → inflow
    elif has_out:
        tx["type"] = "outflow"   # sent → outflow
    else:
        tx["type"] = "unknown"
    return tx


# ---------------------------------------------------------------------------
# Multi-leg grouping — SWAP detection + DeFi contract classification
# ---------------------------------------------------------------------------

def _group_and_classify(txs: list[dict]) -> list[dict]:
    """
    Group transactions by tx_hash.

    Same-tx inflow + outflow  → collapse into a single "swap" row
    Outflow to known DeFi contract (no matching inflow) → reclassify type
    All other rows → pass through unchanged.

    Conservative: swap proceeds are fully taxable (property-for-property
    exchange under Rev. Rul. 2023-14).  LP events flagged for impermanent
    loss review.  Stake events noted as deferred gain (no immediate G/L).
    """
    by_tx: dict[str, list[dict]] = defaultdict(list)
    for tx in txs:
        by_tx[tx.get("tx_hash") or ""].append(tx)

    result: list[dict] = []

    for tx_hash, legs in by_tx.items():
        if not tx_hash:            # no hash → pass through unchanged
            result.extend(legs)
            continue

        ins   = [l for l in legs if l["type"] == "inflow"  and l.get("amount_in",  0) > 0]
        outs  = [l for l in legs if l["type"] == "outflow" and l.get("amount_out", 0) > 0]
        other = [l for l in legs if l not in ins and l not in outs]

        if ins and outs:
            # ── SWAP: merge best inflow/outflow pair ──────────────────────────
            best_out = max(outs, key=lambda l: l.get("amount_out", 0))
            best_in  = max(ins,  key=lambda l: l.get("amount_in",  0))
            result.append({
                **best_out,
                "type":       "swap",
                "token_in":   best_in["token_in"],
                "amount_in":  best_in["amount_in"],
                "usd_value":  max(
                    best_out.get("usd_value", 0),
                    best_in.get("usd_value", 0),
                ),
            })
            # Unpaired remaining legs (rare multi-hop)
            result.extend(l for l in outs if l is not best_out)
            result.extend(l for l in ins  if l is not best_in)
        else:
            # ── No swap — classify by known DeFi contract address ─────────────
            for leg in legs:
                to_addr = (leg.get("to_addr") or "").lower()
                contract_type = DEFI_CONTRACTS.get(to_addr)
                if contract_type and leg["type"] == "outflow":
                    leg = {**leg, "type": contract_type}
                result.append(leg)

        result.extend(other)

    return result


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_csv(filepath):
    with open(filepath, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parse_evm_csv(filepath, source="alchemy", wallet="", chain=""):
    """
    Parse an Alchemy / DeBank / Zerion CSV export.
    Returns list of normalized, classified, dust-filtered transaction dicts.
    """
    rows = load_csv(filepath)
    parsed = []
    skipped_ts = 0
    skipped_dust = 0

    for row in rows:
        if source in ("alchemy", "debank"):
            tx = normalize_debank(row, wallet, chain)
        elif source == "zerion":
            tx = normalize_zerion(row, wallet, chain)
        else:
            raise ValueError(f"Unsupported source: {source}")

        if tx["timestamp"] is None:
            skipped_ts += 1
            continue

        tx = classify_transaction(tx)

        if is_dust(tx):
            skipped_dust += 1
            continue

        parsed.append(tx)

    # Group multi-leg transactions → detect SWAPs and DeFi events
    parsed = _group_and_classify(parsed)

    type_counts: dict[str, int] = defaultdict(int)
    for tx in parsed:
        type_counts[tx["type"]] += 1

    print(f"  Parsed {len(parsed)} transactions "
          f"(skipped: {skipped_dust} dust, {skipped_ts} bad timestamp)")
    print(f"  Types: { {k: v for k, v in sorted(type_counts.items())} }")
    return parsed


def save_normalized(filepath, txs):
    if not txs:
        print("  No transactions to save.")
        return
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=txs[0].keys())
        writer.writeheader()
        writer.writerows(txs)
    print(f"  Saved: {filepath}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse Alchemy/DeBank/Zerion CSV to unified EVM rows.")
    parser.add_argument("client",           help="Client name (e.g. whale)")
    parser.add_argument("input_csv",        help="Path to Alchemy/DeBank/Zerion CSV export")
    parser.add_argument("--source",         default="alchemy",
                        choices=["alchemy", "debank", "zerion"],
                        help="Export source (default: alchemy)")
    parser.add_argument("--chain",          default="",
                        help="Chain override (e.g. ethereum, arbitrum — Alchemy sets this automatically)")
    parser.add_argument("--wallet",         default="",
                        help="Wallet address to tag rows with")
    args = parser.parse_args()

    out_path = OUT_DIR / f"{args.client}_evm.csv"

    print(f"[evm_parser] client={args.client}  source={args.source}  chain={args.chain or '(from csv)'}")
    print(f"  Input:  {args.input_csv}")
    print(f"  Output: {out_path}")

    txs = parse_evm_csv(
        filepath = args.input_csv,
        source   = args.source,
        wallet   = args.wallet,
        chain    = args.chain,
    )

    save_normalized(out_path, txs)
