# postprocess/fetch_alchemy.py
# Fetches all token transfers for a wallet using Alchemy's alchemy_getAssetTransfers.
# Covers Ethereum and Arbitrum (where HL bridge lives).
#
# Requires env var: ALCHEMY_API_KEY=<your_key>
# Free key: https://dashboard.alchemy.com  (300M compute units/month)
#
# Endpoint: alchemy_getAssetTransfers (JSON-RPC POST)
#   - Fetches outgoing (fromAddress) and incoming (toAddress) separately, then merges.
#   - Paginates via pageKey until exhausted.
#   - Filters to date range by blockTimestamp (withMetadata=true).
#
# Output:
#   data/alchemy_raw/{wallet_short}/{chain}/transfers.json   raw API responses
#   data/alchemy_raw/{wallet_short}/transactions.csv         merged, evm_parser-ready
#
# Run:
#   python postprocess/fetch_alchemy.py <wallet>
#   python postprocess/fetch_alchemy.py <wallet> --since 2025-01-01 --until 2025-12-31
#   python postprocess/fetch_alchemy.py <wallet> --chains eth arb --since 2025-01-01

import os
import sys
import csv
import json
import time
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, date, timezone

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.parent
RAW_DIR  = BASE_DIR / "data" / "alchemy_raw"

SLEEP_OK  = 0.25   # seconds between calls
SLEEP_429 = 15     # seconds on rate limit
MAX_RETRY = 5
MAX_COUNT = "0x3e8"   # 1000 per page (Alchemy max)

# Categories by chain — "internal" only supported on ETH and MATIC
CATEGORIES_BY_CHAIN: dict[str, list[str]] = {
    "eth": ["external", "internal", "erc20"],
    "arb": ["external", "erc20"],
}

# Per-chain Alchemy base URLs and approximate block at 2025-01-01 UTC
# Block estimates are used to skip ancient history — timestamp filtering handles precision.
NETWORKS: dict[str, dict] = {
    "eth": {
        "name":          "Ethereum",
        "base_url":      "https://eth-mainnet.g.alchemy.com/v2",
        "chain":         "ethereum",
        "blocks_per_day": 7_200,
        "block_2025_01_01": 21_525_000,
    },
    "arb": {
        "name":          "Arbitrum",
        "base_url":      "https://arb-mainnet.g.alchemy.com/v2",
        "chain":         "arbitrum",
        "blocks_per_day": 345_600,   # ~4 blocks/sec on Nitro
        "block_2025_01_01": 285_000_000,
    },
}

# Output CSV columns — matches evm_parser.py normalize_debank field names
CSV_COLS = [
    "Time", "Tx", "Type", "Chain",
    "Token In", "Amount In",
    "Token Out", "Amount Out",
    "USD Value", "From", "To", "Category",
]

# ---------------------------------------------------------------------------
# Block estimation
# ---------------------------------------------------------------------------

def _date_to_block(d: date, net: dict) -> str:
    """Estimate block number for a date as a hex string. Over-estimates slightly (safe)."""
    delta_days = (d - date(2025, 1, 1)).days
    block = net["block_2025_01_01"] + int(delta_days * net["blocks_per_day"])
    block = max(0, block)
    return hex(block)

# ---------------------------------------------------------------------------
# HTTP (JSON-RPC POST)
# ---------------------------------------------------------------------------

def _rpc(url: str, method: str, params: list) -> dict | None:
    """POST a JSON-RPC request to Alchemy. Returns result dict or None on failure."""
    payload = json.dumps({
        "jsonrpc": "2.0",
        "id":      1,
        "method":  method,
        "params":  params,
    }).encode()

    for attempt in range(MAX_RETRY):
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "ChainTax/1.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read())
                if "error" in data:
                    print(f"  RPC error: {data['error']}")
                    return None
                return data.get("result")
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print(f"  Rate limited — sleeping {SLEEP_429}s...")
                time.sleep(SLEEP_429)
            else:
                print(f"  HTTP {e.code} (attempt {attempt + 1})")
                time.sleep(3)
        except Exception as e:
            print(f"  Request error (attempt {attempt + 1}): {e}")
            time.sleep(3)
    return None

# ---------------------------------------------------------------------------
# Fetch transfers (one direction)
# ---------------------------------------------------------------------------

def _fetch_direction(
    url: str,
    direction: str,       # "from" or "to"
    wallet: str,
    from_block: str,
    to_block: str,
    since_ts: int,
    until_ts: int,
    categories: list[str] | None = None,
) -> list[dict]:
    """
    Fetch all transfers in one direction (outgoing or incoming).
    Paginates until no pageKey returned or all results are outside date range.
    """
    addr_key   = "fromAddress" if direction == "from" else "toAddress"
    transfers  = []
    page_key   = None
    page_num   = 0

    while True:
        params: dict = {
            addr_key:     wallet,
            "fromBlock":  from_block,
            "toBlock":    to_block,
            "category":   categories or ["external", "erc20"],
            "withMetadata": True,
            "excludeZeroValue": True,
            "maxCount":   MAX_COUNT,
            "order":      "asc",
        }
        if page_key:
            params["pageKey"] = page_key

        result = _rpc(url, "alchemy_getAssetTransfers", [params])
        if result is None:
            break

        page_transfers = result.get("transfers") or []
        page_key       = result.get("pageKey")
        page_num      += 1

        in_range = 0
        for tx in page_transfers:
            ts = _parse_block_ts(tx.get("metadata", {}).get("blockTimestamp", ""))
            if ts and ts < since_ts:
                continue
            if ts and ts > until_ts:
                # Since order=asc, everything after this is also out of range
                page_key = None
                break
            tx["_direction"] = direction
            tx["_ts"]        = ts or 0
            transfers.append(tx)
            in_range += 1

        if in_range:
            print(f"    [{direction}] page {page_num}: +{in_range} transfers ({len(transfers)} total)...")

        if not page_key:
            break
        time.sleep(SLEEP_OK)

    return transfers

# ---------------------------------------------------------------------------
# Per-chain fetch
# ---------------------------------------------------------------------------

def fetch_chain(
    wallet: str,
    api_key: str,
    net_id: str,
    since_ts: int,
    until_ts: int,
) -> list[dict]:
    net = NETWORKS[net_id]
    url = f"{net['base_url']}/{api_key}"

    since_date  = datetime.fromtimestamp(since_ts, tz=timezone.utc).date()
    until_date  = datetime.fromtimestamp(until_ts, tz=timezone.utc).date()
    from_block  = _date_to_block(since_date, net)
    to_block    = _date_to_block(until_date, net)

    print(f"  {net['name']}: blocks {int(from_block, 16):,} -> {int(to_block, 16):,}")

    categories = CATEGORIES_BY_CHAIN.get(net_id, ["external", "erc20"])
    outgoing = _fetch_direction(url, "from", wallet, from_block, to_block, since_ts, until_ts, categories)
    incoming = _fetch_direction(url, "to",   wallet, from_block, to_block, since_ts, until_ts, categories)

    # Merge and deduplicate by uniqueId
    seen: set[str] = set()
    merged = []
    for tx in outgoing + incoming:
        uid = tx.get("uniqueId", tx.get("hash", "") + tx.get("asset", ""))
        if uid not in seen:
            seen.add(uid)
            tx["_chain"] = net["chain"]
            merged.append(tx)

    merged.sort(key=lambda t: t["_ts"])
    print(f"  {net['name']}: {len(merged)} transfers after dedup")
    return merged

# ---------------------------------------------------------------------------
# Normalise → CSV row
# ---------------------------------------------------------------------------

def _parse_block_ts(ts_str: str) -> int | None:
    """Parse Alchemy blockTimestamp (ISO 8601) → Unix seconds."""
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except Exception:
        return None


def normalise_transfer(tx: dict, wallet: str) -> dict:
    ts        = tx.get("_ts", 0)
    direction = tx.get("_direction", "from")
    chain     = tx.get("_chain", "")
    asset     = (tx.get("asset") or "").upper()
    value     = tx.get("value") or 0       # human-readable (Alchemy converts from wei)
    tx_hash   = tx.get("hash", "")
    from_addr = (tx.get("from") or "").lower()
    to_addr   = (tx.get("to")   or "").lower()
    category  = tx.get("category", "")
    dt_str    = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if ts else ""

    is_outgoing = direction == "from"

    return {
        "Time":       dt_str,
        "Tx":         tx_hash,
        "Type":       "outflow" if is_outgoing else "inflow",
        "Chain":      chain,
        "Token In":   "" if is_outgoing else asset,
        "Amount In":  0  if is_outgoing else value,
        "Token Out":  asset if is_outgoing else "",
        "Amount Out": value if is_outgoing else 0,
        "USD Value":  0,     # Alchemy does not return USD values
        "From":       from_addr,
        "To":         to_addr,
        "Category":   category,
    }

# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_outputs(all_transfers: list[dict], wallet: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Raw JSON per chain
    by_chain: dict[str, list] = {}
    for tx in all_transfers:
        c = tx.get("_chain", "unknown")
        by_chain.setdefault(c, []).append(tx)
    for chain, txs in by_chain.items():
        chain_dir = out_dir / chain
        chain_dir.mkdir(exist_ok=True)
        with open(chain_dir / "transfers.json", "w", encoding="utf-8") as f:
            json.dump(txs, f, indent=2)

    # Merged CSV (evm_parser-ready)
    csv_path = out_dir / "transactions.csv"
    rows = [normalise_transfer(tx, wallet) for tx in all_transfers]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved:")
    for chain, txs in by_chain.items():
        print(f"  {out_dir / chain / 'transfers.json'}  ({len(txs)} transfers)")
    print(f"  {csv_path}  ({len(rows)} rows total)")
    print(f"\nRun next:")
    print(f"  python postprocess/evm_parser.py <client> {csv_path} --source alchemy")
    return csv_path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_date(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def _ts_str(ts: int) -> str:
    if ts == 0:
        return "beginning of 2025"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fetch wallet token transfers via Alchemy.")
    parser.add_argument("wallet",         help="Wallet address (0x...)")
    parser.add_argument("--since",        help="Start date YYYY-MM-DD (default: 2025-01-01)")
    parser.add_argument("--until",        help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--chains",       nargs="+", default=["eth", "arb"],
                        choices=list(NETWORKS.keys()),
                        help="Chains to fetch (default: eth arb)")
    parser.add_argument("--client",        help="Client name for output dir (e.g. whale). Default: wallet prefix.")
    parser.add_argument("--api-key",      help="Alchemy API key (or set ALCHEMY_API_KEY env var)")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("ALCHEMY_API_KEY", "")
    if not api_key:
        print("ERROR: Alchemy API key required.\n"
              "  Set env var:  ALCHEMY_API_KEY=your_key\n"
              "  Or pass:      --api-key your_key\n"
              "  Free key:     https://dashboard.alchemy.com")
        sys.exit(1)

    wallet    = args.wallet.lower()
    since_ts  = _parse_date(args.since) if args.since else _parse_date("2025-01-01")
    until_ts  = _parse_date(args.until) if args.until else int(time.time())

    wallet_tag = args.client if args.client else f"{wallet[:8]}_{wallet[-6:]}"
    out_dir    = RAW_DIR / wallet_tag

    print(f"Wallet: {wallet[:8]}...{wallet[-6:]}")
    print(f"Range:  {_ts_str(since_ts)} -> {_ts_str(until_ts)}")
    print(f"Chains: {args.chains}\n")

    all_transfers: list[dict] = []
    for net_id in args.chains:
        print(f"Fetching {NETWORKS[net_id]['name']}...")
        txs = fetch_chain(wallet, api_key, net_id, since_ts, until_ts)
        all_transfers.extend(txs)

    if not all_transfers:
        print("No transfers found.")
        sys.exit(0)

    # Sort all chains by time
    all_transfers.sort(key=lambda t: t["_ts"])
    print(f"\nTotal: {len(all_transfers)} transfers across {len(args.chains)} chain(s)")
    save_outputs(all_transfers, wallet, out_dir)


if __name__ == "__main__":
    main()
