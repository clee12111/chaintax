# postprocess/fetch_debank.py
# Fetches all transactions for a wallet via DeBank Pro API.
# Saves raw JSON and a normalized CSV (compatible with evm_parser.py) to:
#   data/debank_raw/{wallet_short}/raw_txs.json
#   data/debank_raw/{wallet_short}/transactions.csv
#
# Requires env var:  DEBANK_API_KEY=<your_access_key>
# Docs: https://docs.open.debank.com/en/reference/api-pro-reference/user
#
# Endpoint: GET /v1/user/history_list
#   - chain_id is REQUIRED — fetches per-chain, merged if no --chain given
#   - start_time = ceiling timestamp (returns txs WITH time_at <= start_time, newest first)
#   - Pagination: set start_time = oldest time_at from previous page, repeat
#
# Run:
#   python postprocess/fetch_debank.py <wallet>
#   python postprocess/fetch_debank.py <wallet> --since 2025-01-01 --until 2025-12-31
#   python postprocess/fetch_debank.py <wallet> --chain eth --since 2025-01-01

import sys
import os
import csv
import json
import time
import argparse
import urllib.request
import urllib.error
import urllib.parse
from pathlib import Path
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE  = "https://pro-openapi.debank.com/v1"
PAGE_SIZE = 20       # DeBank max per page
SLEEP_OK  = 0.4     # seconds between successful calls
SLEEP_429 = 30      # seconds to wait on rate limit
MAX_RETRY = 5

BASE_DIR = Path(__file__).parent.parent
RAW_DIR  = BASE_DIR / "data" / "debank_raw"

# CSV columns — matches evm_parser.py _COL_ALIASES exactly
CSV_COLS = [
    "Date", "Type", "Chain", "Protocol",
    "Receive Token", "Receive Amount",
    "Send Token", "Send Amount",
    "Gas Fee (ETH)", "Gas Fee (USD)", "USD Value", "Tx Hash",
]

# ---------------------------------------------------------------------------
# HTTP helper
# ---------------------------------------------------------------------------

def _get(path: str, params: dict, api_key: str) -> dict | list | None:
    """GET from DeBank API with retry + 429 handling."""
    url = f"{API_BASE}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(MAX_RETRY):
        try:
            req = urllib.request.Request(
                url,
                headers={"AccessKey": api_key, "User-Agent": "ChainTax/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print(f"  Rate limited — sleeping {SLEEP_429}s...")
                time.sleep(SLEEP_429)
            elif e.code == 401:
                print("  ERROR: 401 Unauthorized — check DEBANK_API_KEY")
                return None
            else:
                print(f"  HTTP {e.code} (attempt {attempt + 1}): {path}")
                time.sleep(5)
        except Exception as e:
            print(f"  Request error (attempt {attempt + 1}): {e}")
            time.sleep(5)
    print(f"  Failed after {MAX_RETRY} attempts: {path}")
    return None

# ---------------------------------------------------------------------------
# Chain list
# ---------------------------------------------------------------------------

def fetch_used_chains(wallet: str, api_key: str) -> list[str]:
    """Return list of chain IDs the wallet has used."""
    data = _get("/user/used_chain_list", {"id": wallet}, api_key)
    if not data or not isinstance(data, list):
        print("  WARNING: could not fetch chain list — defaulting to eth only")
        return ["eth"]
    chains = [c["id"] for c in data if c.get("id")]
    print(f"  Chains found: {chains}")
    return chains

# ---------------------------------------------------------------------------
# Fetch one chain (paginated, newest-first)
# ---------------------------------------------------------------------------

def fetch_chain_transactions(
    wallet: str,
    api_key: str,
    chain_id: str,
    since_ts: int,
    until_ts: int,
) -> list[dict]:
    """
    Fetch all txs for one chain between since_ts and until_ts.

    /v1/user/history_list pagination:
      - start_time = ceiling: returns txs with time_at <= start_time, newest first
      - To walk backwards: next call uses start_time = (oldest time_at from page) - 1
      - Stop when: fewer than PAGE_SIZE results, or oldest time_at <= since_ts
    """
    txs: list[dict] = []
    cursor = until_ts   # start at the top of the requested range

    while True:
        params = {
            "id":         wallet,
            "chain_id":   chain_id,
            "start_time": cursor,
            "page_count": PAGE_SIZE,
        }
        data = _get("/user/history_list", params, api_key)
        if data is None:
            print(f"  [{chain_id}] API error — stopping.")
            break

        history  = data.get("history_list") or []
        tok_dict = data.get("token_dict")   or {}

        if not history:
            break

        oldest_ts = cursor
        for tx in history:
            tx_ts = tx.get("time_at", 0)
            if tx_ts < since_ts:
                continue    # outside requested range
            tx["_token_dict"] = tok_dict
            txs.append(tx)
            oldest_ts = min(oldest_ts, tx_ts)

        print(f"  [{chain_id}] {len(txs):,} txs so far (page oldest: {_ts_str(oldest_ts)})...")

        if len(history) < PAGE_SIZE:
            break   # last page
        if oldest_ts <= since_ts:
            break   # reached requested start
        if oldest_ts >= cursor:
            break   # no progress — safety guard

        cursor = oldest_ts - 1
        time.sleep(SLEEP_OK)

    return txs

# ---------------------------------------------------------------------------
# Fetch all chains
# ---------------------------------------------------------------------------

def fetch_all_transactions(
    wallet: str,
    api_key: str,
    since_ts: int = 0,
    until_ts: int | None = None,
    chain_id: str | None = None,
) -> list[dict]:
    until_ts = until_ts or int(time.time())
    print(f"Fetching transactions for {wallet[:8]}...{wallet[-6:]}")
    print(f"  Range: {_ts_str(since_ts)} → {_ts_str(until_ts)}")

    chains = [chain_id] if chain_id else fetch_used_chains(wallet, api_key)

    all_txs: list[dict] = []
    for chain in chains:
        print(f"\n  Fetching chain: {chain}")
        txs = fetch_chain_transactions(wallet, api_key, chain, since_ts, until_ts)
        print(f"  [{chain}] {len(txs):,} transactions")
        all_txs.extend(txs)
        time.sleep(SLEEP_OK)

    # Sort merged results descending by time
    all_txs.sort(key=lambda t: t.get("time_at", 0), reverse=True)
    print(f"\nDone: {len(all_txs):,} transactions across {len(chains)} chain(s)")
    return all_txs

# ---------------------------------------------------------------------------
# Normalise raw tx → CSV row
# ---------------------------------------------------------------------------

def _symbol(token_id: str, tok_dict: dict) -> str:
    entry = tok_dict.get(token_id) or tok_dict.get(token_id.lower()) or {}
    return entry.get("symbol", token_id[:8] if token_id else "").upper()


_CATE_MAP = {
    "send":          "send",
    "receive":       "receive",
    "approve":       "approve",
    "cancel":        "cancel",
    "contract_call": "contract_call",
}


def normalise_tx(tx: dict) -> dict:
    tok_dict = tx.get("_token_dict", {})
    ts       = int(tx.get("time_at", 0))
    dt       = datetime.fromtimestamp(ts, tz=timezone.utc)

    receives = tx.get("receives") or []
    sends    = tx.get("sends")    or []

    recv_sym = _symbol(receives[0]["token_id"], tok_dict) if receives else ""
    recv_amt = receives[0].get("amount", 0)               if receives else 0
    send_sym = _symbol(sends[0]["token_id"],    tok_dict) if sends    else ""
    send_amt = sends[0].get("amount", 0)                  if sends    else 0

    usd_val  = max(
        sum(r.get("usd_value", 0) for r in receives),
        sum(s.get("usd_value", 0) for s in sends),
    )

    tx_info  = tx.get("tx") or {}
    fee_eth  = tx_info.get("eth_gas_fee", 0) or 0
    fee_usd  = tx_info.get("usd_gas_fee", 0) or 0
    cate     = _CATE_MAP.get(tx.get("cate_id") or "", tx.get("cate_id") or "contract_call")

    return {
        "Date":           dt.strftime("%Y-%m-%d %H:%M:%S"),
        "Type":           cate,
        "Chain":          tx.get("chain", ""),
        "Protocol":       tx.get("project_id") or "",
        "Receive Token":  recv_sym,
        "Receive Amount": recv_amt,
        "Send Token":     send_sym,
        "Send Amount":    send_amt,
        "Gas Fee (ETH)":  fee_eth,
        "Gas Fee (USD)":  fee_usd,
        "USD Value":      round(usd_val, 6),
        "Tx Hash":        tx.get("id", ""),
    }

# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_outputs(txs: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "raw_txs.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(txs, f, indent=2)

    csv_path = out_dir / "transactions.csv"
    rows = [normalise_tx(tx) for tx in txs]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved:")
    print(f"  {json_path}  ({len(txs):,} raw transactions)")
    print(f"  {csv_path}   ({len(rows):,} rows)")
    print(f"\nRun next:")
    print(f"  python postprocess/evm_parser.py <client> {csv_path}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts_str(ts: int) -> str:
    if ts == 0:
        return "beginning"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _parse_date(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Fetch DeBank transaction history.")
    parser.add_argument("wallet",    help="Wallet address (0x...)")
    parser.add_argument("--since",   help="Start date YYYY-MM-DD (default: all history)")
    parser.add_argument("--until",   help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--chain",   help="Single chain ID (e.g. eth, arb, base). Omit to fetch all chains.")
    parser.add_argument("--api-key", help="DeBank API key (or set DEBANK_API_KEY env var)")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("DEBANK_API_KEY", "")
    if not api_key:
        print("ERROR: DeBank API key required.\n"
              "  Set env var:  DEBANK_API_KEY=your_key\n"
              "  Or pass:      --api-key your_key")
        sys.exit(1)

    wallet     = args.wallet
    since_ts   = _parse_date(args.since) if args.since else 0
    until_ts   = _parse_date(args.until) if args.until else int(time.time())
    wallet_tag = f"{wallet[:8]}_{wallet[-6:]}".lower()
    out_dir    = RAW_DIR / wallet_tag

    txs = fetch_all_transactions(
        wallet   = wallet,
        api_key  = api_key,
        since_ts = since_ts,
        until_ts = until_ts,
        chain_id = args.chain,
    )

    if not txs:
        print("No transactions found.")
        sys.exit(0)

    save_outputs(txs, out_dir)


if __name__ == "__main__":
    main()
