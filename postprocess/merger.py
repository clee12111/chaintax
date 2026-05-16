"""
merger.py — Merge Hyperliquid and EVM data into a single UnifiedEvent timeline.

UnifiedEvent schema (one row per economic event):
    event_id        str   unique: {source}_{chain}_{timestamp}_{hash[:8]}
    timestamp       int   Unix seconds UTC
    date            str   YYYY-MM-DD
    source          str   hyperliquid | evm
    chain           str   hyperliquid | ethereum | arbitrum | base | ...
    wallet          str   wallet address or client name
    event_type      str   TRADE | FUNDING | LIQUIDATION | TRANSFER_IN |
                          TRANSFER_OUT | BRIDGE | SWAP | STAKE | UNSTAKE |
                          LEND | BORROW | REPAY | REWARD | OTHER
    sub_type        str   open_long | close_short | spot_buy | spot_sell |
                          funding_paid | funding_recv | liquidation |
                          deposit | withdrawal | swap | ...
    asset           str   primary asset symbol (USDC, ETH, BTC, ...)
    amount          float quantity of primary asset
    price_usd       float price per unit at event time (0 if unknown)
    usd_value       float total USD value of event
    fee_usd         float fees paid (exchange fee or gas)
    gain_loss_usd   float realized G/L if applicable, else 0
    tx_hash         str   EVM tx hash or HL order hash
    basis_usd       float cost basis carried into this event (bridge/transfer use)
    taxable         bool  False = same-owner transfer, no taxable event
    bridge_match_id str   links matched bridge pairs (same value on both legs)
    notes           str

Bridge/deposit/withdrawal matching:
    A TRANSFER_OUT on EVM + TRANSFER_IN on HL (or vice versa) within
    BRIDGE_WINDOW_SECONDS and BRIDGE_AMOUNT_TOLERANCE are linked as a
    non-taxable bridge pair. Cost basis carries from the outgoing leg.

CLI:
    python postprocess/merger.py whale
    python postprocess/merger.py wynn --evm-file postprocess/unified/wynn_evm.csv
    python postprocess/merger.py whale --year 2025

Output:
    postprocess/unified/{client}_merged.csv
"""

import csv
import uuid
import argparse
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_DIR    = Path(__file__).parent.parent
DATA_DIR    = BASE_DIR / "data" / "processed"
OUT_DIR     = BASE_DIR / "postprocess" / "unified"

BRIDGE_WINDOW_SECONDS  = 1800   # 30 min — bridges can be slow
BRIDGE_AMOUNT_TOLERANCE = 0.02  # 2% — gas/fee consumed in transit

# Known HL bridge contract on Arbitrum (USDC deposits/withdrawals)
HL_BRIDGE_ADDRESSES = {
    "0x2df1c51e09aecf9cacb7bc98cb1742757f163df7",  # HL Arbitrum bridge (confirmed empirically)
    "0x2df1c51e09aecf9d1b2b4ae663b7a35cdb97d41",  # alternate / older HL bridge address
}

UNIFIED_COLS = [
    "event_id", "timestamp", "date", "source", "chain", "wallet",
    "event_type", "sub_type", "asset", "amount", "price_usd", "usd_value",
    "fee_usd", "gain_loss_usd", "tx_hash", "basis_usd",
    "taxable", "bridge_match_id", "notes",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts(dt_str: str) -> int:
    """Parse datetime string -> Unix seconds UTC."""
    for fmt in ("%Y-%m-%d %H:%M:%S.%f%z", "%Y-%m-%d %H:%M:%S%z",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(dt_str.strip(), fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            pass
    try:
        return int(float(dt_str))
    except Exception:
        return 0


def _date(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _event_id(source: str, chain: str, ts: int, tx_hash: str) -> str:
    suffix = (tx_hash or str(uuid.uuid4()))[:8]
    return f"{source}_{chain}_{ts}_{suffix}"


def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# HL -> UnifiedEvent converters
# ---------------------------------------------------------------------------

def hl_perp_fills_to_events(client: str, rows: list[dict]) -> list[dict]:
    events = []
    for r in rows:
        ts      = _ts(r["time_dt"])
        is_open = r.get("is_open", "").lower() in ("true", "1")
        is_liq  = r.get("is_liquidation", "").lower() in ("true", "1")
        is_long = r.get("is_long", "").lower() in ("true", "1")
        coin    = r.get("coin", "")
        px      = _safe_float(r.get("px"))
        sz      = _safe_float(r.get("sz"))
        ntl     = _safe_float(r.get("ntl"))
        fee     = _safe_float(r.get("fee"))

        if is_liq:
            ev_type  = "LIQUIDATION"
            sub_type = "liquidation"
        else:
            ev_type  = "TRADE"
            if is_open:
                sub_type = "open_long" if is_long else "open_short"
            else:
                sub_type = "close_long" if is_long else "close_short"

        events.append({
            "event_id":       _event_id("hl", "hyperliquid", ts, ""),
            "timestamp":      ts,
            "date":           _date(ts),
            "source":         "hyperliquid",
            "chain":          "hyperliquid",
            "wallet":         client,
            "event_type":     ev_type,
            "sub_type":       sub_type,
            "asset":          coin,
            "amount":         sz,
            "price_usd":      px,
            "usd_value":      ntl,
            "fee_usd":        fee,
            "gain_loss_usd":  0.0,
            "tx_hash":        "",
            "basis_usd":      0.0,
            "taxable":        True,
            "bridge_match_id": "",
            "notes":          "",
        })
    return events


def hl_spot_fills_to_events(client: str, rows: list[dict]) -> list[dict]:
    events = []
    for r in rows:
        ts      = _ts(r["time_dt"])
        coin    = r.get("coin", "")
        px      = _safe_float(r.get("px"))
        sz      = _safe_float(r.get("sz"))
        ntl     = _safe_float(r.get("ntl"))
        fee_tok = _safe_float(r.get("fee"))
        direction = r.get("dir", "").lower()
        is_buy  = direction == "buy"
        # Spot fee: Buy = token units * px, Sell = already USDC
        fee_usd = fee_tok * px if is_buy else fee_tok

        events.append({
            "event_id":        _event_id("hl", "hyperliquid", ts, ""),
            "timestamp":       ts,
            "date":            _date(ts),
            "source":          "hyperliquid",
            "chain":           "hyperliquid",
            "wallet":          client,
            "event_type":      "TRADE",
            "sub_type":        "spot_buy" if is_buy else "spot_sell",
            "asset":           coin,
            "amount":          sz,
            "price_usd":       px,
            "usd_value":       ntl,
            "fee_usd":         round(fee_usd, 6),
            "gain_loss_usd":   0.0,
            "tx_hash":         "",
            "basis_usd":       0.0,
            "taxable":         True,
            "bridge_match_id": "",
            "notes":           "",
        })
    return events


def hl_funding_to_events(client: str, rows: list[dict]) -> list[dict]:
    events = []
    for r in rows:
        ts      = _ts(r["time_dt"])
        payment = _safe_float(r.get("payment"))
        coin    = r.get("coin", "")
        is_paid = payment < 0

        events.append({
            "event_id":        _event_id("hl", "hyperliquid", ts, coin),
            "timestamp":       ts,
            "date":            _date(ts),
            "source":          "hyperliquid",
            "chain":           "hyperliquid",
            "wallet":          client,
            "event_type":      "FUNDING",
            "sub_type":        "funding_paid" if is_paid else "funding_recv",
            "asset":           "USDC",
            "amount":          abs(payment),
            "price_usd":       1.0,
            "usd_value":       abs(payment),
            "fee_usd":         0.0,
            "gain_loss_usd":   0.0,
            "tx_hash":         "",
            "basis_usd":       0.0,
            "taxable":         True,
            "bridge_match_id": "",
            "notes":           f"coin={coin}",
        })
    return events


# ---------------------------------------------------------------------------
# EVM -> UnifiedEvent converter
# ---------------------------------------------------------------------------

_EVM_TYPE_MAP = {
    "swap":         ("SWAP",              "swap"),
    "inflow":       ("TRANSFER_IN",       "receive"),
    "outflow":      ("TRANSFER_OUT",      "send"),
    "lp_add":       ("LIQUIDITY_ADD",     "lp_add"),
    "lp_remove":    ("LIQUIDITY_REMOVE",  "lp_remove"),
    "stake":        ("STAKE",             "stake"),
    "unstake":      ("UNSTAKE",           "unstake"),
    "lend":         ("LEND",              "lend"),
    "borrow":       ("BORROW",            "borrow"),
    "unknown":      ("OTHER",             "unknown"),
}

# Treatment guidance per DeFi event type → stored in unified events `notes` column.
# Conservative = most defensible IRS position; Moderate = recommended for HNW.
_DEFI_NOTES: dict[str, str] = {
    "SWAP": (
        "§1001 realization — property-for-property exchange is fully taxable. "
        "FMV of token received = amount realized. "
        "Con/Mod: capital gain/loss; holding period from acquisition of token sent."
    ),
    "LIQUIDITY_ADD": (
        "LP deposit: receive LP tokens in exchange for underlying tokens. "
        "Con: §1001 disposition of deposited tokens at FMV → taxable exchange. "
        "Mod: same; basis of LP tokens = FMV of deposited assets. "
        "Flag for impermanent loss review at withdrawal."
    ),
    "LIQUIDITY_REMOVE": (
        "LP withdrawal: disposition of LP tokens → §1001 realization. "
        "Impermanent loss is a capital loss (not §165 ordinary absent trade/business nexus). "
        "Con: report IL as capital loss. Mod: same. Aggressive: §165(c)(2) ordinary — requires Form 8275."
    ),
    "STAKE": (
        "Staking deposit: not a taxable event (no change of beneficial owner, no property exchange). "
        "Staking rewards upon receipt are ordinary income (Rev. Rul. 2023-14). "
        "Con/Mod: basis carries at cost; track reward receipt dates separately."
    ),
    "UNSTAKE": (
        "Unstaking: return of principal — not a taxable disposition. "
        "Any accrued rewards previously received retain ordinary income basis."
    ),
    "LEND": (
        "Lending/deposit: not a taxable event — loan, not a sale. "
        "Con/Mod: basis carries; interest/rewards received are ordinary income. "
        "If protocol token received as collateral receipt token, track FMV on receipt."
    ),
    "BORROW": (
        "Borrowing: receipt of loan proceeds — not taxable income. "
        "Liquidation of collateral is a §1001 taxable disposition at FMV. "
        "Con/Mod: track collateral basis for potential liquidation gain/loss."
    ),
}


def evm_to_events(client: str, rows: list[dict]) -> list[dict]:
    events = []
    for r in rows:
        ts       = int(_safe_float(r.get("timestamp", 0)))
        raw_type = r.get("type", "").lower()
        ev_type, sub_type = _EVM_TYPE_MAP.get(raw_type, ("OTHER", raw_type))

        token_out = r.get("token_out") or ""
        token_in  = r.get("token_in")  or ""
        amt_in    = _safe_float(r.get("amount_in"))
        amt_out   = _safe_float(r.get("amount_out"))
        usd_val   = _safe_float(r.get("usd_value"))
        tx_hash   = r.get("tx_hash", "")
        chain     = r.get("chain", "evm")
        to_addr   = (r.get("to_addr") or "").lower()
        from_addr = (r.get("from_addr") or "").lower()

        # Bridge detection — no HL counterpart in fills.csv; basis carries on EVM leg.
        taxable      = True
        notes        = ""
        basis_usd    = 0.0
        bridge_match = ""
        if to_addr in HL_BRIDGE_ADDRESSES:
            ev_type      = "BRIDGE"
            sub_type     = "DEPOSIT_TO_HL"
            taxable      = False
            notes        = "Hyperliquid deposit — basis carries to HL wallet"
            # USDC bridges: Alchemy usd_value=0; amount IS the USD basis
            basis_usd    = usd_val if usd_val > 0 else (amt_out or amt_in)
            bridge_match = f"hl_bridge_{tx_hash[:8]}" if tx_hash else ""
        elif from_addr in HL_BRIDGE_ADDRESSES:
            ev_type      = "BRIDGE"
            sub_type     = "WITHDRAWAL_FROM_HL"
            taxable      = False
            notes        = "Hyperliquid withdrawal — basis from HL wallet"
            basis_usd    = usd_val if usd_val > 0 else (amt_in or amt_out)
            bridge_match = f"hl_bridge_{tx_hash[:8]}" if tx_hash else ""

        # Primary asset extraction
        if ev_type == "SWAP":
            # Received token is primary (what the wallet ended up with)
            asset  = token_in  or token_out
            amount = amt_in    or amt_out
        elif ev_type in ("TRANSFER_OUT", "BRIDGE") and raw_type in ("outflow", "DEPOSIT_TO_HL"):
            asset, amount = token_out, amt_out
        elif ev_type == "TRANSFER_IN":
            asset, amount = token_in, amt_in
        else:
            asset  = token_out or token_in
            amount = amt_out   or amt_in

        price_usd = (usd_val / amount) if amount > 0 else 0.0

        events.append({
            "event_id":        _event_id("evm", chain, ts, tx_hash),
            "timestamp":       ts,
            "date":            _date(ts) if ts else "",
            "source":          "evm",
            "chain":           chain,
            "wallet":          r.get("wallet", client),
            "event_type":      ev_type,
            "sub_type":        sub_type,
            "asset":           asset,
            "amount":          amount,
            "price_usd":       round(price_usd, 6),
            "usd_value":       usd_val,
            "fee_usd":         0.0,
            "gain_loss_usd":   0.0,
            "tx_hash":         tx_hash,
            "basis_usd":       basis_usd,
            "taxable":         taxable,
            "bridge_match_id": bridge_match,
            "notes":           notes if notes else _DEFI_NOTES.get(ev_type, f"token_in={token_in} token_out={token_out}" if ev_type == "SWAP" else ""),
        })
    return events


# ---------------------------------------------------------------------------
# Bridge matching
# ---------------------------------------------------------------------------

def _amounts_match(a: float, b: float, tol: float = BRIDGE_AMOUNT_TOLERANCE) -> bool:
    if a <= 0 and b <= 0:
        return False
    avg = (a + b) / 2
    return abs(a - b) / avg <= tol if avg > 0 else False


def match_bridges(events: list[dict]) -> list[dict]:
    """
    Link EVM TRANSFER_OUT ↔ HL TRANSFER_IN (deposit) and
         HL TRANSFER_OUT ↔ EVM TRANSFER_IN (withdrawal) pairs.

    Rules:
    - Same asset (USDC for most HL bridges)
    - Amounts within BRIDGE_AMOUNT_TOLERANCE
    - Timestamps within BRIDGE_WINDOW_SECONDS
    - At least one leg is on HL, the other on EVM
    - Mark both legs: taxable=False, basis_usd carries from outgoing leg
    """
    # Separate candidate legs
    outflows = [e for e in events if e["event_type"] == "TRANSFER_OUT"]
    inflows  = [e for e in events if e["event_type"] == "TRANSFER_IN"]

    matched_ids = set()
    bridge_count = 0

    for out_ev in outflows:
        if out_ev["event_id"] in matched_ids:
            continue
        out_chain = out_ev["chain"]

        for in_ev in inflows:
            if in_ev["event_id"] in matched_ids:
                continue
            in_chain = in_ev["chain"]

            # Must cross between HL and EVM
            is_cross = (
                (out_chain == "hyperliquid" and in_chain != "hyperliquid") or
                (out_chain != "hyperliquid" and in_chain == "hyperliquid")
            )
            if not is_cross:
                continue

            # Same asset
            if out_ev["asset"].upper() != in_ev["asset"].upper():
                continue

            # Time window
            dt = abs(out_ev["timestamp"] - in_ev["timestamp"])
            if dt > BRIDGE_WINDOW_SECONDS:
                continue

            # Amount match (bridge fees consumed)
            if not _amounts_match(out_ev["amount"], in_ev["amount"]):
                continue

            # Match found
            bridge_id = f"bridge_{uuid.uuid4().hex[:8]}"
            basis     = out_ev["usd_value"]   # carry cost basis from outgoing leg

            out_ev["taxable"]         = False
            out_ev["bridge_match_id"] = bridge_id
            out_ev["sub_type"]        = "withdrawal" if out_chain == "hyperliquid" else "deposit_send"
            out_ev["event_type"]      = "BRIDGE"
            out_ev["notes"]           = f"bridge -> {in_chain}"

            in_ev["taxable"]         = False
            in_ev["bridge_match_id"] = bridge_id
            in_ev["basis_usd"]       = basis
            in_ev["sub_type"]        = "deposit" if in_chain == "hyperliquid" else "withdrawal_recv"
            in_ev["event_type"]      = "BRIDGE"
            in_ev["notes"]           = f"bridge ← {out_chain}  basis=${basis:,.2f}"

            matched_ids.add(out_ev["event_id"])
            matched_ids.add(in_ev["event_id"])
            bridge_count += 1
            break   # each outflow matches at most one inflow

    if bridge_count:
        print(f"  Bridge matcher: linked {bridge_count} deposit/withdrawal pair(s)")
    else:
        print("  Bridge matcher: no cross-chain pairs found "
              "(check timestamps or add HL txs to EVM export)")
    return events


# ---------------------------------------------------------------------------
# Load HL data
# ---------------------------------------------------------------------------

def load_hl_events(client: str, tax_year: int | None) -> list[dict]:
    client_dir = DATA_DIR / client
    events = []

    def _filter(rows):
        if tax_year is None:
            return rows
        return [r for r in rows if _ts(r.get("time_dt", "0")) // (365 * 86400) + 1970
                # simple year filter via datetime
                and datetime.fromtimestamp(_ts(r.get("time_dt", "0")),
                                           tz=timezone.utc).year == tax_year]

    perp = _load_csv(client_dir / "perp_fills.csv")
    spot = _load_csv(client_dir / "spot_fills.csv")
    fund = _load_csv(client_dir / "funding.csv")

    perp = _filter(perp)
    spot = _filter(spot)
    fund = _filter(fund)

    events += hl_perp_fills_to_events(client, perp)
    events += hl_spot_fills_to_events(client, spot)
    events += hl_funding_to_events(client, fund)

    print(f"  HL:  {len(perp):>6,} perp fills  "
          f"{len(spot):>6,} spot fills  "
          f"{len(fund):>6,} funding rows  -> {len(events):,} events")
    return events


# ---------------------------------------------------------------------------
# Main merge
# ---------------------------------------------------------------------------

def merge(client: str, evm_file: Path | None = None, tax_year: int | None = None) -> list[dict]:
    print(f"\n[merger] client={client}  year={tax_year or 'all'}")

    hl_events  = load_hl_events(client, tax_year)

    evm_events = []
    if evm_file and evm_file.exists():
        evm_rows   = _load_csv(evm_file)
        evm_events = evm_to_events(client, evm_rows)
        print(f"  EVM: {len(evm_rows):>6,} rows -> {len(evm_events):,} events  ({evm_file.name})")
    else:
        print("  EVM: 0 (pure Hyperliquid wallet)")

    all_events = hl_events + evm_events

    # Bridge matching
    all_events = match_bridges(all_events)

    # Sort by timestamp ascending
    all_events.sort(key=lambda e: e["timestamp"])

    # Deduplicate event_ids (same tx showing up twice)
    seen = set()
    deduped = []
    for e in all_events:
        if e["event_id"] not in seen:
            seen.add(e["event_id"])
            deduped.append(e)

    print(f"  Total: {len(deduped):,} unified events")
    return deduped


def save_merged(events: list[dict], client: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{client}_merged.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=UNIFIED_COLS)
        writer.writeheader()
        writer.writerows(events)
    print(f"  Saved: {out_path}")
    return out_path


def print_summary(events: list[dict]) -> None:
    from collections import Counter
    types  = Counter(e["event_type"]  for e in events)
    chains = Counter(e["chain"]       for e in events)
    bridges = sum(1 for e in events if e["bridge_match_id"])
    taxable = sum(1 for e in events if str(e["taxable"]).lower() in ("true", "1"))
    print(f"\n  Event types:  {dict(types)}")
    print(f"  Chains:       {dict(chains)}")
    print(f"  Bridge legs:  {bridges}")
    print(f"  Taxable:      {taxable} / {len(events)}")


# ---------------------------------------------------------------------------
# Pipeline helpers (called from src/main.py)
# ---------------------------------------------------------------------------

FLAGGED_COLS = [
    "item_id", "transaction_id", "item_type", "coin", "amount_usd",
    "conservative_treatment", "conservative_tax_impact",
    "moderate_treatment", "moderate_tax_impact",
    "differential", "authority_conservative", "authority_moderate",
    "risk_level", "memo_required", "form_8275_recommended",
    "partner_action", "inference_method",
    "aggressive_treatment", "aggressive_tax_impact", "aggressive_delta",
]


_SWAP_FLAG_THRESHOLD = 5_000.0   # flag EVM swaps with USD value above this
_STABLE_SYMBOLS = {
    "USDC", "USDT", "DAI", "BUSD", "FRAX", "LUSD",
    "CRVUSD", "PYUSD", "USDP", "GUSD", "TUSD",
}

# Known CEX hot-wallet addresses (lowercase). Transfers to/from these → CEX_IN / CEX_OUT.
# Everything else (P2P, bridges, direct sends) → LARGE_TRANSFER_IN / LARGE_TRANSFER_OUT.
KNOWN_CEX_ADDRESSES = {
    # Binance
    "0x28c6c06298d514db089934071355e5743bf21d60",
    "0xdfd5293d8e347dfe59e90efd55b2956a1343963d",
    "0x56eddb7aa87536c09ccc2793473599fd21a8b17f",
    "0x21a31ee1afc51d94c2efccaa2092ad1028285549",
    # Coinbase / Coinbase Prime
    "0xa9d1e08c7793af67e9d92fe308d5697fb81d3e43",
    "0x503828976d22510aad0201ac7ec88293211d23da",
    "0x71660c4005ba85c37c9d2d3c5f6e9f9c2f5e5f5",
    "0x77696bb39917c91a0c3908d577d5e322095425ca",
    # Kraken
    "0x2910543af39aba0cd09dbb2d50200b3e800a63d2",
    "0x0a869d79a7052c7f1b55a8ebabbea3420f0d1e13",
    "0xe853c56864a2ebe4576a807d26fdc4a0ada51919",
    # Gemini
    "0xd24400ae8bfebb18ca49be86258a3c749cf46853",
    "0x07ee55aa48bb72dcc6e9d78256648910de513eca",
    # OKX
    "0x6cc5f688a315f3dc28a7781717a9a798a59fda7b",
    "0x98ec059dc3adfbdd63429454aeb0c990fba4a128",
    # Bybit
    "0xf89d7b9c864f589bbf53a82105107622b35eaa40",
    "0x1db92e2eebc8e0c075a02bea49a2935bcd2dfcf4",
    # Bitfinex
    "0x742d35cc6634c0532925a3b844bc454e4438f44e",
    "0x876eabf441b2ee5b5b0554fd502a8e0600950cfa",
}


def _get_evm_swap_flags(client: str) -> list[dict]:
    """
    For EVM SWAP events with usd_value=0:
    - Fetch historical price via price_cache for each leg.
    - Classify into CEX_IN / CEX_OUT / EVM_SWAP based on which leg is priceable.
      CEX_OUT: received known token (ETH/USDC), sent meme/unknown → disposed of meme.
      CEX_IN:  received meme/unknown, sent known token → acquired meme.
      EVM_SWAP: both legs priceable → compute realized G/L.
    - Flag as MEDIUM if USD value > _SWAP_FLAG_THRESHOLD.
    - Coin displayed as {sent}→{received} (conventional swap direction).
    """
    try:
        from postprocess.price_cache import fetch_price_usd, SYMBOL_TO_ID, STABLECOINS as _PC_STABLES
    except ImportError:
        from price_cache import fetch_price_usd, SYMBOL_TO_ID, STABLECOINS as _PC_STABLES

    def _is_known(sym: str) -> bool:
        """Token is in our price catalog — failure to fetch = API error, not unknown token."""
        return sym.upper() in SYMBOL_TO_ID or sym.upper() in _PC_STABLES

    evm_path = OUT_DIR / f"{client}_evm.csv"
    if not evm_path.exists():
        return []

    rows   = _load_csv(evm_path)
    result = []
    counts = {"CEX_IN": 0, "CEX_OUT": 0, "EVM_SWAP": 0,
              "LARGE_TRANSFER_IN": 0, "LARGE_TRANSFER_OUT": 0}

    for r in rows:
        if r.get("type") != "swap":
            continue
        if _safe_float(r.get("usd_value")) > 0:
            continue   # already priced by source — skip

        # token_in  = received by wallet; token_out = sent from wallet
        token_in  = (r.get("token_in")  or "").upper().strip()
        token_out = (r.get("token_out") or "").upper().strip()
        amt_in    = _safe_float(r.get("amount_in"))
        amt_out   = _safe_float(r.get("amount_out"))
        ts        = int(_safe_float(r.get("timestamp", 0)))
        date_str  = _date(ts) if ts else ""
        tx_hash   = r.get("tx_hash", "")
        chain     = r.get("chain", "evm")
        to_addr   = (r.get("to_addr")   or "").lower()
        from_addr = (r.get("from_addr") or "").lower()
        is_cex    = to_addr in KNOWN_CEX_ADDRESSES or from_addr in KNOWN_CEX_ADDRESSES

        # Skip stable<->stable (USDC/USDT conversions: near-zero G/L, not actionable)
        if token_in in _STABLE_SYMBOLS and token_out in _STABLE_SYMBOLS:
            continue

        # Price each leg; stablecoins auto-return 1.0
        px_in  = fetch_price_usd(token_in,  date_str) if token_in  else None
        px_out = fetch_price_usd(token_out, date_str) if token_out else None

        # usd_in  = FMV of what wallet RECEIVED (token_in)
        # usd_out = FMV of what wallet SENT     (token_out)
        usd_in  = round(amt_in  * px_in,  2) if px_in  else 0.0
        usd_out = round(amt_out * px_out, 2) if px_out else 0.0

        # ── Classify ─────────────────────────────────────────────────────────
        if usd_in > 0 and usd_out > 0:
            # Both legs priced — regular taxable swap
            item_type  = "EVM_SWAP"
            usd_value  = max(usd_in, usd_out)
            gl         = round(usd_in - usd_out, 2)   # FMV received - FMV sent
            coin       = f"{token_out}->{token_in}"
            con_treat  = (
                f"§1001: {token_out}->{token_in} (~${usd_value:,.0f}). "
                f"Approx G/L: ${gl:+,.0f} (FMV received - FMV sent). "
                f"Precise G/L requires lot basis of {token_out}."
            )
            action     = (
                f"EVM swap {coin} on {date_str} (~${usd_value:,.0f}). "
                f"Approx G/L ${gl:+,.0f} -- confirm lot basis of {token_out} for Form 8949."
            )

        elif usd_in == 0 and usd_out > 0:
            # Received side is unpriced.
            # If token_in is a known catalog token that just failed to price (API error), skip.
            if _is_known(token_in):
                continue
            coin      = f"{token_out}->{token_in}"
            gl        = 0.0
            usd_value = usd_out
            if is_cex:
                item_type = "CEX_IN"
                con_treat = (
                    f"§1001: {token_out} disposed (~${usd_out:,.0f}) for {token_in} via CEX. "
                    f"Basis of {token_in} = ${usd_out:,.0f}. "
                    f"G/L on {token_out} pending lot matching."
                )
                action = (
                    f"CEX acquisition: {coin} on {date_str} (~${usd_value:,.0f}). "
                    f"Basis of {token_in} = ${usd_out:,.0f}. "
                    f"Confirm lot basis of {token_out} for G/L."
                )
            else:
                item_type = "LARGE_TRANSFER_IN"
                con_treat = (
                    f"Large inbound transfer: received {token_in} (unpriced), "
                    f"sent {token_out} (~${usd_out:,.0f}). Counterparty not a known CEX. "
                    "Verify source: if P2P purchase §1001 applies (basis = consideration); "
                    "if same-owner bridge non-taxable (basis carries); "
                    "if airdrop/gift FMV on receipt is ordinary income."
                )
                action = (
                    f"Large transfer in {coin} on {date_str} (~${usd_value:,.0f}). "
                    "Verify counterparty -- P2P, bridge, or airdrop treatment differs. "
                    f"Confirm lot basis of {token_out}."
                )

        elif usd_out == 0 and usd_in > 0:
            # Sent side is unpriced.
            if _is_known(token_out):
                continue
            coin      = f"{token_out}->{token_in}"
            gl        = 0.0
            usd_value = usd_in
            if is_cex:
                item_type = "CEX_OUT"
                con_treat = (
                    f"§1001: {token_out} disposed to CEX, realized ${usd_in:,.0f} in {token_in}. "
                    f"G/L = ${usd_in:,.0f} - basis of {token_out} (unknown). "
                    "Reconstruct basis from on-chain creation tx or prior-year return."
                )
                action = (
                    f"CEX disposal: {coin} on {date_str} (~${usd_value:,.0f} realized). "
                    f"Basis of {token_out} unknown -- reconstruct from creation tx."
                )
            else:
                item_type = "LARGE_TRANSFER_OUT"
                con_treat = (
                    f"Large outbound transfer: sent {token_out} (unpriced), "
                    f"received {token_in} (~${usd_in:,.0f}). Counterparty not a known CEX. "
                    "Verify recipient: if P2P sale §1001 applies (G/L = realized - basis); "
                    "if same-owner bridge non-taxable; if gift §1015 carryover basis to recipient."
                )
                action = (
                    f"Large transfer out {coin} on {date_str} (~${usd_value:,.0f}). "
                    "Verify counterparty -- P2P sale, bridge, or gift treatment differs. "
                    f"Basis of {token_out} required for G/L."
                )

        else:
            continue   # neither leg priceable — no flag possible

        if usd_value < _SWAP_FLAG_THRESHOLD:
            continue

        counts[item_type] += 1
        # Short transaction_id: "EVM_SWAP ETH->USDC (0xe5b4...3c40)"
        _short_tx = (
            f"EVM_SWAP {coin[:16]} ({tx_hash[:6]}...{tx_hash[-4:]})"
            if tx_hash and len(tx_hash) > 10 else f"EVM_SWAP {coin[:20]}"
        )
        result.append({
            "item_id":                 f"{item_type}_{tx_hash[:8] if tx_hash else 'unk'}",
            "transaction_id":          _short_tx,
            "item_type":               item_type,
            "coin":                    coin,
            "amount_usd":              round(usd_value, 2),
            "conservative_treatment":  con_treat,
            "conservative_tax_impact": gl,
            "moderate_treatment":      (
                "Same as conservative. Report on Form 8949. "
                "Holding period of outgoing asset determines ST vs LT capital gain rate."
            ),
            "moderate_tax_impact":     gl,
            "differential":            0,
            "authority_conservative":  "§1001; Rev. Rul. 2023-14",
            "authority_moderate":      "§1001; Rev. Rul. 2023-14",
            "risk_level":              "MEDIUM",
            "memo_required":           False,
            "form_8275_recommended":   False,
            "partner_action":          action,
            "inference_method":        "coingecko_historical_price",
            "aggressive_treatment":    "",
            "aggressive_tax_impact":   "",
            "aggressive_delta":        "",
        })

    # ── Aggregate into PDF-safe rows (>3 per type → 1 aggregate) ────────────
    INDIVIDUAL_LIMIT = 3

    by_type: dict[str, list[dict]] = {
        "CEX_IN": [], "CEX_OUT": [], "EVM_SWAP": [],
        "LARGE_TRANSFER_IN": [], "LARGE_TRANSFER_OUT": [],
    }
    for row in result:
        by_type.setdefault(row["item_type"], []).append(row)

    def _agg(rows: list[dict], itype: str) -> dict:
        total    = sum(float(r["amount_usd"]) for r in rows)
        total_gl = sum(float(r.get("conservative_tax_impact") or 0) for r in rows)
        coins    = sorted({r["coin"] for r in rows})
        coin_str = ", ".join(coins[:5]) + (f" +{len(coins)-5} more" if len(coins) > 5 else "")

        if itype == "CEX_IN":
            con    = (
                f"{len(rows)} token acquisitions via known CEX (~${total:,.0f} total). "
                "§1001: each swap disposes the outgoing token -- G/L pending lot matching. "
                "Basis of each acquired token = USD consideration paid."
            )
            action = (
                f"{len(rows)} CEX buys -- total ~${total:,.0f} consideration. "
                "Confirm lot basis of disposed token for each swap. Pairs: " + coin_str
            )
        elif itype == "CEX_OUT":
            con    = (
                f"{len(rows)} token disposals to known CEX (~${total:,.0f} total realized). "
                "§1001: each disposal is taxable -- G/L = realized - basis (unknown). "
                "Reconstruct basis from on-chain creation tx or prior-year return."
            )
            action = (
                f"{len(rows)} CEX sales -- total ~${total:,.0f} realized. "
                "Basis reconstruction required for each disposed token. Pairs: " + coin_str
            )
        elif itype == "EVM_SWAP":
            con    = (
                f"{len(rows)} priced EVM swaps (~${total:,.0f} total). "
                "§1001: each swap is a taxable disposition at FMV. "
                f"Approx aggregate G/L: ${total_gl:+,.0f} -- confirm lot basis for Form 8949."
            )
            action = (
                f"{len(rows)} EVM swaps -- total ~${total:,.0f}. "
                f"Approx G/L ${total_gl:+,.0f} -- confirm lot basis of each outgoing token. "
                "Pairs: " + coin_str
            )
        elif itype == "LARGE_TRANSFER_IN":
            con    = (
                f"{len(rows)} large inbound transfers (~${total:,.0f} total). "
                "Counterparty not a known CEX. Verify source for each: "
                "P2P purchase (§1001, basis = consideration), same-owner bridge (non-taxable), "
                "or airdrop/gift (FMV on receipt = ordinary income)."
            )
            action = (
                f"{len(rows)} large transfers in -- total ~${total:,.0f}. "
                "Verify counterparty for each -- treatment varies by source. Pairs: " + coin_str
            )
        else:  # LARGE_TRANSFER_OUT
            con    = (
                f"{len(rows)} large outbound transfers (~${total:,.0f} total). "
                "Counterparty not a known CEX. Verify recipient for each: "
                "P2P sale (§1001, G/L = realized - basis), same-owner bridge (non-taxable), "
                "or gift (§1015 carryover basis to recipient, not deductible)."
            )
            action = (
                f"{len(rows)} large transfers out -- total ~${total:,.0f}. "
                "Verify counterparty for each -- treatment varies by destination. Pairs: " + coin_str
            )

        return {
            "item_id":                 f"{itype}_AGG",
            "transaction_id":          f"{len(rows)} {itype.lower()} events",
            "item_type":               itype,
            "coin":                    f"{len(rows)} pairs",
            "amount_usd":              round(total, 2),
            "conservative_treatment":  con,
            "conservative_tax_impact": round(total_gl, 2),
            "moderate_treatment":      "Same as conservative. Verify each counterparty. ST vs LT per holding period.",
            "moderate_tax_impact":     round(total_gl, 2),
            "differential":            0,
            "authority_conservative":  "§1001; Rev. Rul. 2023-14",
            "authority_moderate":      "§1001; Rev. Rul. 2023-14",
            "risk_level":              "MEDIUM",
            "memo_required":           False,
            "form_8275_recommended":   False,
            "partner_action":          action,
            "inference_method":        "coingecko_historical_price + cex_address_match (aggregated)",
            "aggressive_treatment":    "",
            "aggressive_tax_impact":   "",
            "aggressive_delta":        "",
        }

    aggregated: list[dict] = []
    evm_limit = 5
    for itype, rows in by_type.items():
        limit = evm_limit if itype == "EVM_SWAP" else INDIVIDUAL_LIMIT
        if len(rows) > limit:
            aggregated.append(_agg(rows, itype))
        else:
            aggregated.extend(rows)

    if aggregated:
        parts    = [f"{v} {k}" for k, v in counts.items() if v]
        agg_note = f" -> {len(aggregated)} row(s)" if len(aggregated) < len(result) else ""
        print(f"  EVM swap flags: {len(result)} above ${_SWAP_FLAG_THRESHOLD:,.0f} "
              f"({', '.join(parts)}){agg_note}")
    return aggregated


def get_bridge_flagged_rows(client: str) -> list[dict]:
    """
    Read postprocess/unified/{client}_evm.csv and return bridge events
    formatted as flagged_report rows ready to append to the HL flagged CSV.

    LOW-risk bridges are collapsed into a single aggregate summary row.
    Any HIGH/MEDIUM bridge (rare) remains as an individual row.
    Returns [] if EVM file doesn't exist yet.
    """
    evm_path = OUT_DIR / f"{client}_evm.csv"
    if not evm_path.exists():
        return []

    rows = _load_csv(evm_path)

    low_count  = 0
    low_total  = 0.0
    result     = []

    for i, r in enumerate(rows):
        to_addr   = (r.get("to_addr") or "").lower()
        from_addr = (r.get("from_addr") or "").lower()
        if to_addr not in HL_BRIDGE_ADDRESSES and from_addr not in HL_BRIDGE_ADDRESSES:
            continue

        is_deposit = to_addr in HL_BRIDGE_ADDRESSES
        sub_type   = "DEPOSIT_TO_HL" if is_deposit else "WITHDRAWAL_FROM_HL"
        amount     = _safe_float(r.get("amount_out") or r.get("amount_in") or 0)
        asset      = (r.get("token_out") or r.get("token_in") or "USDC").upper()
        tx_hash    = r.get("tx_hash", "")
        chain      = r.get("chain", "")

        # All EVM-detected bridges are LOW risk; accumulate into aggregate
        low_count += 1
        low_total += amount

    # Single aggregate row for all LOW bridges
    if low_count:
        m = low_total / 1_000_000
        amt_str = f"~${m:.0f}M" if m >= 1 else f"~${low_total:,.0f}"
        basis_note = (
            f"Cost basis ${low_total:,.0f} carries to HL wallet — "
            "no step-up, no realization; basis_usd populated in unified_merged.csv."
        )
        result.append({
            "item_id":                  "BRIDGE_AGG",
            "transaction_id":           f"{low_count} HL\u2194EVM bridges",
            "item_type":                "BRIDGE",
            "coin":                     "USDC",
            "amount_usd":               round(low_total, 2),
            "conservative_treatment":   (
                f"Non-taxable same-owner transfer ({low_count} legs, total {amt_str}). "
                "No §1001 realization — basis carries forward to HL wallet. "
                "Detail in unified_merged.csv."
            ),
            "conservative_tax_impact":  0,
            "moderate_treatment":       "Non-taxable \u2014 same position as conservative.",
            "moderate_tax_impact":      0,
            "differential":             0,
            "authority_conservative":   "Rev. Rul. 2019-24; same-owner transfer, no §1001 realization",
            "authority_moderate":       "Rev. Rul. 2019-24; same-owner transfer, no §1001 realization",
            "risk_level":               "LOW",
            "memo_required":            False,
            "form_8275_recommended":    False,
            "partner_action": (
                f"{low_count} non-taxable USDC bridges (HL \u2194 EVM, total {amt_str})"
                f" \u2014 confirm same beneficial owner. Basis carries forward."
                f" Details in unified_merged.csv."
            ),
            "inference_method":         "bridge_address_match (aggregated)",
            "aggressive_treatment":     "Non-taxable \u2014 same position as conservative (no dispute).",
            "aggressive_tax_impact":    0,
            "aggressive_delta":         0,
        })

    # EVM swap flags (priced via CoinGecko)
    result += _get_evm_swap_flags(client)

    return result


# ---------------------------------------------------------------------------
# CSV sanitizer — strips non-ASCII chars from pipeline output CSVs
# ---------------------------------------------------------------------------

# Map every non-ASCII char we produce to a clean ASCII equivalent.
# § -> "Sec. "  |  em/en dash -> " - "  |  arrows -> "<->"  |  curly quotes -> straight
_ASCII_MAP = str.maketrans({
    '\u00a7': 'Sec. ',  # §  (section sign)
    '\u2014': ' - ',    # —  (em dash)
    '\u2013': '-',      # –  (en dash)
    '\u2012': '-',      # ‒  (figure dash)
    '\u2194': '<->',    # ↔
    '\u2192': '->',     # →
    '\u2190': '<-',     # ←
    '\u201c': '"',      # "  (left double quote)
    '\u201d': '"',      # "  (right double quote)
    '\u2018': "'",      # '  (left single quote)
    '\u2019': "'",      # '  (right single quote)
    '\u2026': '...',    # …  (ellipsis)
    '\u00b7': '*',      # ·  (middle dot)
    '\u00a0': ' ',      # non-breaking space
    '\u2022': '-',      # •  (bullet)
})


def _sanitize(s) -> str:
    return s.translate(_ASCII_MAP) if isinstance(s, str) else s


def sanitize_pipeline_outputs(client: str, tax_year: int) -> None:
    """
    Rewrite flagged_report_{year}.csv and form_8949_{year}.csv in-place,
    replacing all non-ASCII characters with ASCII equivalents so the files
    open cleanly in Excel / CCH Axcess without encoding errors.
    """
    import csv as _csv

    out_dir = BASE_DIR / "output" / client / str(tax_year)
    targets = [
        out_dir / f"flagged_report_{tax_year}.csv",
        out_dir / f"form_8949_{tax_year}.csv",
    ]

    for fpath in targets:
        if not fpath.exists():
            continue
        with open(fpath, newline="", encoding="utf-8") as f:
            reader  = _csv.DictReader(f)
            fields  = reader.fieldnames or []
            rows    = list(reader)

        clean = [{k: _sanitize(v) for k, v in row.items()} for row in rows]

        with open(fpath, "w", newline="", encoding="utf-8") as f:
            writer = _csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(clean)

        n_fixed = sum(
            1 for row in rows for v in row.values()
            if isinstance(v, str) and any(ord(c) > 127 for c in v)
        )
        print(f"  Sanitized {fpath.name}: {n_fixed} cells cleaned")


def get_unified_summary(client: str, tax_year: int) -> dict:
    """
    Run merge for client/year and return summary counts for pipeline output.
    Saves merged CSV to postprocess/unified/ AND copies to output/{client}/{year}/
    so it's co-located with the PDF and flagged report.
    Also sanitizes flagged_report and form_8949 CSVs to remove non-ASCII chars.
    """
    import shutil as _shutil

    evm_path   = OUT_DIR / f"{client}_evm.csv"
    events     = merge(client, evm_file=evm_path, tax_year=tax_year)
    save_merged(events, client)

    # Copy to output/{client}/{year}/ for PDF co-location
    merged_src = OUT_DIR / f"{client}_merged.csv"
    out_copy   = BASE_DIR / "output" / client / str(tax_year) / "unified_merged.csv"
    try:
        out_copy.parent.mkdir(parents=True, exist_ok=True)
        _shutil.copy2(merged_src, out_copy)
        print(f"  Copied unified_merged.csv -> {out_copy.parent}")
    except Exception as _e:
        print(f"  NOTE: Could not copy unified_merged.csv to output dir - {_e}")

    # Sanitize output CSVs to remove non-ASCII characters
    try:
        sanitize_pipeline_outputs(client, tax_year)
    except Exception as _e:
        print(f"  NOTE: CSV sanitize failed - {_e}")

    hl_count     = sum(1 for e in events if e["source"] == "hyperliquid")
    evm_count    = sum(1 for e in events if e["source"] == "evm")
    bridge_count = sum(1 for e in events if e["event_type"] == "BRIDGE")
    return {
        "total":  len(events),
        "hl":     hl_count,
        "evm":    evm_count,
        "bridge": bridge_count,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge HL + EVM into unified event timeline.")
    parser.add_argument("client",      help="Client name (e.g. whale)")
    parser.add_argument("--evm-file",  help="Path to EVM normalized CSV (default: postprocess/unified/{client}_evm.csv)")
    parser.add_argument("--year",      type=int, default=None, help="Filter to tax year (e.g. 2025)")
    args = parser.parse_args()

    evm_path = Path(args.evm_file) if args.evm_file else OUT_DIR / f"{args.client}_evm.csv"

    events = merge(args.client, evm_file=evm_path, tax_year=args.year)
    print_summary(events)
    save_merged(events, args.client)
