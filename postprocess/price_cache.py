"""
price_cache.py — CoinGecko historical price fetcher with disk cache.

Cache stored at postprocess/prices_cache.json.
Stablecoins always return 1.0; unknown tokens return None (caller skips).

Usage:
    from postprocess.price_cache import fetch_price_usd
    px = fetch_price_usd("ETH", "2025-05-30")   # -> float or None
"""

import json
import os
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone, timedelta

CACHE_FILE = Path(__file__).parent / "prices_cache.json"

# Load API key from .env if present, or from environment variable
def _load_api_key() -> str:
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("COINGECKO_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    key = os.environ.get("COINGECKO_API_KEY")
    if not key:
        raise EnvironmentError(
            "COINGECKO_API_KEY environment variable required. "
            "Get a free key at https://www.coingecko.com/en/api"
        )
    return key

COINGECKO_API_KEY = _load_api_key()

# Demo API: 30 req/min. Dates older than this are outside the Demo tier's history window.
_MAX_HISTORY_MONTHS = 18
_SLEEP_BETWEEN_REQUESTS = 0.12   # 30 req/min -> 2s max; 0.12s is comfortable

STABLECOINS = {
    "USDC", "USDT", "DAI", "BUSD", "FRAX", "LUSD",
    "CRVUSD", "PYUSD", "USDP", "GUSD", "TUSD", "USDD",
}

# Symbol (uppercase) -> CoinGecko coin ID
SYMBOL_TO_ID: dict[str, str] = {
    "ETH":    "ethereum",
    "WETH":   "ethereum",      # wrapped -- same price
    "BTC":    "bitcoin",
    "WBTC":   "wrapped-bitcoin",
    "MATIC":  "matic-network",
    "POL":    "matic-network",
    "ARB":    "arbitrum",
    "OP":     "optimism",
    "LINK":   "chainlink",
    "UNI":    "uniswap",
    "AAVE":   "aave",
    "CRV":    "curve-dao-token",
    "LDO":    "lido-dao",
    "MKR":    "maker",
    "SNX":    "synthetix-network-token",
    "COMP":   "compound-governance-token",
    "CVX":    "convex-finance",
    "GMX":    "gmx",
    "GNS":    "gains-network",
    "PENDLE": "pendle",
    "STETH":  "staked-ether",
    "RETH":   "rocket-pool-eth",
    "CBETH":  "coinbase-wrapped-staked-eth",
    "PEPE":   "pepe",
    "SHIB":   "shiba-inu",
    "DOGE":   "dogecoin",
}

_cache: dict[str, float] = {}
_cache_loaded = False
# Track dates+coins that have already failed so we never retry within a run
_skip_set: set[str] = set()


def _load_cache() -> None:
    global _cache, _cache_loaded
    _cache_loaded = True
    if CACHE_FILE.exists():
        try:
            _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            _cache = {}


def _save_cache() -> None:
    CACHE_FILE.write_text(json.dumps(_cache, indent=2), encoding="utf-8")


def _is_old_date(date_str: str) -> bool:
    """Return True if date_str is older than _MAX_HISTORY_MONTHS ago."""
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=_MAX_HISTORY_MONTHS * 30)
        return dt < cutoff
    except Exception:
        return False


def fetch_price_usd(symbol: str, date_str: str) -> float | None:
    """
    Return USD price for symbol on date_str (YYYY-MM-DD).
    Returns 1.0 for stablecoins.
    Returns None if symbol unknown, date too old, or fetch fails.
    """
    sym = (symbol or "").upper().strip()
    if not sym:
        return None
    if sym in STABLECOINS:
        return 1.0

    cg_id = SYMBOL_TO_ID.get(sym)
    if not cg_id:
        return None  # unknown token -- caller skips

    if not _cache_loaded:
        _load_cache()

    cache_key = f"{cg_id}_{date_str}"

    # Cache hit -- never re-fetch
    if cache_key in _cache:
        return _cache[cache_key]

    # Already failed this session -- skip immediately
    if cache_key in _skip_set:
        return None

    # Date outside Demo tier history window -- skip without hitting the API
    if _is_old_date(date_str):
        _skip_set.add(cache_key)
        print(f"  [price_cache] Skipping old/restricted date: {sym} on {date_str}")
        return None

    # CoinGecko history endpoint uses DD-MM-YYYY
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        cg_date = dt.strftime("%d-%m-%Y")
    except Exception:
        return None

    url = (
        f"https://api.coingecko.com/api/v3/coins/{cg_id}/history"
        f"?date={cg_date}&localization=false&x_cg_demo_api_key={COINGECKO_API_KEY}"
    )

    max_retries = 2 if COINGECKO_API_KEY else 1

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "ChainTax/1.0",
                    "Accept":     "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read())
            px = data.get("market_data", {}).get("current_price", {}).get("usd")
            if px:
                _cache[cache_key] = float(px)
                _save_cache()
                time.sleep(_SLEEP_BETWEEN_REQUESTS)
                return float(px)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                # Unauthorized -- key invalid or date outside tier; no point retrying
                _skip_set.add(cache_key)
                print(f"  [price_cache] Skipping old/restricted date: {sym} on {date_str}")
                return None
            elif e.code == 429:
                wait = 5 * (attempt + 1)
                print(f"  [price_cache] Rate limited -- sleeping {wait}s (attempt {attempt + 1})")
                time.sleep(wait)
            else:
                print(f"  [price_cache] HTTP {e.code} for {sym} on {date_str}")
                break
        except Exception as ex:
            print(f"  [price_cache] fetch error for {sym} on {date_str}: {ex}")
            break

    _skip_set.add(cache_key)
    return None
