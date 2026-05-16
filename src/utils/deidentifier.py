"""
deidentifier.py

Strips PII from ChainTax output files before sharing with third parties
(reviewers, testers, other partners).

What gets stripped / replaced:
  - Wallet addresses  → WALLET_REDACTED (but preserved in a separate key file)
  - Client names      → CLIENT_[N]
  - Account IDs       → ACCOUNT_[N]
  - Tax IDs (SSN/EIN) → TAX_ID_REDACTED
  - Email addresses   → EMAIL_REDACTED

What is intentionally LEFT ALONE:
  - Transaction hashes / on-chain IDs — public blockchain data
  - Coin names, dates, amounts, G/L — needed for tax review
  - Matter references (MATTER-001, etc.) — already anonymized by design

Usage:
    from src.utils.deidentifier import Deidentifier

    d = Deidentifier()

    # Strip a single CSV (returns cleaned DataFrame + mapping dict)
    clean_df, mapping = d.deidentify_csv("output/whale/flagged_report_2025.csv")
    clean_df.to_csv("output/whale/flagged_report_2025_REDACTED.csv", index=False)

    # Strip a directory of CSVs in place (writes _REDACTED versions)
    d.deidentify_directory("output/whale/", pattern="*.csv")

    # Save the mapping so you can reverse if needed
    d.save_mapping("output/whale/redaction_key.json")

    # Reverse: restore PII in a redacted file
    d.restore_csv("output/whale/flagged_report_2025_REDACTED.csv",
                  key_path="output/whale/redaction_key.json")
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import pandas as pd


# ── Regex patterns ─────────────────────────────────────────────────────────────

# Ethereum/EVM wallet address: 0x followed by 40 hex chars
_RE_WALLET = re.compile(r'\b0x[0-9a-fA-F]{40}\b')

# SSN: 123-45-6789 or 123 45 6789
_RE_SSN = re.compile(r'\b\d{3}[-\s]\d{2}[-\s]\d{4}\b')

# EIN: 12-3456789
_RE_EIN = re.compile(r'\b\d{2}-\d{7}\b')

# Email address
_RE_EMAIL = re.compile(r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b')


# ── Deidentifier class ─────────────────────────────────────────────────────────

class Deidentifier:
    """
    Stateful deidentifier.  Accumulates a mapping of original→redacted values
    across multiple files so the same wallet always gets the same token.
    """

    def __init__(
        self,
        client_names: Optional[list[str]] = None,
        account_ids: Optional[list[str]] = None,
    ):
        """
        Parameters
        ----------
        client_names : list of str
            Known client names to strip (e.g. ["Jane Doe", "John Smith"]).
            Case-insensitive.
        account_ids : list of str
            Known account IDs or matter numbers to strip.
        """
        self._client_names  = [n.lower() for n in (client_names or [])]
        self._account_ids   = list(account_ids or [])

        # Running mapping: original_value → redacted_token
        self._mapping: dict[str, str] = {}
        self._wallet_counter  = 0
        self._client_counter  = 0
        self._account_counter = 0

    # ── Public API ─────────────────────────────────────────────────────────────

    def deidentify_csv(
        self, path: str, columns: Optional[list[str]] = None
    ) -> tuple[pd.DataFrame, dict[str, str]]:
        """
        Reads a CSV, strips PII from all string columns (or named columns),
        and returns the cleaned DataFrame plus the running mapping dict.

        Parameters
        ----------
        path     : path to CSV
        columns  : limit scanning to these columns (default: all object dtype)
        """
        df = pd.read_csv(path)
        cols = columns or df.select_dtypes(include=["object"]).columns.tolist()
        for col in cols:
            if col in df.columns:
                df[col] = df[col].astype(str).apply(self._scrub_string)
        return df, dict(self._mapping)

    def deidentify_directory(
        self,
        directory: str,
        pattern: str = "*.csv",
        suffix: str = "_REDACTED",
    ) -> list[str]:
        """
        Processes all matching files in a directory, writing cleaned versions
        with `suffix` appended before the extension.

        Returns a list of output paths.
        """
        out_paths = []
        for p in sorted(Path(directory).glob(pattern)):
            if suffix in p.stem:
                continue  # skip already-redacted files
            clean_df, _ = self.deidentify_csv(str(p))
            out = p.with_stem(p.stem + suffix)
            clean_df.to_csv(str(out), index=False)
            print(f"  Redacted: {out}")
            out_paths.append(str(out))
        return out_paths

    def save_mapping(self, path: str) -> None:
        """Saves the current mapping dict as JSON (the key to reverse redaction)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self._mapping, f, indent=2)
        print(f"  Mapping saved: {out} ({len(self._mapping)} entries)")

    def restore_csv(
        self,
        redacted_path: str,
        key_path: str,
        output_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Reverses redaction using the mapping JSON file.

        Parameters
        ----------
        redacted_path : path to the _REDACTED.csv
        key_path      : path to the mapping JSON saved by save_mapping()
        output_path   : where to save restored CSV (default: removes _REDACTED suffix)
        """
        with open(key_path, encoding="utf-8") as f:
            mapping = json.load(f)
        reverse = {v: k for k, v in mapping.items()}

        df = pd.read_csv(redacted_path)
        cols = df.select_dtypes(include=["object"]).columns.tolist()
        for col in cols:
            df[col] = df[col].astype(str).apply(
                lambda s: self._restore_string(s, reverse)
            )

        if output_path is None:
            p = Path(redacted_path)
            output_path = str(p.with_stem(p.stem.replace("_REDACTED", "")))

        df.to_csv(output_path, index=False)
        print(f"  Restored: {output_path}")
        return df

    # ── Core scrubbing ─────────────────────────────────────────────────────────

    def _scrub_string(self, s: str) -> str:
        """Applies all redaction rules to a single string value."""
        if not isinstance(s, str) or s in ("nan", "None", ""):
            return s

        # Wallet addresses (must run before generic hex patterns)
        s = _RE_WALLET.sub(lambda m: self._token_for(m.group(), self._wallet_token), s)

        # Tax IDs
        s = _RE_SSN.sub("TAX_ID_REDACTED", s)
        s = _RE_EIN.sub("TAX_ID_REDACTED", s)

        # Emails
        s = _RE_EMAIL.sub("EMAIL_REDACTED", s)

        # Known client names (case-insensitive whole-word match)
        for name in self._client_names:
            pat = re.compile(re.escape(name), re.IGNORECASE)
            s = pat.sub(lambda m: self._token_for(m.group().lower(), self._client_token), s)

        # Known account IDs (exact match)
        for acct in self._account_ids:
            if acct in s:
                s = s.replace(acct, self._token_for(acct, self._account_token))

        return s

    def _restore_string(self, s: str, reverse: dict[str, str]) -> str:
        """Replaces all known redaction tokens with original values."""
        for token, original in reverse.items():
            s = s.replace(token, original)
        return s

    # ── Token factories ────────────────────────────────────────────────────────

    def _token_for(self, original: str, factory) -> str:
        """Returns existing token or mints a new one via `factory`."""
        if original not in self._mapping:
            self._mapping[original] = factory()
        return self._mapping[original]

    def _wallet_token(self) -> str:
        self._wallet_counter += 1
        return f"WALLET_{self._wallet_counter:03d}"

    def _client_token(self) -> str:
        self._client_counter += 1
        return f"CLIENT_{self._client_counter}"

    def _account_token(self) -> str:
        self._account_counter += 1
        return f"ACCOUNT_{self._account_counter}"


# ── Quick scrub helper (no class needed) ──────────────────────────────────────

def scrub_string(s: str) -> str:
    """
    Stateless single-string scrub — replaces wallets/SSNs/emails with
    generic tokens.  Use Deidentifier class for consistent multi-file mapping.
    """
    d = Deidentifier()
    return d._scrub_string(s)


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m src.utils.deidentifier <input.csv> [output.csv]")
        print("  python -m src.utils.deidentifier --dir <directory> [--pattern *.csv]")
        sys.exit(1)

    if sys.argv[1] == "--dir":
        directory = sys.argv[2] if len(sys.argv) > 2 else "output/"
        pattern   = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--pattern" else "*.csv"
        d = Deidentifier()
        paths = d.deidentify_directory(directory, pattern=pattern)
        key_path = str(Path(directory) / "redaction_key.json")
        d.save_mapping(key_path)
        print(f"\nDone. {len(paths)} file(s) redacted. Key saved to {key_path}")
    else:
        in_path  = sys.argv[1]
        out_path = sys.argv[2] if len(sys.argv) > 2 else in_path.replace(".csv", "_REDACTED.csv")
        d = Deidentifier()
        clean_df, _ = d.deidentify_csv(in_path)
        clean_df.to_csv(out_path, index=False)
        key_path = out_path.replace("_REDACTED.csv", "_redaction_key.json").replace(".csv", "_redaction_key.json")
        d.save_mapping(key_path)
        print(f"Done. Redacted: {out_path}")
