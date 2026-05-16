"""
straddle_detector.py

Detects §1092 straddle risk in perpetual futures positions.

§1092 says: if you hold two offsetting positions (a "straddle"), you cannot
deduct a loss on one leg until you also close the offsetting gain leg.
The loss is deferred to the extent of unrecognized gain on the other leg.

Three tiers of straddle risk detected here:

  SAME_COIN_STRADDLE (HIGH)
    Long and short perp open simultaneously in the same coin.
    Classic §1092 straddle. Loss on either leg is deferred.
    Rare on Hyperliquid (exchange normally nets) but possible via flips
    that left a residual opposing lot.

  SPOT_VS_PERP_STRADDLE (HIGH)
    Long spot position + short perp in the same coin simultaneously.
    Very common "hedging" pattern. IRS has taken the position that
    a long spot + short futures = §1092 straddle.
    Authority: §1092(c)(2); Notice 2003-54.

  CORRELATED_STRADDLE (MEDIUM)
    Opposing positions in highly correlated coins at the same time
    (e.g. long BTC + short ETH, or long SOL + short BTC).
    §1092 may apply if positions are "substantially similar or related."
    Weaker argument than same-coin — partner judgment required.

Output: StraddleClassification with one StraddleResult per detected pair.
Each result carries the period of overlap, the coins involved, and the
deferred-loss exposure (the loss recognized while the offsetting gain existed).

Usage:
    from src.classification.straddle_detector import StraddleDetector
    detector = StraddleDetector(perp_fills, spot_fills, tax_year=2025)
    result = detector.detect()
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd


# ── Correlation map ────────────────────────────────────────────────────────────
# Pairs that are "substantially similar or related" under §1092.
# HIGH = strong correlation (same underlying theme), MEDIUM = moderate.
CORRELATED_PAIRS: dict[frozenset, str] = {
    frozenset(["BTC", "ETH"]):   "HIGH",
    frozenset(["BTC", "SOL"]):   "MEDIUM",
    frozenset(["ETH", "SOL"]):   "MEDIUM",
    frozenset(["BTC", "DOGE"]):  "MEDIUM",
    frozenset(["ETH", "LINK"]):  "MEDIUM",
    frozenset(["SOL", "AVAX"]):  "MEDIUM",
    frozenset(["BTC", "XRP"]):   "MEDIUM",
}


# ── Result structures ──────────────────────────────────────────────────────────

@dataclass
class StraddleResult:
    """A detected straddle (or potential straddle) for one overlapping period."""
    result_id:      str
    straddle_type:  str         # SAME_COIN_STRADDLE / SPOT_VS_PERP_STRADDLE / CORRELATED_STRADDLE
    coin_long:      str         # coin held long
    coin_short:     str         # coin held short (may equal coin_long)
    overlap_start:  datetime
    overlap_end:    Optional[datetime]  # None if still open at year-end
    overlap_days:   int

    # Position sizing at overlap start
    long_sz:        float = 0.0
    short_sz:       float = 0.0

    # Estimated deferred-loss exposure
    # = losses closed on the loss leg while the offsetting gain was open
    deferred_loss_exposure: float = 0.0

    # Risk
    risk_level:     str = "HIGH"
    requires_flag:  bool = True
    tax_year:       int = 2025

    @property
    def description(self) -> str:
        if self.coin_long == self.coin_short:
            return f"Long + Short {self.coin_long} simultaneously"
        return f"Long {self.coin_long} + Short {self.coin_short}"


@dataclass
class StraddleClassification:
    results:        list[StraddleResult] = field(default_factory=list)
    flagged_count:  int = 0
    high_count:     int = 0
    medium_count:   int = 0


# ── Detector ───────────────────────────────────────────────────────────────────

class StraddleDetector:
    """
    Detects §1092 straddle risk from fills DataFrames.

    Works entirely from fills (not the lot ledger) so it can trace
    exact open/close timing without needing lot-level reconstruction.
    """

    MIN_OVERLAP_SECONDS = 259_200   # require at least 3 full days of overlap
    MIN_EXPOSURE_USD    = 100_000.0 # only flag straddles with material deferred-loss exposure

    def __init__(
        self,
        perp_fills: pd.DataFrame,
        spot_fills: Optional[pd.DataFrame] = None,
        tax_year: int = 2025,
    ):
        self.perp  = perp_fills.copy()
        self.spot  = spot_fills.copy() if spot_fills is not None else pd.DataFrame()
        self.tax_year = tax_year

        # Filter to tax year only
        self.perp = self.perp[self.perp["time_dt"].dt.year == tax_year].copy()
        if not self.spot.empty:
            self.spot = self.spot[self.spot["time_dt"].dt.year == tax_year].copy()

    def detect(self) -> StraddleClassification:
        classification = StraddleClassification()
        results = []

        # 1 — Same-coin simultaneous long + short perp
        results += self._detect_same_coin_perp()

        # 2 — Spot long + perp short (same coin)
        if not self.spot.empty:
            results += self._detect_spot_vs_perp()

        # 3 — Correlated pair opposing positions
        results += self._detect_correlated()

        # Deduplicate: if same coin pair shows up in multiple categories, keep highest risk
        seen: dict[str, StraddleResult] = {}
        for r in results:
            key = tuple(sorted([r.coin_long, r.coin_short]))
            if key not in seen or r.risk_level == "HIGH":
                seen[key] = r

        classification.results = sorted(
            seen.values(),
            key=lambda r: (0 if r.risk_level == "HIGH" else 1, -r.deferred_loss_exposure),
        )
        classification.flagged_count = len(classification.results)
        classification.high_count   = sum(1 for r in classification.results if r.risk_level == "HIGH")
        classification.medium_count = sum(1 for r in classification.results if r.risk_level == "MEDIUM")
        return classification

    # ── Detection methods ──────────────────────────────────────────────────────

    def _detect_same_coin_perp(self) -> list[StraddleResult]:
        """Check for simultaneous long + short perp in the same coin."""
        results = []
        for coin in self.perp["coin"].unique():
            coin_fills = self.perp[self.perp["coin"] == coin].sort_values("time_dt")
            intervals = self._build_position_intervals(coin_fills)
            long_ivs  = [(s, e, sz) for (s, e, sz, direction) in intervals if direction == "long"]
            short_ivs = [(s, e, sz) for (s, e, sz, direction) in intervals if direction == "short"]
            overlaps  = self._find_overlaps(long_ivs, short_ivs)
            for start, end, long_sz, short_sz in overlaps:
                duration = (end - start).total_seconds() if end else 86400
                if duration < self.MIN_OVERLAP_SECONDS:
                    continue
                # Ignore de minimis hedges: short < 5% of long is noise
                if long_sz > 0 and short_sz / long_sz < 0.10:
                    continue
                exposure = self._estimate_exposure(coin_fills, start, end, side="short")
                if abs(exposure) < self.MIN_EXPOSURE_USD:
                    continue
                results.append(StraddleResult(
                    result_id=str(uuid.uuid4()),
                    straddle_type="SAME_COIN_STRADDLE",
                    coin_long=coin, coin_short=coin,
                    overlap_start=start, overlap_end=end,
                    overlap_days=max(1, int(duration / 86400)),
                    long_sz=long_sz, short_sz=short_sz,
                    deferred_loss_exposure=abs(exposure),
                    risk_level="HIGH",
                    tax_year=self.tax_year,
                ))
        return results

    def _detect_spot_vs_perp(self) -> list[StraddleResult]:
        """Check for spot long + perp short in the same underlying coin."""
        results = []
        spot_coins = set(self.spot["coin"].unique())
        perp_coins = set(self.perp["coin"].unique())
        common = spot_coins & perp_coins
        for coin in common:
            spot_coin_fills = self.spot[self.spot["coin"] == coin].sort_values("time_dt")
            perp_coin_fills = self.perp[self.perp["coin"] == coin].sort_values("time_dt")
            spot_long_ivs  = [(s, e, sz) for (s, e, sz, d) in
                               self._build_position_intervals(spot_coin_fills) if d == "long"]
            perp_short_ivs = [(s, e, sz) for (s, e, sz, d) in
                               self._build_position_intervals(perp_coin_fills) if d == "short"]
            overlaps = self._find_overlaps(spot_long_ivs, perp_short_ivs)
            for start, end, long_sz, short_sz in overlaps:
                duration = (end - start).total_seconds() if end else 86400
                if duration < self.MIN_OVERLAP_SECONDS:
                    continue
                if long_sz > 0 and short_sz / long_sz < 0.10:
                    continue
                exposure = self._estimate_exposure(perp_coin_fills, start, end, side="short")
                if abs(exposure) < self.MIN_EXPOSURE_USD:
                    continue
                results.append(StraddleResult(
                    result_id=str(uuid.uuid4()),
                    straddle_type="SPOT_VS_PERP_STRADDLE",
                    coin_long=coin, coin_short=coin,
                    overlap_start=start, overlap_end=end,
                    overlap_days=max(1, int(duration / 86400)),
                    long_sz=long_sz, short_sz=short_sz,
                    deferred_loss_exposure=abs(exposure),
                    risk_level="HIGH",
                    tax_year=self.tax_year,
                ))
        return results

    def _detect_correlated(self) -> list[StraddleResult]:
        """Check for opposing positions in correlated coin pairs."""
        results = []
        perp_coins = list(self.perp["coin"].unique())
        checked = set()
        for i, coin_a in enumerate(perp_coins):
            for coin_b in perp_coins[i + 1:]:
                pair = frozenset([coin_a, coin_b])
                if pair in checked or pair not in CORRELATED_PAIRS:
                    continue
                checked.add(pair)
                correlation = CORRELATED_PAIRS[pair]
                risk = "HIGH" if correlation == "HIGH" else "MEDIUM"

                fills_a = self.perp[self.perp["coin"] == coin_a].sort_values("time_dt")
                fills_b = self.perp[self.perp["coin"] == coin_b].sort_values("time_dt")
                ivs_a = self._build_position_intervals(fills_a)
                ivs_b = self._build_position_intervals(fills_b)

                # Check: long A + short B, and short A + long B
                for (long_coin, short_coin, long_ivs_src, short_ivs_src, long_fills, short_fills) in [
                    (coin_a, coin_b,
                     [(s,e,sz) for s,e,sz,d in ivs_a if d=="long"],
                     [(s,e,sz) for s,e,sz,d in ivs_b if d=="short"],
                     fills_a, fills_b),
                    (coin_b, coin_a,
                     [(s,e,sz) for s,e,sz,d in ivs_b if d=="long"],
                     [(s,e,sz) for s,e,sz,d in ivs_a if d=="short"],
                     fills_b, fills_a),
                ]:
                    overlaps = self._find_overlaps(long_ivs_src, short_ivs_src)
                    for start, end, long_sz, short_sz in overlaps:
                        duration = (end - start).total_seconds() if end else 86400
                        if duration < self.MIN_OVERLAP_SECONDS:
                            continue
                        exposure = self._estimate_exposure(short_fills, start, end, side="short")
                        if abs(exposure) < self.MIN_EXPOSURE_USD:
                            continue
                        results.append(StraddleResult(
                            result_id=str(uuid.uuid4()),
                            straddle_type="CORRELATED_STRADDLE",
                            coin_long=long_coin, coin_short=short_coin,
                            overlap_start=start, overlap_end=end,
                            overlap_days=max(1, int(duration / 86400)),
                            long_sz=long_sz, short_sz=short_sz,
                            deferred_loss_exposure=abs(exposure),
                            risk_level=risk,
                            tax_year=self.tax_year,
                        ))
        return results

    # ── Position interval builder ──────────────────────────────────────────────

    def _build_position_intervals(
        self, fills: pd.DataFrame
    ) -> list[tuple[datetime, Optional[datetime], float, str]]:
        """
        Returns list of (open_time, close_time_or_None, size, 'long'|'short')
        for each continuous open period in fills.
        """
        if fills.empty:
            return []

        intervals = []
        net_long = 0.0
        net_short = 0.0
        open_long_time: Optional[datetime] = None
        open_short_time: Optional[datetime] = None

        for row in fills.itertuples(index=False):
            direction = getattr(row, "dir", "") or ""
            sz = float(getattr(row, "sz", 0) or 0)
            t = row.time_dt

            if "Open Long" in direction or direction == "Buy":
                if net_long == 0:
                    open_long_time = t
                net_long += sz
            elif "Close Long" in direction or ("Liquidated" in direction and "Long" in direction):
                net_long = max(0, net_long - sz)
                if net_long == 0 and open_long_time:
                    intervals.append((open_long_time, t, sz, "long"))
                    open_long_time = None
            elif "Open Short" in direction:
                if net_short == 0:
                    open_short_time = t
                net_short += sz
            elif "Close Short" in direction or ("Liquidated" in direction and "Short" in direction):
                net_short = max(0, net_short - sz)
                if net_short == 0 and open_short_time:
                    intervals.append((open_short_time, t, sz, "short"))
                    open_short_time = None

        # Still-open positions at year end
        if net_long > 0 and open_long_time:
            intervals.append((open_long_time, None, net_long, "long"))
        if net_short > 0 and open_short_time:
            intervals.append((open_short_time, None, net_short, "short"))

        return intervals

    def _find_overlaps(
        self,
        ivs_a: list[tuple],
        ivs_b: list[tuple],
    ) -> list[tuple[datetime, Optional[datetime], float, float]]:
        """Returns (overlap_start, overlap_end, sz_a, sz_b) for each overlapping pair."""
        overlaps = []
        FAR_FUTURE = datetime(2099, 1, 1, tzinfo=ivs_a[0][0].tzinfo) if ivs_a else None
        for (s_a, e_a, sz_a) in ivs_a:
            end_a = e_a or FAR_FUTURE
            for (s_b, e_b, sz_b) in ivs_b:
                end_b = e_b or FAR_FUTURE
                overlap_start = max(s_a, s_b)
                overlap_end   = min(end_a, end_b)
                if overlap_start < overlap_end:
                    actual_end = None if (e_a is None or e_b is None) else overlap_end
                    overlaps.append((overlap_start, actual_end, sz_a, sz_b))
        return overlaps

    def _estimate_exposure(
        self,
        fills: pd.DataFrame,
        start: datetime,
        end: Optional[datetime],
        side: str = "short",
    ) -> float:
        """
        Deferred-loss exposure: sum of closedPnl on the SPECIFIED leg only
        during the straddle overlap period.

        Using side-specific close dirs prevents the long leg's losses from being
        attributed to the short leg (or vice versa) in a same-coin straddle.
        """
        if "closedPnl" not in fills.columns:
            window = fills[(fills["time_dt"] >= start)]
            if end:
                window = window[fills["time_dt"] <= end]
            return float((window["px"] * window["sz"]).sum()) * 0.05

        # Only count closes on the SPECIFIED side
        if side == "short":
            close_dirs = {"Close Short", "Liquidated Cross Short", "Liquidated Isolated Short"}
        else:
            close_dirs = {"Close Long", "Liquidated Cross Long", "Liquidated Isolated Long"}

        mask = fills["time_dt"] >= start
        if end:
            mask &= fills["time_dt"] <= end
        mask &= fills["dir"].isin(close_dirs)
        pnl = fills[mask]["closedPnl"].sum()
        return float(pnl) if pnl < 0 else 0.0  # only count losses (deferred loss exposure)
