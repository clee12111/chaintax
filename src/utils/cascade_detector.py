"""
cascade_detector.py

Detects cascade liquidation events: multiple coins liquidated within a
5-minute window on the same account.

A cascade occurs when forced position closures spread from one coin to others
due to cross-margin account equity falling below maintenance margin requirements.

Rules from the spec:
  1. Multi-coin cascade: 2+ different coins liquidated within a 5-minute window
  2. October 10, 2025 hardcode: any liquidation between 08:00 and 23:59 UTC on
     2025-10-10 is tagged OCTOBER_10_CASCADE regardless of multi-coin criteria.
     This covers the known market-wide ADL/liquidation event.

Usage:
    from src.utils.cascade_detector import CascadeDetector, CascadeTag

    detector = CascadeDetector(close_events)
    tags = detector.detect()
    # tags is a dict: close_event_index → CascadeTag
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

from src.ledger.lot_ledger import CloseEvent


# ── Result structure ───────────────────────────────────────────────────────────

@dataclass
class CascadeTag:
    """
    A tag applied to a liquidation close event.

    cascade_id:   Unique identifier for the cascade group (e.g. 'CASCADE_001')
    tag_type:     'MULTI_COIN' or 'OCTOBER_10_CASCADE' or 'BOTH'
    coins_in_window: list of coins that were liquidated in the same 5-min window
    window_start: UTC start of the detection window
    window_end:   UTC end of the detection window
    """
    cascade_id: str
    tag_type: str
    coins_in_window: list[str]
    window_start: datetime
    window_end: datetime

    @property
    def is_october_10(self) -> bool:
        return "OCTOBER_10_CASCADE" in self.tag_type

    @property
    def is_multi_coin(self) -> bool:
        return "MULTI_COIN" in self.tag_type


# ── Detector ───────────────────────────────────────────────────────────────────

class CascadeDetector:
    """
    Detects cascade liquidation events from a list of CloseEvent objects.

    Expects close events to have:
        close_time: timezone-aware UTC datetime
        is_liquidation: bool
        coin: accessed via the Lot — so this class needs lot data too.

    In practice, call detect_from_liquidation_list() which takes a simpler input.
    """

    CASCADE_WINDOW = timedelta(minutes=5)

    OCTOBER_10_START = datetime(2025, 10, 10, 8, 0, 0, tzinfo=timezone.utc)
    OCTOBER_10_END   = datetime(2025, 10, 10, 23, 59, 59, tzinfo=timezone.utc)

    def detect_from_liquidation_list(
        self,
        liquidations: list[dict],
    ) -> dict[str, CascadeTag]:
        """
        Detects cascades from a list of liquidation dicts.

        Each dict must have:
            event_id: str  (unique ID for this liquidation close event)
            coin:     str
            close_time: datetime (UTC, timezone-aware)

        Returns a dict mapping event_id → CascadeTag for all events
        that are part of a cascade.
        """
        if not liquidations:
            return {}

        # Sort by time
        sorted_liqs = sorted(liquidations, key=lambda x: x["close_time"])

        tags: dict[str, CascadeTag] = {}
        cascade_counter = 0

        # ── October 10 hardcode ───────────────────────────────────────────────
        oct10_events = [
            liq for liq in sorted_liqs
            if self.OCTOBER_10_START <= liq["close_time"] <= self.OCTOBER_10_END
        ]
        if oct10_events:
            cascade_counter += 1
            cascade_id = f"CASCADE_{cascade_counter:03d}_OCT10"
            coins = list({liq["coin"] for liq in oct10_events})
            for liq in oct10_events:
                tags[liq["event_id"]] = CascadeTag(
                    cascade_id=cascade_id,
                    tag_type="OCTOBER_10_CASCADE",
                    coins_in_window=coins,
                    window_start=self.OCTOBER_10_START,
                    window_end=self.OCTOBER_10_END,
                )

        # ── Multi-coin 5-minute window detection ─────────────────────────────
        # Sliding window: for each liquidation, look forward 5 minutes
        # and group all coins hit in that window.
        visited = set()
        for i, anchor in enumerate(sorted_liqs):
            if anchor["event_id"] in visited:
                continue

            window_end = anchor["close_time"] + self.CASCADE_WINDOW
            in_window = [
                liq for liq in sorted_liqs
                if anchor["close_time"] <= liq["close_time"] <= window_end
            ]

            coins_in_window = {liq["coin"] for liq in in_window}
            if len(coins_in_window) < 2:
                continue  # single coin, not a cascade

            # This is a multi-coin cascade
            cascade_counter += 1
            cascade_id = f"CASCADE_{cascade_counter:03d}_MULTI"
            coins_list = sorted(coins_in_window)

            for liq in in_window:
                event_id = liq["event_id"]
                visited.add(event_id)
                if event_id in tags:
                    # Already tagged as Oct 10 — merge
                    existing = tags[event_id]
                    tags[event_id] = CascadeTag(
                        cascade_id=f"{existing.cascade_id}+{cascade_id}",
                        tag_type="OCTOBER_10_CASCADE+MULTI_COIN",
                        coins_in_window=coins_list,
                        window_start=anchor["close_time"],
                        window_end=window_end,
                    )
                else:
                    tags[event_id] = CascadeTag(
                        cascade_id=cascade_id,
                        tag_type="MULTI_COIN",
                        coins_in_window=coins_list,
                        window_start=anchor["close_time"],
                        window_end=window_end,
                    )

        return tags
