"""
tick_plant.py — KDB+/Q Tick-Plant & Feed Handler Simulation

Simulates the KDB+ tick-plant pattern:
  - Feed handlers receive raw FX tick data from ECN/broker sources
  - Tick-plant validates, timestamps, and normalises incoming ticks
  - Publishes to downstream subscribers via the upd() pattern
  - Supports multiple currency pair subscriptions

KDB+ parallel: equivalent to tickerplant.q + custom feedhandler.q
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Protocol


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FXTick:
    """A single FX market data tick event.

    KDB+ parallel: a row in the `quote` table with schema
    (time; sym; bid; ask; mid; bsize; asize; source)
    """
    timestamp: datetime
    pair: str                 # e.g. "EURUSD"
    bid: float
    ask: float
    mid: float
    volume: float = 0.0       # notional / lot size
    source: str = "ECN"       # feed source identifier
    sequence_no: int = 0      # monotonic sequence number (like KDB+ .z.n)

    def __post_init__(self) -> None:
        if self.bid <= 0 or self.ask <= 0:
            raise ValueError(f"Invalid tick: bid={self.bid}, ask={self.ask}")
        if self.ask < self.bid:
            raise ValueError(
                f"Crossed market: bid={self.bid} > ask={self.ask} for {self.pair}"
            )
        if not self.pair or len(self.pair) != 6:
            raise ValueError(f"Invalid currency pair: {self.pair!r}")
        # Recalculate mid if not provided or inconsistent
        computed_mid = (self.bid + self.ask) / 2.0
        if abs(self.mid - computed_mid) > 1e-6:
            self.mid = computed_mid

    @property
    def spread(self) -> float:
        """Bid-ask spread in pips (last 4 decimal places for most pairs)."""
        return round((self.ask - self.bid) * 10_000, 4)

    @property
    def spread_bps(self) -> float:
        """Bid-ask spread in basis points relative to mid."""
        if self.mid == 0:
            return 0.0
        return round((self.ask - self.bid) / self.mid * 10_000, 4)


@dataclass
class TickStats:
    """Per-pair statistics tracked by the tick-plant.

    KDB+ parallel: .tp.stats dictionary maintained in tick-plant process.
    """
    pair: str
    tick_count: int = 0
    last_tick: Optional[FXTick] = None
    total_volume: float = 0.0
    invalid_count: int = 0
    last_sequence: int = 0


# ---------------------------------------------------------------------------
# Subscriber protocol
# ---------------------------------------------------------------------------

class TickSubscriber(Protocol):
    """Protocol for downstream subscribers of tick-plant data.

    KDB+ parallel: subscribers connected via .z.ws or IPC handles that
    receive `upd` function calls from the tick-plant.
    """

    def on_tick(self, tick: FXTick) -> None:
        """Called by tick-plant when a new tick is published."""
        ...


# ---------------------------------------------------------------------------
# Tick-Plant
# ---------------------------------------------------------------------------

class TickPlant:
    """KDB+/Q Tick-Plant simulation.

    Responsibilities:
    - Accept raw FX tick data from feed handlers
    - Validate and normalise incoming ticks
    - Assign microsecond-precision timestamps (like KDB+ .z.p)
    - Maintain monotonic sequence numbers
    - Publish validated ticks to all registered subscribers (upd pattern)
    - Track per-pair statistics

    KDB+ parallel: tickerplant.q — the central message router of the
    KDB+ real-time data infrastructure.
    """

    def __init__(self, pairs: Optional[List[str]] = None) -> None:
        self._pairs: List[str] = pairs or []
        self._subscribers: List[TickSubscriber] = []
        self._stats: Dict[str, TickStats] = {p: TickStats(pair=p) for p in self._pairs}
        self._sequence: int = 0
        self._total_published: int = 0
        self._total_rejected: int = 0

    # --- Subscription management (IPC handle registration) ---

    def subscribe(self, subscriber: TickSubscriber) -> None:
        """Register a downstream subscriber. KDB+ parallel: .u.sub[`quote;()]"""
        if subscriber not in self._subscribers:
            self._subscribers.append(subscriber)

    def unsubscribe(self, subscriber: TickSubscriber) -> None:
        """Deregister a subscriber."""
        if subscriber in self._subscribers:
            self._subscribers.remove(subscriber)

    def add_pair(self, pair: str) -> None:
        """Add a currency pair to the tick-plant's universe."""
        if pair not in self._pairs:
            self._pairs.append(pair)
            self._stats[pair] = TickStats(pair=pair)

    # --- Core publish pipeline ---

    def publish(self, tick: FXTick) -> bool:
        """Validate, timestamp, and distribute a tick to all subscribers.

        KDB+ parallel: the tick-plant's `upd` call chain — validate →
        assign .z.p timestamp → publish to all subscriber handles.

        Returns True if the tick was published, False if rejected.
        """
        try:
            # Validate pair is in universe (configurable — strict mode)
            if self._pairs and tick.pair not in self._pairs:
                self._total_rejected += 1
                return False

            # Assign tick-plant timestamp if not already set (like KDB+ .z.p)
            if tick.timestamp is None:
                tick.timestamp = datetime.now(timezone.utc)

            # Assign monotonic sequence number
            self._sequence += 1
            tick.sequence_no = self._sequence

            # Update per-pair stats
            if tick.pair not in self._stats:
                self._stats[tick.pair] = TickStats(pair=tick.pair)
            stats = self._stats[tick.pair]
            stats.tick_count += 1
            stats.last_tick = tick
            stats.total_volume += tick.volume
            stats.last_sequence = tick.sequence_no

            # Distribute to all subscribers (upd pattern)
            for subscriber in self._subscribers:
                subscriber.on_tick(tick)

            self._total_published += 1
            return True

        except (ValueError, AttributeError):
            self._total_rejected += 1
            if tick.pair in self._stats:
                self._stats[tick.pair].invalid_count += 1
            return False

    def publish_batch(self, ticks: List[FXTick]) -> int:
        """Publish a batch of ticks. Returns count of successfully published ticks.

        KDB+ parallel: batch upd calls from a feed handler replaying
        a burst of ticks.
        """
        return sum(1 for t in ticks if self.publish(t))

    # --- Statistics & monitoring ---

    @property
    def total_published(self) -> int:
        return self._total_published

    @property
    def total_rejected(self) -> int:
        return self._total_rejected

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def get_stats(self, pair: str) -> Optional[TickStats]:
        """Return stats for a given currency pair."""
        return self._stats.get(pair)

    def get_all_stats(self) -> Dict[str, TickStats]:
        return dict(self._stats)

    def last_tick(self, pair: str) -> Optional[FXTick]:
        """Return the most recent tick for a given pair."""
        stats = self._stats.get(pair)
        return stats.last_tick if stats else None

    def reset_stats(self) -> None:
        """Reset all stats — called at start of new trading day."""
        for pair in self._stats:
            self._stats[pair] = TickStats(pair=pair)
        self._total_published = 0
        self._total_rejected = 0
        # Note: sequence number is NOT reset (monotonic across sessions)


# ---------------------------------------------------------------------------
# Feed Handler
# ---------------------------------------------------------------------------

class FeedHandler:
    """Simulates a KDB+ feed handler that sources data and forwards to tick-plant.

    KDB+ parallel: a custom feedhandler.q process that connects to an external
    data source (Reuters TREP, Bloomberg B-PIPE, internal ECN) and normalises
    data into the tick-plant's schema before publishing.
    """

    def __init__(self, tick_plant: TickPlant, source_name: str = "ECN") -> None:
        self._tick_plant = tick_plant
        self._source_name = source_name
        self._connected = False
        self._message_count = 0

    def connect(self) -> None:
        """Simulate connecting to a data source."""
        self._connected = True

    def disconnect(self) -> None:
        """Simulate disconnecting from data source."""
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def process_raw_message(
        self,
        pair: str,
        bid: float,
        ask: float,
        volume: float = 0.0,
        timestamp: Optional[datetime] = None,
    ) -> bool:
        """Process a raw feed message and forward to tick-plant.

        KDB+ parallel: the feedhandler's message callback that normalises
        source-specific wire format into the tick-plant's `quote` schema.
        """
        if not self._connected:
            return False

        if timestamp is None:
            timestamp = datetime.now(timezone.utc)

        try:
            mid = (bid + ask) / 2.0
            tick = FXTick(
                timestamp=timestamp,
                pair=pair,
                bid=bid,
                ask=ask,
                mid=mid,
                volume=volume,
                source=self._source_name,
            )
            self._message_count += 1
            return self._tick_plant.publish(tick)
        except ValueError:
            return False

    @property
    def message_count(self) -> int:
        return self._message_count
