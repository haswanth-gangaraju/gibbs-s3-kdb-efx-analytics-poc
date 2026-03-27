"""
rdb.py — Real-Time Database (RDB) Simulation

Simulates the KDB+/Q RDB pattern:
  - Accumulates intraday tick data in memory (like KDB+ `quote` and `trade` tables)
  - Subscribes to tick-plant via the upd pattern
  - Supports Q-style temporal queries and OHLCV `xbar` aggregation
  - Implements EOD (end-of-day) save mechanics to persist data to HDB
  - Resets at start of new trading day

KDB+ parallel: r.q (RDB process) in the standard KDB+ tick architecture
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from tick_plant import FXTick


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class OHLCVBar:
    """OHLCV bar produced by xbar-style aggregation.

    KDB+ parallel: result of `select open:first bid, high:max bid, low:min bid,
    close:last bid, volume:sum size by xbar[5*60*1000000000; time], sym from quote`
    """
    pair: str
    bar_start: datetime
    bar_end: datetime
    open: float
    high: float
    low: float
    close: float
    vwap: float
    volume: float
    tick_count: int


@dataclass
class RDBSnapshot:
    """Snapshot of RDB state — used for EOD handoff to HDB."""
    snapshot_date: date
    ticks: Dict[str, List[FXTick]]  # pair -> list of ticks
    tick_counts: Dict[str, int]
    total_ticks: int


# ---------------------------------------------------------------------------
# RDB
# ---------------------------------------------------------------------------

class RDB:
    """KDB+/Q Real-Time Database (RDB) simulation.

    Accumulates the current trading day's FX tick data in memory.
    Subscribes to tick-plant via `on_tick` (the upd pattern equivalent).
    Provides intraday query capabilities and EOD save mechanics.

    KDB+ parallel: the RDB process (r.q) that receives upd calls from
    the tick-plant, accumulates data in in-memory tables, and saves
    to HDB partition at end of day.
    """

    def __init__(self) -> None:
        # Main quote table: pair -> list of ticks (ordered by time)
        # KDB+ parallel: in-memory `quote` table
        self._quotes: Dict[str, List[FXTick]] = defaultdict(list)

        # Trade table: for TCA — pair -> list of trade events
        self._trades: Dict[str, List[dict]] = defaultdict(list)

        self._current_date: Optional[date] = None
        self._total_ticks: int = 0
        self._eod_snapshots: List[RDBSnapshot] = []

    # --- Subscriber interface (upd pattern) ---

    def on_tick(self, tick: FXTick) -> None:
        """Called by tick-plant when a new tick arrives. KDB+ parallel: `.u.upd[`quote; ...]`"""
        if self._current_date is None:
            self._current_date = tick.timestamp.date()

        self._quotes[tick.pair].append(tick)
        self._total_ticks += 1

    def add_trade(self, pair: str, side: str, price: float, notional: float,
                  timestamp: datetime) -> None:
        """Record a trade event. KDB+ parallel: upd to `trade` table."""
        self._trades[pair].append({
            "timestamp": timestamp,
            "pair": pair,
            "side": side,
            "price": price,
            "notional": notional,
        })

    # --- Query interface ---

    def get_ticks(
        self,
        pair: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> List[FXTick]:
        """Return ticks for a pair, optionally filtered by time range.

        KDB+ parallel: `select from quote where sym=`EURUSD, time within (start;end)`
        """
        ticks = self._quotes.get(pair, [])
        if start is None and end is None:
            return list(ticks)
        result = []
        for t in ticks:
            if start and t.timestamp < start:
                continue
            if end and t.timestamp > end:
                continue
            result.append(t)
        return result

    def get_last_tick(self, pair: str) -> Optional[FXTick]:
        """Return the most recent tick for a pair.

        KDB+ parallel: `last select from quote where sym=`EURUSD`
        """
        ticks = self._quotes.get(pair, [])
        return ticks[-1] if ticks else None

    def get_mid_at(self, pair: str, at_time: datetime) -> Optional[float]:
        """Return the mid price at or just before a given timestamp.

        KDB+ parallel: `aj[\`time; ([] time: enlist at_time; sym: enlist \`EURUSD); quote]`
        (asof-join — the fundamental KDB+ time-series join operation)
        """
        ticks = self._quotes.get(pair, [])
        # Find last tick at or before at_time (asof pattern)
        result = None
        for t in ticks:
            if t.timestamp <= at_time:
                result = t.mid
            else:
                break
        return result

    def get_ohlcv(self, pair: str, bar_minutes: int = 5) -> List[OHLCVBar]:
        """Compute OHLCV bars using xbar-style time bucketing.

        KDB+ parallel:
        `select open:first mid, high:max mid, low:min mid, close:last mid,
         volume:sum volume, vwap:volume wavg mid
         by xbar[bar_minutes*60*1000000000; time], sym
         from quote where sym=pair`
        """
        ticks = self._quotes.get(pair, [])
        if not ticks:
            return []

        bar_delta = timedelta(minutes=bar_minutes)
        bars: Dict[datetime, dict] = {}

        for tick in ticks:
            # Floor timestamp to bar boundary (xbar equivalent)
            ts = tick.timestamp
            minutes_since_midnight = ts.hour * 60 + ts.minute
            bar_minute = (minutes_since_midnight // bar_minutes) * bar_minutes
            bar_start = ts.replace(hour=bar_minute // 60, minute=bar_minute % 60,
                                    second=0, microsecond=0)

            if bar_start not in bars:
                bars[bar_start] = {
                    "open": tick.mid,
                    "high": tick.mid,
                    "low": tick.mid,
                    "close": tick.mid,
                    "volume": tick.volume,
                    "ticks": [tick],
                }
            else:
                b = bars[bar_start]
                b["high"] = max(b["high"], tick.mid)
                b["low"] = min(b["low"], tick.mid)
                b["close"] = tick.mid
                b["volume"] += tick.volume
                b["ticks"].append(tick)

        result = []
        for bar_start, b in sorted(bars.items()):
            # Compute VWAP (volume-weighted average price)
            ticks_in_bar = b["ticks"]
            total_vol = sum(t.volume for t in ticks_in_bar)
            if total_vol > 0:
                vwap = sum(t.mid * t.volume for t in ticks_in_bar) / total_vol
            else:
                vwap = sum(t.mid for t in ticks_in_bar) / len(ticks_in_bar)

            result.append(OHLCVBar(
                pair=pair,
                bar_start=bar_start,
                bar_end=bar_start + bar_delta,
                open=b["open"],
                high=b["high"],
                low=b["low"],
                close=b["close"],
                vwap=round(vwap, 6),
                volume=b["volume"],
                tick_count=len(ticks_in_bar),
            ))
        return result

    def get_vwap(self, pair: str, start: Optional[datetime] = None,
                 end: Optional[datetime] = None) -> Optional[float]:
        """Compute VWAP for a pair over a time window.

        KDB+ parallel: `select vwap: volume wavg mid from quote where sym=pair`
        """
        ticks = self.get_ticks(pair, start=start, end=end)
        if not ticks:
            return None
        total_vol = sum(t.volume for t in ticks)
        if total_vol == 0:
            return sum(t.mid for t in ticks) / len(ticks)
        return sum(t.mid * t.volume for t in ticks) / total_vol

    def get_spread_stats(self, pair: str) -> dict:
        """Return spread statistics for a pair.

        KDB+ parallel: `select avg spread, min spread, max spread from quote where sym=pair`
        """
        ticks = self._quotes.get(pair, [])
        if not ticks:
            return {"pair": pair, "avg_spread_bps": None, "min_spread_bps": None,
                    "max_spread_bps": None, "tick_count": 0}
        spreads = [t.spread_bps for t in ticks]
        return {
            "pair": pair,
            "avg_spread_bps": round(sum(spreads) / len(spreads), 4),
            "min_spread_bps": round(min(spreads), 4),
            "max_spread_bps": round(max(spreads), 4),
            "tick_count": len(ticks),
        }

    # --- Properties ---

    @property
    def pairs(self) -> List[str]:
        """All currency pairs currently in the RDB."""
        return list(self._quotes.keys())

    @property
    def total_ticks(self) -> int:
        return self._total_ticks

    @property
    def current_date(self) -> Optional[date]:
        return self._current_date

    def tick_count(self, pair: str) -> int:
        """Tick count for a specific pair."""
        return len(self._quotes.get(pair, []))

    # --- EOD mechanics ---

    def end_of_day_save(self) -> RDBSnapshot:
        """Create an EOD snapshot for persistence to HDB.

        KDB+ parallel: the RDB's EOD save sequence:
        1. Flush intraday data to HDB partition (HDB.save_partition())
        2. Reset in-memory tables ready for next trading day
        KDB+: `.hdb.load[]; delete from `quote; delete from `trade`
        """
        snapshot = RDBSnapshot(
            snapshot_date=self._current_date or date.today(),
            ticks={pair: list(ticks) for pair, ticks in self._quotes.items()},
            tick_counts={pair: len(ticks) for pair, ticks in self._quotes.items()},
            total_ticks=self._total_ticks,
        )
        self._eod_snapshots.append(snapshot)

        # Reset for next trading day
        self._quotes = defaultdict(list)
        self._trades = defaultdict(list)
        self._current_date = None
        self._total_ticks = 0

        return snapshot

    @property
    def eod_snapshot_count(self) -> int:
        return len(self._eod_snapshots)
