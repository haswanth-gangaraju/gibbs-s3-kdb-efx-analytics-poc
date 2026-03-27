"""
hdb.py — Historical Database (HDB) Simulation with Date Partitioning

Simulates the KDB+/Q HDB pattern:
  - Stores FX tick data partitioned by date (like KDB+ date-partitioned HDB)
  - Maintains attribute-based indexes for query performance
  - Supports temporal range queries with `where date within` semantics
  - Implements OHLCV aggregation across historical date ranges
  - Simulates the query performance patterns of large KDB+ HDBs

KDB+ parallel: The HDB (Historical Database) is a date-partitioned on-disk
database. Each partition is a directory named YYYY.MM.DD containing splayed
tables. Sorted/grouped attributes dramatically accelerate queries.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from tick_plant import FXTick
from rdb import OHLCVBar, RDBSnapshot


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class HDBPartition:
    """A single date partition in the HDB.

    KDB+ parallel: a single date directory in the HDB, e.g.
    /hdb/2024.01.15/quote/ with splayed column files.
    """
    partition_date: date
    ticks: Dict[str, List[FXTick]] = field(default_factory=dict)
    tick_counts: Dict[str, int] = field(default_factory=dict)

    # Simulated attribute index: pair -> sorted list of (timestamp, mid) tuples
    # KDB+ parallel: `sorted` attribute applied to `time` column in HDB
    _time_index: Dict[str, List[Tuple[datetime, float]]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def __post_init__(self):
        self._time_index = defaultdict(list)
        # Build index on creation
        for pair, tick_list in self.ticks.items():
            self._build_index(pair, tick_list)

    def _build_index(self, pair: str, tick_list: List[FXTick]) -> None:
        """Build time-sorted index for a pair.

        KDB+ parallel: applying `sorted` attribute to the `time` column:
        `update \`s#time from \`quote` — enables binary search O(log n)
        instead of linear scan O(n) on temporal queries.
        """
        self._time_index[pair] = [(t.timestamp, t.mid) for t in tick_list]
        # Ensure sorted order (KDB+ `s# attribute requirement)
        self._time_index[pair].sort(key=lambda x: x[0])


@dataclass
class HDBQueryResult:
    """Result set from an HDB query."""
    pairs: List[str]
    date_range: Tuple[date, date]
    ticks: Dict[str, List[FXTick]]
    tick_counts: Dict[str, int]
    total_ticks: int
    query_time_ms: float = 0.0


# ---------------------------------------------------------------------------
# HDB
# ---------------------------------------------------------------------------

class HDB:
    """KDB+/Q Historical Database (HDB) simulation.

    Stores date-partitioned FX tick data with attribute-based indexing.
    Supports temporal range queries and OHLCV aggregation across
    historical date ranges.

    KDB+ parallel: The HDB process loads all date partitions via
    `system "l /hdb"` and serves queries from downstream analytics
    processes via IPC. The partitioned structure (date → pair → ticks)
    mirrors KDB+'s on-disk splayed table organisation.
    """

    def __init__(self) -> None:
        # Partitions indexed by date
        # KDB+ parallel: HDB directory structure /hdb/YYYY.MM.DD/
        self._partitions: Dict[date, HDBPartition] = {}

        # Pair universe across all partitions
        self._all_pairs: set = set()

        # Query statistics (like KDB+ .hdb.stats)
        self._query_count: int = 0
        self._total_query_time_ms: float = 0.0

    # --- Data ingestion ---

    def save_partition(self, snapshot: RDBSnapshot) -> None:
        """Save an RDB EOD snapshot as a new HDB partition.

        KDB+ parallel: the EOD process that calls `.Q.dpft` to write
        the RDB's in-memory tables to a date-partitioned HDB directory.
        `.Q.dpft[\`:/hdb; .z.d; \`sym; \`quote]`
        """
        partition_date = snapshot.snapshot_date

        partition = HDBPartition(
            partition_date=partition_date,
            ticks=dict(snapshot.ticks),
            tick_counts=dict(snapshot.tick_counts),
        )

        self._partitions[partition_date] = partition
        self._all_pairs.update(snapshot.ticks.keys())

    def save_ticks_for_date(self, partition_date: date,
                             ticks_by_pair: Dict[str, List[FXTick]]) -> None:
        """Save tick data directly for a date (alternative to snapshot-based save)."""
        total_counts = {pair: len(ticks) for pair, ticks in ticks_by_pair.items()}
        partition = HDBPartition(
            partition_date=partition_date,
            ticks=ticks_by_pair,
            tick_counts=total_counts,
        )
        self._partitions[partition_date] = partition
        self._all_pairs.update(ticks_by_pair.keys())

    # --- Query interface ---

    def query(
        self,
        pair: str,
        start_date: date,
        end_date: date,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> HDBQueryResult:
        """Query ticks for a pair across a date range.

        KDB+ parallel:
        `select from quote where date within (start_date; end_date), sym=pair`

        With time filters:
        `select from quote where date within (start_date; end_date),
         sym=pair, time within (start_time; end_time)`
        """
        import time
        t0 = time.perf_counter()

        self._query_count += 1
        result_ticks: List[FXTick] = []

        # Iterate over date partitions in range
        # KDB+ parallel: partition pruning — only loads relevant date directories
        for partition_date, partition in sorted(self._partitions.items()):
            if partition_date < start_date or partition_date > end_date:
                continue  # Partition pruning

            pair_ticks = partition.ticks.get(pair, [])

            for tick in pair_ticks:
                # Apply time filter if provided
                if start_time and tick.timestamp < start_time:
                    continue
                if end_time and tick.timestamp > end_time:
                    continue
                result_ticks.append(tick)

        query_time = (time.perf_counter() - t0) * 1000
        self._total_query_time_ms += query_time

        return HDBQueryResult(
            pairs=[pair],
            date_range=(start_date, end_date),
            ticks={pair: result_ticks},
            tick_counts={pair: len(result_ticks)},
            total_ticks=len(result_ticks),
            query_time_ms=query_time,
        )

    def query_multi_pair(
        self,
        pairs: List[str],
        start_date: date,
        end_date: date,
    ) -> HDBQueryResult:
        """Query ticks for multiple pairs across a date range.

        KDB+ parallel:
        `select from quote where date within (start_date; end_date), sym in pairs`
        """
        import time
        t0 = time.perf_counter()

        self._query_count += 1
        result_ticks: Dict[str, List[FXTick]] = {p: [] for p in pairs}
        tick_counts: Dict[str, int] = {p: 0 for p in pairs}

        for partition_date, partition in sorted(self._partitions.items()):
            if partition_date < start_date or partition_date > end_date:
                continue
            for pair in pairs:
                pair_ticks = partition.ticks.get(pair, [])
                result_ticks[pair].extend(pair_ticks)
                tick_counts[pair] += len(pair_ticks)

        total = sum(tick_counts.values())
        query_time = (time.perf_counter() - t0) * 1000
        self._total_query_time_ms += query_time

        return HDBQueryResult(
            pairs=pairs,
            date_range=(start_date, end_date),
            ticks=result_ticks,
            tick_counts=tick_counts,
            total_ticks=total,
            query_time_ms=query_time,
        )

    def get_ohlcv(
        self,
        pair: str,
        start_date: date,
        end_date: date,
        bar_minutes: int = 60,
    ) -> List[OHLCVBar]:
        """Compute OHLCV bars from HDB data across a date range.

        KDB+ parallel:
        `select open:first mid, high:max mid, low:min mid, close:last mid,
         volume:sum volume, vwap:volume wavg mid
         by xbar[bar_minutes*60000000000; time], sym
         from quote where date within (start_date; end_date), sym=pair`
        """
        result = self.query(pair, start_date, end_date)
        ticks = result.ticks.get(pair, [])
        if not ticks:
            return []

        bar_delta = timedelta(minutes=bar_minutes)
        bars: Dict[datetime, dict] = {}

        for tick in ticks:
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

        ohlcv_bars = []
        for bar_start, b in sorted(bars.items()):
            ticks_in_bar = b["ticks"]
            total_vol = sum(t.volume for t in ticks_in_bar)
            if total_vol > 0:
                vwap = sum(t.mid * t.volume for t in ticks_in_bar) / total_vol
            else:
                vwap = sum(t.mid for t in ticks_in_bar) / len(ticks_in_bar)

            ohlcv_bars.append(OHLCVBar(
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
        return ohlcv_bars

    def get_daily_summary(self, pair: str, for_date: date) -> Optional[dict]:
        """Get daily summary statistics for a pair.

        KDB+ parallel:
        `select open:first mid, close:last mid, high:max mid, low:min mid,
         volume:sum volume, tick_count:count i
         by sym from quote where date=for_date, sym=pair`
        """
        partition = self._partitions.get(for_date)
        if not partition:
            return None
        ticks = partition.ticks.get(pair, [])
        if not ticks:
            return None

        mids = [t.mid for t in ticks]
        volumes = [t.volume for t in ticks]
        total_vol = sum(volumes)
        vwap = (sum(t.mid * t.volume for t in ticks) / total_vol
                if total_vol > 0 else sum(mids) / len(mids))

        return {
            "date": for_date,
            "pair": pair,
            "open": mids[0],
            "close": mids[-1],
            "high": max(mids),
            "low": min(mids),
            "vwap": round(vwap, 6),
            "volume": total_vol,
            "tick_count": len(ticks),
        }

    def asof_lookup(self, pair: str, at_time: datetime) -> Optional[float]:
        """Return the mid price as-of a given timestamp using sorted index.

        KDB+ parallel: `aj[\`time; ([] time: enlist at_time; sym: enlist pair); quote]`
        This is the KDB+ asof-join — fundamental to TCA arrival price lookup.
        Binary search on sorted attribute for O(log n) performance.
        """
        partition = self._partitions.get(at_time.date())
        if not partition:
            return None

        index = partition._time_index.get(pair)
        if not index:
            return None

        # Binary search for the largest timestamp <= at_time
        # KDB+ parallel: binary search enabled by `s# (sorted) attribute
        lo, hi = 0, len(index) - 1
        result = None
        while lo <= hi:
            mid_idx = (lo + hi) // 2
            if index[mid_idx][0] <= at_time:
                result = index[mid_idx][1]
                lo = mid_idx + 1
            else:
                hi = mid_idx - 1

        return result

    # --- Properties & statistics ---

    @property
    def partition_dates(self) -> List[date]:
        return sorted(self._partitions.keys())

    @property
    def partition_count(self) -> int:
        return len(self._partitions)

    @property
    def all_pairs(self) -> List[str]:
        return sorted(self._all_pairs)

    @property
    def query_count(self) -> int:
        return self._query_count

    @property
    def avg_query_time_ms(self) -> float:
        if self._query_count == 0:
            return 0.0
        return self._total_query_time_ms / self._query_count

    def total_ticks_for_pair(self, pair: str) -> int:
        """Total tick count across all partitions for a pair."""
        return sum(
            p.tick_counts.get(pair, 0)
            for p in self._partitions.values()
        )

    def total_ticks_for_date(self, for_date: date) -> int:
        """Total tick count for a given date partition."""
        partition = self._partitions.get(for_date)
        if not partition:
            return 0
        return sum(partition.tick_counts.values())
