"""
Tests for rdb.py — Real-Time Database (RDB) simulation.

Covers: tick accumulation, temporal queries, OHLCV xbar aggregation,
asof-join mid lookup, VWAP computation, spread stats, EOD save mechanics.
"""

import pytest
from datetime import datetime, timedelta, timezone, date
from collections import defaultdict

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tick_plant import FXTick
from rdb import RDB, OHLCVBar


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tick(pair="EURUSD", bid=1.0840, ask=1.0842, volume=1_000_000,
              timestamp=None):
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    mid = (bid + ask) / 2.0
    return FXTick(
        timestamp=timestamp,
        pair=pair,
        bid=bid,
        ask=ask,
        mid=mid,
        volume=volume,
        source="ECN",
    )


def make_ticks_sequence(pair, count=10, start_price=1.0840, price_step=0.0001,
                         base_time=None):
    """Make a time-ordered sequence of ticks."""
    if base_time is None:
        base_time = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
    ticks = []
    for i in range(count):
        bid = start_price + i * price_step
        ask = bid + 0.0002
        ts = base_time + timedelta(seconds=i * 30)
        ticks.append(make_tick(pair=pair, bid=bid, ask=ask, timestamp=ts, volume=1_000_000))
    return ticks


@pytest.fixture
def rdb():
    return RDB()


@pytest.fixture
def rdb_with_data():
    r = RDB()
    base_time = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
    ticks = make_ticks_sequence("EURUSD", count=20, base_time=base_time)
    for t in ticks:
        r.on_tick(t)
    return r, ticks


# ---------------------------------------------------------------------------
# Accumulation tests
# ---------------------------------------------------------------------------

class TestRDBAccumulation:

    def test_empty_rdb(self, rdb):
        assert rdb.total_ticks == 0
        assert rdb.pairs == []

    def test_on_tick_accumulates(self, rdb):
        tick = make_tick("EURUSD")
        rdb.on_tick(tick)
        assert rdb.total_ticks == 1
        assert "EURUSD" in rdb.pairs

    def test_multiple_pairs(self, rdb):
        rdb.on_tick(make_tick("EURUSD"))
        rdb.on_tick(make_tick("GBPUSD"))
        rdb.on_tick(make_tick("USDJPY"))
        assert len(rdb.pairs) == 3

    def test_tick_count_per_pair(self, rdb):
        for _ in range(5):
            rdb.on_tick(make_tick("EURUSD"))
        for _ in range(3):
            rdb.on_tick(make_tick("GBPUSD"))
        assert rdb.tick_count("EURUSD") == 5
        assert rdb.tick_count("GBPUSD") == 3

    def test_current_date_set(self, rdb):
        ts = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        rdb.on_tick(make_tick(timestamp=ts))
        assert rdb.current_date == date(2024, 1, 15)

    def test_add_trade(self, rdb):
        rdb.add_trade("EURUSD", "buy", 1.0841, 5_000_000,
                      datetime.now(timezone.utc))
        # No assertion error means it worked


# ---------------------------------------------------------------------------
# Query tests
# ---------------------------------------------------------------------------

class TestRDBQuery:

    def test_get_ticks_no_filter(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        result = rdb.get_ticks("EURUSD")
        assert len(result) == 20

    def test_get_ticks_empty_pair(self, rdb):
        result = rdb.get_ticks("AUDCAD")
        assert result == []

    def test_get_ticks_time_filter(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        # Filter to first 5 ticks
        start = ticks[0].timestamp
        end = ticks[4].timestamp
        result = rdb.get_ticks("EURUSD", start=start, end=end)
        assert len(result) == 5

    def test_get_ticks_start_filter_only(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        mid_time = ticks[10].timestamp
        result = rdb.get_ticks("EURUSD", start=mid_time)
        assert len(result) == 10  # ticks[10] through ticks[19]

    def test_get_last_tick(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        last = rdb.get_last_tick("EURUSD")
        assert last == ticks[-1]

    def test_get_last_tick_empty(self, rdb):
        assert rdb.get_last_tick("EURUSD") is None

    def test_get_mid_at_exact_time(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        mid = rdb.get_mid_at("EURUSD", ticks[0].timestamp)
        assert abs(mid - ticks[0].mid) < 1e-9

    def test_get_mid_at_between_ticks(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        # Between tick[5] and tick[6] — should return tick[5].mid (asof)
        between_time = ticks[5].timestamp + timedelta(seconds=5)
        mid = rdb.get_mid_at("EURUSD", between_time)
        assert mid is not None
        assert abs(mid - ticks[5].mid) < 1e-9

    def test_get_mid_at_before_all_ticks(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        before_time = ticks[0].timestamp - timedelta(seconds=60)
        mid = rdb.get_mid_at("EURUSD", before_time)
        assert mid is None

    def test_get_mid_at_unknown_pair(self, rdb):
        mid = rdb.get_mid_at("AUDCAD", datetime.now(timezone.utc))
        assert mid is None


# ---------------------------------------------------------------------------
# OHLCV xbar aggregation tests
# ---------------------------------------------------------------------------

class TestRDBOHLCV:

    def test_ohlcv_empty(self, rdb):
        result = rdb.get_ohlcv("EURUSD", bar_minutes=5)
        assert result == []

    def test_ohlcv_single_bar(self, rdb):
        # All ticks within the same 5-min bar
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        for i in range(5):
            ts = base + timedelta(seconds=30 * i)
            rdb.on_tick(make_tick("EURUSD", bid=1.0840 + i * 0.0001,
                                   ask=1.0842 + i * 0.0001, timestamp=ts))
        bars = rdb.get_ohlcv("EURUSD", bar_minutes=5)
        assert len(bars) == 1
        bar = bars[0]
        assert bar.tick_count == 5
        assert bar.pair == "EURUSD"

    def test_ohlcv_open_is_first(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        ticks = make_ticks_sequence("EURUSD", count=6, base_time=base)
        for t in ticks:
            rdb.on_tick(t)
        bars = rdb.get_ohlcv("EURUSD", bar_minutes=60)
        assert len(bars) >= 1
        bar = bars[0]
        assert abs(bar.open - ticks[0].mid) < 1e-9

    def test_ohlcv_close_is_last(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        ticks = make_ticks_sequence("EURUSD", count=6, base_time=base)
        for t in ticks:
            rdb.on_tick(t)
        bars = rdb.get_ohlcv("EURUSD", bar_minutes=60)
        bar = bars[0]
        # Last tick in the bar
        assert abs(bar.close - ticks[-1].mid) < 1e-9

    def test_ohlcv_high_max(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        ticks = make_ticks_sequence("EURUSD", count=6, base_time=base)
        for t in ticks:
            rdb.on_tick(t)
        bars = rdb.get_ohlcv("EURUSD", bar_minutes=60)
        bar = bars[0]
        all_mids = [t.mid for t in ticks]
        assert abs(bar.high - max(all_mids)) < 1e-9

    def test_ohlcv_low_min(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        ticks = make_ticks_sequence("EURUSD", count=6, base_time=base)
        for t in ticks:
            rdb.on_tick(t)
        bars = rdb.get_ohlcv("EURUSD", bar_minutes=60)
        bar = bars[0]
        all_mids = [t.mid for t in ticks]
        assert abs(bar.low - min(all_mids)) < 1e-9

    def test_ohlcv_multiple_bars(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        # Spread across 3 hours
        for i in range(6):
            ts = base + timedelta(hours=i)
            rdb.on_tick(make_tick("EURUSD", timestamp=ts))
        bars = rdb.get_ohlcv("EURUSD", bar_minutes=60)
        assert len(bars) == 6

    def test_ohlcv_vwap_computed(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        for i in range(3):
            rdb.on_tick(make_tick("EURUSD", bid=1.0840, ask=1.0842,
                                   volume=1_000_000, timestamp=base + timedelta(seconds=i)))
        bars = rdb.get_ohlcv("EURUSD", bar_minutes=5)
        assert bars[0].vwap > 0


# ---------------------------------------------------------------------------
# VWAP and spread tests
# ---------------------------------------------------------------------------

class TestRDBAnalytics:

    def test_get_vwap(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        for i in range(5):
            rdb.on_tick(make_tick("EURUSD", bid=1.0840, ask=1.0842,
                                   volume=1_000_000,
                                   timestamp=base + timedelta(seconds=i)))
        vwap = rdb.get_vwap("EURUSD")
        assert vwap is not None
        assert abs(vwap - 1.0841) < 0.001

    def test_get_vwap_empty(self, rdb):
        assert rdb.get_vwap("EURUSD") is None

    def test_spread_stats(self, rdb):
        base = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        for i in range(5):
            rdb.on_tick(make_tick("EURUSD", bid=1.0840, ask=1.0842,
                                   timestamp=base + timedelta(seconds=i)))
        stats = rdb.get_spread_stats("EURUSD")
        assert stats["tick_count"] == 5
        assert stats["avg_spread_bps"] is not None
        assert stats["min_spread_bps"] is not None
        assert stats["max_spread_bps"] is not None

    def test_spread_stats_empty(self, rdb):
        stats = rdb.get_spread_stats("EURUSD")
        assert stats["tick_count"] == 0
        assert stats["avg_spread_bps"] is None


# ---------------------------------------------------------------------------
# EOD save mechanics tests
# ---------------------------------------------------------------------------

class TestRDBEOD:

    def test_eod_save_creates_snapshot(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        snapshot = rdb.end_of_day_save()
        assert snapshot is not None
        assert snapshot.total_ticks == 20
        assert "EURUSD" in snapshot.ticks

    def test_eod_save_resets_rdb(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        rdb.end_of_day_save()
        assert rdb.total_ticks == 0
        assert rdb.pairs == []
        assert rdb.current_date is None

    def test_eod_snapshot_count(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        rdb.end_of_day_save()
        assert rdb.eod_snapshot_count == 1

    def test_eod_snapshot_date(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        snap = rdb.end_of_day_save()
        assert snap.snapshot_date == date(2024, 1, 15)

    def test_eod_snapshot_preserves_tick_counts(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        snap = rdb.end_of_day_save()
        assert snap.tick_counts.get("EURUSD") == 20

    def test_new_ticks_after_eod(self, rdb_with_data):
        rdb, ticks = rdb_with_data
        rdb.end_of_day_save()
        # Add new day's ticks
        new_ts = datetime(2024, 1, 16, 9, 0, 0, tzinfo=timezone.utc)
        rdb.on_tick(make_tick("GBPUSD", timestamp=new_ts))
        assert rdb.total_ticks == 1
        assert rdb.current_date == date(2024, 1, 16)
