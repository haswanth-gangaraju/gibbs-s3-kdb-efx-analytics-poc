"""
Tests for hdb.py — Historical Database (HDB) simulation.

Covers: partition saving, temporal range queries, multi-pair queries,
OHLCV aggregation, asof binary-search lookup, daily summaries,
query statistics, partition management.
"""

import pytest
from datetime import datetime, timedelta, timezone, date
from collections import defaultdict

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tick_plant import FXTick
from rdb import RDB, RDBSnapshot
from hdb import HDB, HDBPartition, HDBQueryResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tick(pair="EURUSD", bid=1.0840, ask=1.0842, volume=1_000_000, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    mid = (bid + ask) / 2.0
    return FXTick(timestamp=timestamp, pair=pair, bid=bid, ask=ask, mid=mid,
                  volume=volume, source="ECN")


def make_ticks_for_date(pair, for_date, count=10, start_price=1.0840):
    ticks = []
    for i in range(count):
        bid = start_price + i * 0.0001
        ask = bid + 0.0002
        ts = datetime(for_date.year, for_date.month, for_date.day,
                      9, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=i * 10)
        ticks.append(make_tick(pair=pair, bid=bid, ask=ask, timestamp=ts, volume=1_000_000))
    return ticks


def make_snapshot(for_date, pair="EURUSD", count=10):
    ticks = make_ticks_for_date(pair, for_date, count=count)
    return RDBSnapshot(
        snapshot_date=for_date,
        ticks={pair: ticks},
        tick_counts={pair: count},
        total_ticks=count,
    )


@pytest.fixture
def hdb():
    return HDB()


@pytest.fixture
def hdb_with_data():
    h = HDB()
    d1 = date(2024, 1, 15)
    d2 = date(2024, 1, 16)
    d3 = date(2024, 1, 17)
    h.save_partition(make_snapshot(d1, "EURUSD", 10))
    h.save_partition(make_snapshot(d2, "EURUSD", 15))
    h.save_partition(make_snapshot(d3, "EURUSD", 12))
    return h


# ---------------------------------------------------------------------------
# Partition saving tests
# ---------------------------------------------------------------------------

class TestHDBPartitionSaving:

    def test_empty_hdb(self, hdb):
        assert hdb.partition_count == 0
        assert hdb.all_pairs == []

    def test_save_partition_from_snapshot(self, hdb):
        snap = make_snapshot(date(2024, 1, 15))
        hdb.save_partition(snap)
        assert hdb.partition_count == 1

    def test_save_partition_updates_pair_universe(self, hdb):
        hdb.save_partition(make_snapshot(date(2024, 1, 15), "EURUSD"))
        assert "EURUSD" in hdb.all_pairs

    def test_save_multiple_partitions(self, hdb):
        for d in [date(2024, 1, 15), date(2024, 1, 16), date(2024, 1, 17)]:
            hdb.save_partition(make_snapshot(d))
        assert hdb.partition_count == 3

    def test_partition_dates_sorted(self, hdb_with_data):
        dates = hdb_with_data.partition_dates
        assert dates == sorted(dates)

    def test_save_ticks_directly(self, hdb):
        d = date(2024, 1, 15)
        ticks = make_ticks_for_date("GBPUSD", d, count=8)
        hdb.save_ticks_for_date(d, {"GBPUSD": ticks})
        assert hdb.partition_count == 1
        assert "GBPUSD" in hdb.all_pairs

    def test_total_ticks_for_pair(self, hdb_with_data):
        # 10 + 15 + 12 = 37 ticks for EURUSD
        total = hdb_with_data.total_ticks_for_pair("EURUSD")
        assert total == 37

    def test_total_ticks_for_date(self, hdb_with_data):
        assert hdb_with_data.total_ticks_for_date(date(2024, 1, 15)) == 10
        assert hdb_with_data.total_ticks_for_date(date(2024, 1, 16)) == 15
        assert hdb_with_data.total_ticks_for_date(date(2024, 1, 17)) == 12

    def test_total_ticks_nonexistent_date(self, hdb_with_data):
        assert hdb_with_data.total_ticks_for_date(date(2024, 1, 18)) == 0


# ---------------------------------------------------------------------------
# Query tests
# ---------------------------------------------------------------------------

class TestHDBQuery:

    def test_query_single_date(self, hdb_with_data):
        result = hdb_with_data.query("EURUSD", date(2024, 1, 15), date(2024, 1, 15))
        assert result.total_ticks == 10

    def test_query_date_range(self, hdb_with_data):
        result = hdb_with_data.query("EURUSD", date(2024, 1, 15), date(2024, 1, 16))
        assert result.total_ticks == 25  # 10 + 15

    def test_query_full_range(self, hdb_with_data):
        result = hdb_with_data.query("EURUSD", date(2024, 1, 15), date(2024, 1, 17))
        assert result.total_ticks == 37

    def test_query_outside_range(self, hdb_with_data):
        result = hdb_with_data.query("EURUSD", date(2024, 1, 20), date(2024, 1, 25))
        assert result.total_ticks == 0

    def test_query_unknown_pair(self, hdb_with_data):
        result = hdb_with_data.query("AUDCAD", date(2024, 1, 15), date(2024, 1, 17))
        assert result.total_ticks == 0

    def test_query_returns_hdb_query_result(self, hdb_with_data):
        result = hdb_with_data.query("EURUSD", date(2024, 1, 15), date(2024, 1, 15))
        assert isinstance(result, HDBQueryResult)

    def test_query_increments_counter(self, hdb_with_data):
        before = hdb_with_data.query_count
        hdb_with_data.query("EURUSD", date(2024, 1, 15), date(2024, 1, 15))
        assert hdb_with_data.query_count == before + 1

    def test_query_time_tracked(self, hdb_with_data):
        result = hdb_with_data.query("EURUSD", date(2024, 1, 15), date(2024, 1, 15))
        assert result.query_time_ms >= 0


# ---------------------------------------------------------------------------
# Multi-pair query tests
# ---------------------------------------------------------------------------

class TestHDBMultiPair:

    def test_multi_pair_query(self, hdb):
        d = date(2024, 1, 15)
        eur_ticks = make_ticks_for_date("EURUSD", d, count=5)
        gbp_ticks = make_ticks_for_date("GBPUSD", d, count=7)
        hdb.save_ticks_for_date(d, {"EURUSD": eur_ticks, "GBPUSD": gbp_ticks})

        result = hdb.query_multi_pair(["EURUSD", "GBPUSD"], d, d)
        assert result.tick_counts["EURUSD"] == 5
        assert result.tick_counts["GBPUSD"] == 7
        assert result.total_ticks == 12

    def test_multi_pair_missing_pair(self, hdb_with_data):
        result = hdb_with_data.query_multi_pair(
            ["EURUSD", "AUDCAD"], date(2024, 1, 15), date(2024, 1, 17)
        )
        assert result.tick_counts["EURUSD"] == 37
        assert result.tick_counts["AUDCAD"] == 0


# ---------------------------------------------------------------------------
# OHLCV tests
# ---------------------------------------------------------------------------

class TestHDBOHLCV:

    def test_ohlcv_empty(self, hdb):
        result = hdb.get_ohlcv("EURUSD", date(2024, 1, 15), date(2024, 1, 15))
        assert result == []

    def test_ohlcv_returns_bars(self, hdb_with_data):
        bars = hdb_with_data.get_ohlcv("EURUSD", date(2024, 1, 15), date(2024, 1, 17),
                                        bar_minutes=60)
        assert len(bars) > 0

    def test_ohlcv_high_gte_open(self, hdb_with_data):
        bars = hdb_with_data.get_ohlcv("EURUSD", date(2024, 1, 15), date(2024, 1, 15),
                                        bar_minutes=60)
        for bar in bars:
            assert bar.high >= bar.open

    def test_ohlcv_low_lte_open(self, hdb_with_data):
        bars = hdb_with_data.get_ohlcv("EURUSD", date(2024, 1, 15), date(2024, 1, 15),
                                        bar_minutes=60)
        for bar in bars:
            assert bar.low <= bar.open

    def test_ohlcv_vwap_positive(self, hdb_with_data):
        bars = hdb_with_data.get_ohlcv("EURUSD", date(2024, 1, 15), date(2024, 1, 15),
                                        bar_minutes=60)
        for bar in bars:
            assert bar.vwap > 0


# ---------------------------------------------------------------------------
# Asof lookup tests
# ---------------------------------------------------------------------------

class TestHDBAsof:

    def test_asof_lookup_exact(self, hdb):
        d = date(2024, 1, 15)
        ts = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        tick = make_tick("EURUSD", bid=1.0840, ask=1.0842, timestamp=ts)
        hdb.save_ticks_for_date(d, {"EURUSD": [tick]})
        result = hdb.asof_lookup("EURUSD", ts)
        assert abs(result - 1.0841) < 1e-6

    def test_asof_lookup_between(self, hdb):
        d = date(2024, 1, 15)
        t1 = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        t2 = datetime(2024, 1, 15, 9, 1, 0, tzinfo=timezone.utc)
        tick1 = make_tick("EURUSD", bid=1.0840, ask=1.0842, timestamp=t1)
        tick2 = make_tick("EURUSD", bid=1.0850, ask=1.0852, timestamp=t2)
        hdb.save_ticks_for_date(d, {"EURUSD": [tick1, tick2]})

        # Query at 9:00:30 — should return tick1's mid (asof)
        lookup_time = datetime(2024, 1, 15, 9, 0, 30, tzinfo=timezone.utc)
        result = hdb.asof_lookup("EURUSD", lookup_time)
        assert abs(result - tick1.mid) < 1e-9

    def test_asof_lookup_no_partition(self, hdb):
        ts = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        result = hdb.asof_lookup("EURUSD", ts)
        assert result is None

    def test_asof_lookup_unknown_pair(self, hdb_with_data):
        ts = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
        result = hdb_with_data.asof_lookup("AUDCAD", ts)
        assert result is None


# ---------------------------------------------------------------------------
# Daily summary tests
# ---------------------------------------------------------------------------

class TestHDBDailySummary:

    def test_daily_summary(self, hdb_with_data):
        summary = hdb_with_data.get_daily_summary("EURUSD", date(2024, 1, 15))
        assert summary is not None
        assert summary["pair"] == "EURUSD"
        assert summary["tick_count"] == 10
        assert summary["high"] >= summary["low"]
        assert summary["open"] > 0
        assert summary["close"] > 0

    def test_daily_summary_missing_date(self, hdb_with_data):
        summary = hdb_with_data.get_daily_summary("EURUSD", date(2024, 1, 18))
        assert summary is None

    def test_daily_summary_missing_pair(self, hdb_with_data):
        summary = hdb_with_data.get_daily_summary("AUDCAD", date(2024, 1, 15))
        assert summary is None
