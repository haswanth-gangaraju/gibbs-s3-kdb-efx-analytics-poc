"""
Tests for tca_engine.py — TCA & eFX Analytics Engine.

Covers: TradeOrder validation, arrival slippage, spread cost, VWAP deviation,
implementation shortfall, quality scoring, report generation, edge cases.
"""

import pytest
from datetime import datetime, timedelta, timezone, date

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tick_plant import FXTick
from rdb import RDB
from hdb import HDB
from tca_engine import TCAEngine, TradeOrder, TCAResult, TCAReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tick(pair="EURUSD", bid=1.0840, ask=1.0842, volume=1_000_000, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    mid = (bid + ask) / 2.0
    return FXTick(timestamp=timestamp, pair=pair, bid=bid, ask=ask, mid=mid,
                  volume=volume, source="ECN")


def make_order(pair="EURUSD", side="buy", notional=5_000_000,
               exec_price=1.0841, arrival_offset_s=0, exec_offset_s=1):
    base_time = datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    return TradeOrder(
        order_id="ORD001",
        pair=pair,
        side=side,
        notional=notional,
        arrival_time=base_time + timedelta(seconds=arrival_offset_s),
        execution_price=exec_price,
        execution_time=base_time + timedelta(seconds=exec_offset_s),
    )


@pytest.fixture
def rdb_with_quotes():
    """RDB with EURUSD quotes around 10:00 UTC."""
    rdb = RDB()
    base = datetime(2024, 1, 15, 9, 55, 0, tzinfo=timezone.utc)
    for i in range(20):
        ts = base + timedelta(seconds=i * 30)
        rdb.on_tick(make_tick("EURUSD", bid=1.0839, ask=1.0841, timestamp=ts, volume=2_000_000))
    return rdb


@pytest.fixture
def tca_engine(rdb_with_quotes):
    return TCAEngine(rdb=rdb_with_quotes)


@pytest.fixture
def tca_no_data():
    return TCAEngine(rdb=None, hdb=None)


# ---------------------------------------------------------------------------
# TradeOrder validation tests
# ---------------------------------------------------------------------------

class TestTradeOrder:

    def test_valid_order(self):
        order = make_order()
        assert order.order_id == "ORD001"
        assert order.pair == "EURUSD"
        assert order.side == "buy"

    def test_invalid_side(self):
        with pytest.raises(ValueError, match="Invalid side"):
            TradeOrder(
                order_id="ORD001",
                pair="EURUSD",
                side="long",  # invalid
                notional=5_000_000,
                arrival_time=datetime.now(timezone.utc),
                execution_price=1.0841,
                execution_time=datetime.now(timezone.utc),
            )

    def test_negative_notional(self):
        with pytest.raises(ValueError, match="Notional must be positive"):
            TradeOrder(
                order_id="ORD001",
                pair="EURUSD",
                side="buy",
                notional=-1_000,
                arrival_time=datetime.now(timezone.utc),
                execution_price=1.0841,
                execution_time=datetime.now(timezone.utc),
            )

    def test_zero_exec_price(self):
        with pytest.raises(ValueError, match="Execution price must be positive"):
            TradeOrder(
                order_id="ORD001",
                pair="EURUSD",
                side="buy",
                notional=5_000_000,
                arrival_time=datetime.now(timezone.utc),
                execution_price=0.0,
                execution_time=datetime.now(timezone.utc),
            )

    def test_sell_side_valid(self):
        order = make_order(side="sell")
        assert order.side == "sell"


# ---------------------------------------------------------------------------
# TCA analysis tests
# ---------------------------------------------------------------------------

class TestTCAAnalysis:

    def test_analyse_order_returns_result(self, tca_engine):
        order = make_order(exec_price=1.0842)
        result = tca_engine.analyse_order(order)
        assert isinstance(result, TCAResult)

    def test_result_stores_order_id(self, tca_engine):
        order = make_order()
        result = tca_engine.analyse_order(order)
        assert result.order_id == "ORD001"

    def test_result_stores_pair(self, tca_engine):
        order = make_order()
        result = tca_engine.analyse_order(order)
        assert result.pair == "EURUSD"

    def test_result_stores_exec_price(self, tca_engine):
        order = make_order(exec_price=1.0843)
        result = tca_engine.analyse_order(order)
        assert result.execution_price == 1.0843

    def test_arrival_price_found(self, tca_engine):
        order = make_order()
        result = tca_engine.analyse_order(order)
        # RDB has quotes around 09:55 - 10:05, order arrives at 10:00
        assert result.arrival_price is not None

    def test_analysis_time_set(self, tca_engine):
        order = make_order()
        result = tca_engine.analyse_order(order)
        assert result.analysis_time is not None

    def test_data_source_rdb(self, tca_engine):
        order = make_order()
        result = tca_engine.analyse_order(order)
        assert result.data_source == "rdb"

    def test_results_accumulated(self, tca_engine):
        for i in range(3):
            order = make_order()
            order.order_id = f"ORD{i:03d}"
            tca_engine.analyse_order(order)
        assert len(tca_engine.results) == 3

    def test_no_data_engine(self, tca_no_data):
        order = make_order()
        result = tca_no_data.analyse_order(order)
        assert result.arrival_price is None
        assert result.arrival_slippage_bps == 0.0


# ---------------------------------------------------------------------------
# Arrival slippage tests
# ---------------------------------------------------------------------------

class TestArrivalSlippage:

    def test_buy_positive_slippage_when_exec_above_arrival(self, tca_engine):
        """Buying above arrival price = positive slippage (cost)."""
        order = make_order(side="buy", exec_price=1.0845)  # Above arrival mid ~1.0840
        result = tca_engine.analyse_order(order)
        assert result.arrival_slippage_bps > 0

    def test_buy_negative_slippage_when_exec_below_arrival(self, tca_engine):
        """Buying below arrival price = negative slippage (benefit)."""
        order = make_order(side="buy", exec_price=1.0835)  # Below arrival mid
        result = tca_engine.analyse_order(order)
        assert result.arrival_slippage_bps < 0

    def test_sell_positive_slippage_when_exec_below_arrival(self, tca_engine):
        """Selling below arrival price = positive slippage (cost for seller)."""
        order = make_order(side="sell", exec_price=1.0835)  # Below arrival mid
        result = tca_engine.analyse_order(order)
        assert result.arrival_slippage_bps > 0

    def test_zero_slippage_at_arrival_price(self, tca_engine):
        """Executing at exact arrival price = zero slippage."""
        # Get the actual arrival mid from RDB
        order = make_order(side="buy", exec_price=1.0840)  # bid = arrival mid
        result = tca_engine.analyse_order(order)
        # Should be very small slippage
        assert abs(result.arrival_slippage_bps) < 2.0  # less than 2 bps

    def test_slippage_usd_calculation(self, tca_engine):
        order = make_order(side="buy", exec_price=1.0845, notional=10_000_000)
        result = tca_engine.analyse_order(order)
        # arrival_slippage_usd = (slippage_bps / 10000) * notional
        expected = result.arrival_slippage_bps / 10_000 * 10_000_000
        assert abs(result.arrival_slippage_usd - expected) < 0.01


# ---------------------------------------------------------------------------
# Spread cost tests
# ---------------------------------------------------------------------------

class TestSpreadCost:

    def test_spread_cost_positive(self, tca_engine):
        order = make_order()
        result = tca_engine.analyse_order(order)
        assert result.spread_cost_bps >= 0

    def test_spread_cost_usd(self, tca_engine):
        order = make_order(notional=10_000_000)
        result = tca_engine.analyse_order(order)
        expected = result.spread_cost_bps / 10_000 * 10_000_000
        assert abs(result.spread_cost_usd - expected) < 0.01

    def test_spread_cost_no_data(self, tca_no_data):
        order = make_order()
        result = tca_no_data.analyse_order(order)
        # Default spread assumption of 2 bps / 2 = 1 bps half-spread
        assert result.spread_cost_bps == 1.0


# ---------------------------------------------------------------------------
# VWAP deviation tests
# ---------------------------------------------------------------------------

class TestVWAPDeviation:

    def test_vwap_deviation_computed(self, tca_engine):
        order = make_order(exec_price=1.0845)
        result = tca_engine.analyse_order(order)
        assert isinstance(result.vwap_deviation_bps, float)

    def test_vwap_deviation_zero_when_at_vwap(self, tca_engine):
        # VWAP in RDB is ~1.0840 (mid of bid=1.0839, ask=1.0841)
        order = make_order(side="buy", exec_price=1.0840)
        result = tca_engine.analyse_order(order)
        assert abs(result.vwap_deviation_bps) < 5.0  # Within 5 bps of zero


# ---------------------------------------------------------------------------
# Implementation shortfall tests
# ---------------------------------------------------------------------------

class TestImplementationShortfall:

    def test_impl_shortfall_computed(self, tca_engine):
        order = make_order(exec_price=1.0845)
        result = tca_engine.analyse_order(order)
        assert isinstance(result.implementation_shortfall_bps, float)

    def test_impl_shortfall_equals_slippage_plus_spread(self, tca_engine):
        order = make_order(exec_price=1.0845)
        result = tca_engine.analyse_order(order)
        expected = result.arrival_slippage_bps + result.spread_cost_bps
        assert abs(result.implementation_shortfall_bps - expected) < 0.01


# ---------------------------------------------------------------------------
# Quality score tests
# ---------------------------------------------------------------------------

class TestQualityScore:

    def test_quality_score_in_range(self, tca_engine):
        order = make_order()
        result = tca_engine.analyse_order(order)
        assert 0.0 <= result.quality_score <= 100.0

    def test_high_slippage_low_quality(self, tca_engine):
        # Large slippage should reduce quality score
        order_bad = make_order(exec_price=1.0870)  # 30 bps above arrival
        result_bad = tca_engine.analyse_order(order_bad)
        order_good = make_order(exec_price=1.0840)  # At arrival
        result_good = tca_engine.analyse_order(order_good)
        assert result_bad.quality_score < result_good.quality_score

    def test_quality_score_not_negative(self, tca_engine):
        # Even terrible execution shouldn't go negative
        order = make_order(exec_price=1.0900)  # Extreme slippage
        result = tca_engine.analyse_order(order)
        assert result.quality_score >= 0.0


# ---------------------------------------------------------------------------
# Batch analysis tests
# ---------------------------------------------------------------------------

class TestBatchAnalysis:

    def test_analyse_orders_batch(self, tca_engine):
        orders = [make_order(exec_price=1.0840 + i * 0.0001) for i in range(5)]
        for i, o in enumerate(orders):
            o.order_id = f"ORD{i:03d}"
        results = tca_engine.analyse_orders(orders)
        assert len(results) == 5

    def test_clear_results(self, tca_engine):
        tca_engine.analyse_order(make_order())
        tca_engine.clear_results()
        assert len(tca_engine.results) == 0


# ---------------------------------------------------------------------------
# TCA Report generation tests
# ---------------------------------------------------------------------------

class TestTCAReport:

    def test_empty_report(self, tca_no_data):
        report = tca_no_data.generate_report()
        assert report.order_count == 0

    def test_report_from_results(self, tca_engine):
        orders = []
        for i in range(10):
            o = make_order(side="buy" if i % 2 == 0 else "sell",
                           exec_price=1.0840 + i * 0.0001)
            o.order_id = f"ORD{i:03d}"
            orders.append(o)
        results = tca_engine.analyse_orders(orders)
        report = tca_engine.generate_report(results)
        assert report.order_count == 10

    def test_report_total_notional(self, tca_engine):
        orders = [make_order(notional=5_000_000) for _ in range(4)]
        for i, o in enumerate(orders):
            o.order_id = f"ORD{i:03d}"
        results = tca_engine.analyse_orders(orders)
        report = tca_engine.generate_report(results)
        assert abs(report.total_notional - 20_000_000) < 0.01

    def test_report_avg_quality_score(self, tca_engine):
        orders = [make_order() for _ in range(5)]
        for i, o in enumerate(orders):
            o.order_id = f"ORD{i:03d}"
        results = tca_engine.analyse_orders(orders)
        report = tca_engine.generate_report(results)
        assert 0 <= report.avg_quality_score <= 100

    def test_report_date_set(self, tca_engine):
        orders = [make_order()]
        results = tca_engine.analyse_orders(orders)
        report = tca_engine.generate_report(results)
        assert report.report_date is not None
        assert len(report.report_date) == 10  # YYYY-MM-DD

    def test_report_buy_sell_split(self, tca_engine):
        buys = [make_order(side="buy", exec_price=1.0845) for _ in range(3)]
        sells = [make_order(side="sell", exec_price=1.0835) for _ in range(3)]
        for i, o in enumerate(buys + sells):
            o.order_id = f"ORD{i:03d}"
        results = tca_engine.analyse_orders(buys + sells)
        report = tca_engine.generate_report(results)
        assert isinstance(report.avg_buy_slippage_bps, float)
        assert isinstance(report.avg_sell_slippage_bps, float)

    def test_report_percentiles(self, tca_engine):
        orders = [make_order(exec_price=1.0840 + i * 0.0001) for i in range(10)]
        for i, o in enumerate(orders):
            o.order_id = f"ORD{i:03d}"
        results = tca_engine.analyse_orders(orders)
        report = tca_engine.generate_report(results)
        assert report.p25_slippage_bps <= report.median_arrival_slippage_bps
        # p95 should be >= p75 (or equal)
        assert report.p75_slippage_bps >= report.p25_slippage_bps


# ---------------------------------------------------------------------------
# HDB-based TCA tests
# ---------------------------------------------------------------------------

class TestTCAWithHDB:

    def test_tca_with_hdb(self):
        """TCA engine can use HDB for arrival price lookup."""
        from hdb import HDB
        from rdb import RDBSnapshot

        hdb = HDB()
        d = date(2024, 1, 15)
        ts = datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
        tick = make_tick("EURUSD", bid=1.0839, ask=1.0841, timestamp=ts)
        hdb.save_ticks_for_date(d, {"EURUSD": [tick]})

        engine = TCAEngine(rdb=None, hdb=hdb)
        order = TradeOrder(
            order_id="HDBORD001",
            pair="EURUSD",
            side="buy",
            notional=5_000_000,
            arrival_time=ts,
            execution_price=1.0845,
            execution_time=ts + timedelta(seconds=1),
        )
        result = engine.analyse_order(order)
        assert result.arrival_price is not None
        assert result.data_source == "hdb"
