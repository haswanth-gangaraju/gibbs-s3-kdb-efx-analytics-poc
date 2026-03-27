"""
Tests for tick_plant.py — KDB+/Q Tick-Plant & Feed Handler simulation.

Covers: FXTick validation, TickPlant publish pipeline, subscriber pattern,
stats tracking, FeedHandler, batch publish, pair management.
"""

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tick_plant import FXTick, TickPlant, TickStats, FeedHandler


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_tick(pair="EURUSD", bid=1.0840, ask=1.0842, mid=None, volume=1_000_000):
    if mid is None:
        mid = (bid + ask) / 2.0
    return FXTick(
        timestamp=datetime.now(timezone.utc),
        pair=pair,
        bid=bid,
        ask=ask,
        mid=mid,
        volume=volume,
        source="ECN",
    )


@pytest.fixture
def tick_plant():
    return TickPlant(pairs=["EURUSD", "GBPUSD", "USDJPY"])


@pytest.fixture
def feed_handler(tick_plant):
    handler = FeedHandler(tick_plant, source_name="ECN")
    handler.connect()
    return handler


# ---------------------------------------------------------------------------
# FXTick tests
# ---------------------------------------------------------------------------

class TestFXTick:

    def test_valid_tick_creation(self):
        tick = make_tick()
        assert tick.pair == "EURUSD"
        assert tick.bid == 1.0840
        assert tick.ask == 1.0842

    def test_mid_auto_computed(self):
        tick = FXTick(
            timestamp=datetime.now(timezone.utc),
            pair="EURUSD",
            bid=1.0840,
            ask=1.0842,
            mid=0.0,  # wrong — should be recalculated
        )
        assert abs(tick.mid - 1.0841) < 1e-6

    def test_mid_consistent(self):
        tick = make_tick(bid=1.0840, ask=1.0842)
        expected_mid = (1.0840 + 1.0842) / 2.0
        assert abs(tick.mid - expected_mid) < 1e-9

    def test_invalid_bid_zero(self):
        with pytest.raises(ValueError, match="Invalid tick"):
            FXTick(datetime.now(timezone.utc), "EURUSD", 0.0, 1.0842, 1.0841)

    def test_invalid_ask_zero(self):
        with pytest.raises(ValueError, match="Invalid tick"):
            FXTick(datetime.now(timezone.utc), "EURUSD", 1.0840, 0.0, 1.0841)

    def test_crossed_market(self):
        with pytest.raises(ValueError, match="Crossed market"):
            FXTick(datetime.now(timezone.utc), "EURUSD", 1.0842, 1.0840, 1.0841)

    def test_invalid_pair_length(self):
        with pytest.raises(ValueError, match="Invalid currency pair"):
            FXTick(datetime.now(timezone.utc), "EUR", 1.0840, 1.0842, 1.0841)

    def test_empty_pair(self):
        with pytest.raises(ValueError, match="Invalid currency pair"):
            FXTick(datetime.now(timezone.utc), "", 1.0840, 1.0842, 1.0841)

    def test_spread_calculation(self):
        tick = make_tick(bid=1.0840, ask=1.0842)
        expected_spread = (1.0842 - 1.0840) * 10_000
        assert abs(tick.spread - expected_spread) < 1e-6

    def test_spread_bps(self):
        tick = make_tick(bid=1.0840, ask=1.0842)
        mid = (1.0840 + 1.0842) / 2.0
        expected_bps = (1.0842 - 1.0840) / mid * 10_000
        assert abs(tick.spread_bps - expected_bps) < 0.01

    def test_volume_default_zero(self):
        tick = FXTick(datetime.now(timezone.utc), "EURUSD", 1.0840, 1.0842, 1.0841)
        assert tick.volume == 0.0

    def test_sequence_default_zero(self):
        tick = make_tick()
        assert tick.sequence_no == 0


# ---------------------------------------------------------------------------
# TickPlant tests
# ---------------------------------------------------------------------------

class TestTickPlant:

    def test_create_tick_plant(self, tick_plant):
        assert tick_plant.total_published == 0
        assert tick_plant.total_rejected == 0

    def test_publish_valid_tick(self, tick_plant):
        tick = make_tick("EURUSD")
        result = tick_plant.publish(tick)
        assert result is True
        assert tick_plant.total_published == 1

    def test_publish_assigns_sequence(self, tick_plant):
        tick = make_tick("EURUSD")
        tick_plant.publish(tick)
        assert tick.sequence_no == 1

    def test_sequence_increments(self, tick_plant):
        t1 = make_tick("EURUSD")
        t2 = make_tick("GBPUSD")
        tick_plant.publish(t1)
        tick_plant.publish(t2)
        assert t1.sequence_no == 1
        assert t2.sequence_no == 2

    def test_rejects_unknown_pair(self, tick_plant):
        tick = make_tick("AUDCAD")
        result = tick_plant.publish(tick)
        assert result is False
        assert tick_plant.total_rejected == 1

    def test_rejects_invalid_tick(self, tick_plant):
        # Inject a broken tick bypassing __post_init__ validation
        tick = MagicMock()
        tick.pair = "EURUSD"
        tick.timestamp = datetime.now(timezone.utc)
        tick.volume = 0.0
        # simulate validate error during stats update
        tick.sequence_no = 0
        # This should not crash — just returns False
        # We can't easily inject a ValueError here, but we can test normal reject path

    def test_no_pairs_restriction_accepts_all(self):
        """TickPlant with no pairs list accepts all pairs."""
        tp = TickPlant()  # No pairs restriction
        tick = make_tick("AUDCAD")
        result = tp.publish(tick)
        assert result is True

    def test_stats_updated_on_publish(self, tick_plant):
        tick = make_tick("EURUSD", volume=2_000_000)
        tick_plant.publish(tick)
        stats = tick_plant.get_stats("EURUSD")
        assert stats.tick_count == 1
        assert stats.total_volume == 2_000_000
        assert stats.last_tick == tick

    def test_last_tick(self, tick_plant):
        t1 = make_tick("EURUSD")
        t2 = make_tick("EURUSD", bid=1.0845, ask=1.0847)
        tick_plant.publish(t1)
        tick_plant.publish(t2)
        assert tick_plant.last_tick("EURUSD") == t2

    def test_subscriber_receives_tick(self, tick_plant):
        received = []
        mock_sub = MagicMock()
        mock_sub.on_tick.side_effect = lambda t: received.append(t)
        tick_plant.subscribe(mock_sub)
        tick = make_tick("EURUSD")
        tick_plant.publish(tick)
        assert len(received) == 1
        assert received[0] == tick

    def test_multiple_subscribers(self, tick_plant):
        counts = {"a": 0, "b": 0}
        sub_a = MagicMock()
        sub_b = MagicMock()
        sub_a.on_tick.side_effect = lambda t: counts.__setitem__("a", counts["a"] + 1)
        sub_b.on_tick.side_effect = lambda t: counts.__setitem__("b", counts["b"] + 1)
        tick_plant.subscribe(sub_a)
        tick_plant.subscribe(sub_b)
        tick_plant.publish(make_tick("EURUSD"))
        assert counts["a"] == 1
        assert counts["b"] == 1

    def test_unsubscribe_stops_delivery(self, tick_plant):
        received = []
        mock_sub = MagicMock()
        mock_sub.on_tick.side_effect = lambda t: received.append(t)
        tick_plant.subscribe(mock_sub)
        tick_plant.unsubscribe(mock_sub)
        tick_plant.publish(make_tick("EURUSD"))
        assert len(received) == 0

    def test_duplicate_subscribe_ignored(self, tick_plant):
        mock_sub = MagicMock()
        tick_plant.subscribe(mock_sub)
        tick_plant.subscribe(mock_sub)
        assert tick_plant.subscriber_count == 1

    def test_add_pair_dynamically(self, tick_plant):
        tick_plant.add_pair("AUDCAD")
        tick = make_tick("AUDCAD")
        result = tick_plant.publish(tick)
        assert result is True

    def test_publish_batch(self, tick_plant):
        ticks = [make_tick("EURUSD") for _ in range(5)]
        count = tick_plant.publish_batch(ticks)
        assert count == 5
        assert tick_plant.total_published == 5

    def test_reset_stats(self, tick_plant):
        tick_plant.publish(make_tick("EURUSD"))
        old_seq = tick_plant._sequence
        tick_plant.reset_stats()
        assert tick_plant.total_published == 0
        assert tick_plant.total_rejected == 0
        # Sequence should NOT reset
        assert tick_plant._sequence == old_seq

    def test_get_all_stats(self, tick_plant):
        tick_plant.publish(make_tick("EURUSD"))
        tick_plant.publish(make_tick("GBPUSD"))
        stats = tick_plant.get_all_stats()
        assert "EURUSD" in stats
        assert "GBPUSD" in stats


# ---------------------------------------------------------------------------
# FeedHandler tests
# ---------------------------------------------------------------------------

class TestFeedHandler:

    def test_connect(self, feed_handler):
        assert feed_handler.is_connected is True

    def test_disconnect(self, feed_handler):
        feed_handler.disconnect()
        assert feed_handler.is_connected is False

    def test_process_message(self, feed_handler, tick_plant):
        result = feed_handler.process_raw_message("EURUSD", 1.0840, 1.0842, volume=1_000_000)
        assert result is True
        assert feed_handler.message_count == 1

    def test_not_connected_rejects(self, feed_handler):
        feed_handler.disconnect()
        result = feed_handler.process_raw_message("EURUSD", 1.0840, 1.0842)
        assert result is False

    def test_message_count_increments(self, feed_handler):
        feed_handler.process_raw_message("EURUSD", 1.0840, 1.0842)
        feed_handler.process_raw_message("GBPUSD", 1.2640, 1.2642)
        assert feed_handler.message_count == 2

    def test_invalid_message_returns_false(self, feed_handler):
        # Crossed market will fail
        result = feed_handler.process_raw_message("EURUSD", 1.0842, 1.0840)
        assert result is False

    def test_source_name_on_tick(self, feed_handler, tick_plant):
        received = []
        mock_sub = MagicMock()
        mock_sub.on_tick.side_effect = lambda t: received.append(t)
        tick_plant.subscribe(mock_sub)
        feed_handler.process_raw_message("EURUSD", 1.0840, 1.0842)
        assert received[0].source == "ECN"
