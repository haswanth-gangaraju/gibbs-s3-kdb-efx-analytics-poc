"""
tca_engine.py — Transaction Cost Analysis (TCA) & eFX Analytics Engine

Simulates KDB+/Q-based TCA computation for eFX trading:
  - Arrival price slippage (most common TCA benchmark)
  - Implementation shortfall
  - Spread cost analysis
  - VWAP deviation
  - Execution quality scoring
  - TCA report generation for stakeholders

KDB+ parallel: A KDB+/Q TCA process that queries the RDB/HDB for quote
data, performs asof-joins to find arrival prices, and computes execution
quality metrics for eFX trade reporting and compliance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from rdb import RDB
from hdb import HDB


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TradeOrder:
    """An eFX trade order for TCA analysis.

    KDB+ parallel: a row in the `trade` table with schema
    (time; sym; side; notional; arrival_time; exec_price; exec_time)
    """
    order_id: str
    pair: str
    side: str                   # "buy" or "sell"
    notional: float             # Notional in base currency
    arrival_time: datetime      # When order reached market (decision price time)
    execution_price: float      # Actual fill price
    execution_time: datetime    # When order was filled
    trader_id: str = ""
    strategy: str = ""

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError(f"Invalid side: {self.side!r}. Must be 'buy' or 'sell'.")
        if self.notional <= 0:
            raise ValueError(f"Notional must be positive, got {self.notional}")
        if self.execution_price <= 0:
            raise ValueError(f"Execution price must be positive, got {self.execution_price}")


@dataclass
class TCAResult:
    """TCA result for a single trade order.

    KDB+ parallel: result of TCA computation stored in `tca_results` table.
    """
    order_id: str
    pair: str
    side: str
    notional: float
    execution_price: float
    arrival_price: Optional[float]
    market_vwap: Optional[float]

    # Core TCA metrics (in basis points)
    arrival_slippage_bps: float = 0.0
    spread_cost_bps: float = 0.0
    vwap_deviation_bps: float = 0.0
    implementation_shortfall_bps: float = 0.0

    # Implementation shortfall components
    delay_cost_bps: float = 0.0
    market_impact_bps: float = 0.0

    # Execution quality score (0-100)
    quality_score: float = 0.0

    # Metadata
    analysis_time: Optional[datetime] = None
    data_source: str = "rdb"  # "rdb" or "hdb"

    @property
    def arrival_slippage_usd(self) -> float:
        """Arrival slippage in USD equivalent (simplified)."""
        if self.arrival_price is None or self.arrival_price == 0:
            return 0.0
        return (self.arrival_slippage_bps / 10_000) * self.notional

    @property
    def spread_cost_usd(self) -> float:
        """Spread cost in USD equivalent (simplified)."""
        return (self.spread_cost_bps / 10_000) * self.notional


@dataclass
class TCAReport:
    """Aggregated TCA report for a set of orders.

    KDB+ parallel: aggregated analytics computed by KDB+ for
    eFX stakeholder dashboards and compliance reporting.
    """
    report_date: str
    pair: str
    order_count: int
    total_notional: float

    # Aggregate metrics (all in bps)
    avg_arrival_slippage_bps: float = 0.0
    median_arrival_slippage_bps: float = 0.0
    avg_spread_cost_bps: float = 0.0
    avg_vwap_deviation_bps: float = 0.0
    avg_implementation_shortfall_bps: float = 0.0

    # Distribution
    p25_slippage_bps: float = 0.0
    p75_slippage_bps: float = 0.0
    p95_slippage_bps: float = 0.0

    # Buy vs sell breakdown
    avg_buy_slippage_bps: float = 0.0
    avg_sell_slippage_bps: float = 0.0

    avg_quality_score: float = 0.0


# ---------------------------------------------------------------------------
# TCA Engine
# ---------------------------------------------------------------------------

class TCAEngine:
    """KDB+/Q TCA (Transaction Cost Analysis) Engine simulation.

    Computes eFX execution quality metrics by combining trade data
    with market data from the RDB (intraday) or HDB (historical).

    Core TCA metrics:
    - Arrival slippage: exec_price vs market mid at order arrival
    - Spread cost: half-spread at execution time
    - VWAP deviation: exec_price vs interval VWAP
    - Implementation shortfall: total execution cost vs decision price

    KDB+ parallel: A KDB+ analytics process that performs asof-joins
    between the `trade` table and `quote` table to compute execution
    benchmarks:
    `select arrival_price: exec_price - (side='buy') * (mid - arrival_mid)
     from aj[\`time; trades; quotes]`
    """

    def __init__(self, rdb: Optional[RDB] = None, hdb: Optional[HDB] = None) -> None:
        self._rdb = rdb
        self._hdb = hdb
        self._results: List[TCAResult] = []

    # --- Core TCA analysis ---

    def analyse_order(self, order: TradeOrder) -> TCAResult:
        """Run full TCA analysis on a single trade order.

        KDB+ parallel: the TCA computation pipeline for a single trade:
        1. Asof-join to find arrival price (aj[`time; trade; quote])
        2. Compute arrival slippage
        3. Compute spread cost from bid/ask at execution time
        4. Compute VWAP deviation over execution interval
        5. Compute implementation shortfall components
        6. Score execution quality
        """
        # Get arrival price (asof-join pattern)
        arrival_price = self._get_arrival_price(order)

        # Get market VWAP during execution window
        market_vwap = self._get_interval_vwap(order)

        # Get spread at execution time
        spread_bps = self._get_spread_at_execution(order)

        # Compute metrics
        arrival_slippage_bps = self._compute_arrival_slippage(
            order, arrival_price
        )
        spread_cost_bps = spread_bps / 2.0  # Half-spread cost

        vwap_deviation_bps = self._compute_vwap_deviation(order, market_vwap)

        delay_cost_bps = self._compute_delay_cost(order, arrival_price)
        market_impact_bps = max(0.0, arrival_slippage_bps - delay_cost_bps)
        implementation_shortfall_bps = arrival_slippage_bps + spread_cost_bps

        quality_score = self._compute_quality_score(
            arrival_slippage_bps, spread_bps, vwap_deviation_bps
        )

        result = TCAResult(
            order_id=order.order_id,
            pair=order.pair,
            side=order.side,
            notional=order.notional,
            execution_price=order.execution_price,
            arrival_price=arrival_price,
            market_vwap=market_vwap,
            arrival_slippage_bps=round(arrival_slippage_bps, 4),
            spread_cost_bps=round(spread_cost_bps, 4),
            vwap_deviation_bps=round(vwap_deviation_bps, 4),
            implementation_shortfall_bps=round(implementation_shortfall_bps, 4),
            delay_cost_bps=round(delay_cost_bps, 4),
            market_impact_bps=round(market_impact_bps, 4),
            quality_score=round(quality_score, 2),
            analysis_time=datetime.now(timezone.utc),
            data_source="rdb" if self._rdb else "hdb",
        )

        self._results.append(result)
        return result

    def analyse_orders(self, orders: List[TradeOrder]) -> List[TCAResult]:
        """Analyse a batch of trade orders."""
        return [self.analyse_order(order) for order in orders]

    # --- Metric computation helpers ---

    def _get_arrival_price(self, order: TradeOrder) -> Optional[float]:
        """Get mid price at order arrival time (asof-join).

        KDB+ parallel: `aj[\`time; ([] time: enlist arrival_time; sym: enlist pair); quote]`
        This is the fundamental KDB+ asof-join used in all TCA arrival price lookups.
        """
        if self._rdb is not None:
            return self._rdb.get_mid_at(order.pair, order.arrival_time)
        if self._hdb is not None:
            return self._hdb.asof_lookup(order.pair, order.arrival_time)
        return None

    def _get_interval_vwap(self, order: TradeOrder) -> Optional[float]:
        """Get VWAP from arrival to execution time (interval VWAP benchmark).

        KDB+ parallel:
        `select vwap: volume wavg mid from quote
         where sym=pair, time within (arrival_time; execution_time)`
        """
        if self._rdb is None:
            return None
        return self._rdb.get_vwap(
            order.pair,
            start=order.arrival_time,
            end=order.execution_time,
        )

    def _get_spread_at_execution(self, order: TradeOrder) -> float:
        """Estimate spread at execution time in bps.

        KDB+ parallel: asof-join to get bid/ask at execution time,
        then compute (ask-bid)/mid * 10000
        """
        if self._rdb is None:
            return 2.0  # Default 2 bps spread assumption

        ticks = self._rdb.get_ticks(
            order.pair,
            start=order.execution_time,
            end=order.execution_time,
        )
        if not ticks:
            # Fall back: get last tick before execution
            last_tick = self._rdb.get_last_tick(order.pair)
            if last_tick:
                return last_tick.spread_bps
            return 2.0

        return ticks[-1].spread_bps if ticks else 2.0

    def _compute_arrival_slippage(
        self, order: TradeOrder, arrival_price: Optional[float]
    ) -> float:
        """Compute arrival price slippage in basis points.

        Arrival slippage = (exec_price - arrival_mid) / arrival_mid * 10000
        Sign convention: positive = cost (paid more than arrival price on buy,
        received less on sell).

        KDB+ parallel: `slippage: (exec_price - arrival_mid) % arrival_mid * 10000`
        with sign adjustment for side.
        """
        if arrival_price is None or arrival_price == 0:
            return 0.0

        raw_slippage = (order.execution_price - arrival_price) / arrival_price * 10_000

        # Sign: buy → positive slippage is cost; sell → negative slippage is cost
        if order.side == "buy":
            return raw_slippage   # Positive = paid more than arrival (cost)
        else:
            return -raw_slippage  # Negative exec vs arrival on sell is cost → flip

    def _compute_vwap_deviation(
        self, order: TradeOrder, market_vwap: Optional[float]
    ) -> float:
        """Compute deviation of execution price from interval VWAP in bps.

        KDB+ parallel: `vwap_dev: (exec_price - vwap) % vwap * 10000`
        """
        if market_vwap is None or market_vwap == 0:
            return 0.0

        raw_dev = (order.execution_price - market_vwap) / market_vwap * 10_000

        if order.side == "buy":
            return raw_dev
        else:
            return -raw_dev

    def _compute_delay_cost(
        self, order: TradeOrder, arrival_price: Optional[float]
    ) -> float:
        """Estimate delay cost component of implementation shortfall.

        Delay cost = market movement between decision and arrival.
        KDB+ parallel: computed from pre-arrival quote data asof-join.
        """
        if arrival_price is None or arrival_price == 0:
            return 0.0

        # Simplified: compare arrival price to execution price over time
        exec_duration_ms = (
            order.execution_time - order.arrival_time
        ).total_seconds() * 1000

        # Assume 0.1 bps per 100ms of execution time (market drift proxy)
        delay_bps = (exec_duration_ms / 100) * 0.1
        return min(delay_bps, abs(self._compute_arrival_slippage(
            order, arrival_price
        )))

    def _compute_quality_score(
        self,
        arrival_slippage_bps: float,
        spread_bps: float,
        vwap_deviation_bps: float,
    ) -> float:
        """Compute execution quality score (0-100, higher is better).

        Scoring model:
        - 100 = perfect execution (zero slippage, at VWAP, tight spread)
        - Penalties: arrival slippage, VWAP deviation, wide spread

        KDB+ parallel: custom scoring function applied in TCA dashboard pipeline.
        """
        # Penalty for arrival slippage (heavy weight)
        slippage_penalty = min(abs(arrival_slippage_bps) * 5, 50)

        # Penalty for VWAP deviation
        vwap_penalty = min(abs(vwap_deviation_bps) * 3, 30)

        # Penalty for spread (normalised — 2 bps is baseline FX spread)
        spread_penalty = min(max(0, (spread_bps - 2.0)) * 2, 20)

        score = max(0.0, 100.0 - slippage_penalty - vwap_penalty - spread_penalty)
        return round(score, 2)

    # --- Report generation ---

    def generate_report(self, results: Optional[List[TCAResult]] = None) -> TCAReport:
        """Generate an aggregated TCA report.

        KDB+ parallel: a KDB+ aggregation query over `tca_results` table:
        `select avg arrival_slippage_bps, avg spread_cost_bps, ...
         by date, sym from tca_results`
        """
        if results is None:
            results = self._results

        if not results:
            return TCAReport(
                report_date=datetime.now(timezone.utc).date().isoformat(),
                pair="",
                order_count=0,
                total_notional=0.0,
            )

        pair = results[0].pair
        slippages = [r.arrival_slippage_bps for r in results]
        spread_costs = [r.spread_cost_bps for r in results]
        vwap_devs = [r.vwap_deviation_bps for r in results]
        impl_shortfalls = [r.implementation_shortfall_bps for r in results]
        quality_scores = [r.quality_score for r in results]

        buy_slippages = [r.arrival_slippage_bps for r in results if r.side == "buy"]
        sell_slippages = [r.arrival_slippage_bps for r in results if r.side == "sell"]

        sorted_slippages = sorted(slippages)
        n = len(sorted_slippages)

        def percentile(data, pct):
            if not data:
                return 0.0
            idx = int(len(data) * pct / 100)
            return data[min(idx, len(data) - 1)]

        return TCAReport(
            report_date=datetime.now(timezone.utc).date().isoformat(),
            pair=pair,
            order_count=len(results),
            total_notional=sum(r.notional for r in results),
            avg_arrival_slippage_bps=round(sum(slippages) / n, 4),
            median_arrival_slippage_bps=round(sorted_slippages[n // 2], 4),
            avg_spread_cost_bps=round(sum(spread_costs) / n, 4),
            avg_vwap_deviation_bps=round(sum(vwap_devs) / n, 4),
            avg_implementation_shortfall_bps=round(sum(impl_shortfalls) / n, 4),
            p25_slippage_bps=round(percentile(sorted_slippages, 25), 4),
            p75_slippage_bps=round(percentile(sorted_slippages, 75), 4),
            p95_slippage_bps=round(percentile(sorted_slippages, 95), 4),
            avg_buy_slippage_bps=round(sum(buy_slippages) / max(len(buy_slippages), 1), 4),
            avg_sell_slippage_bps=round(sum(sell_slippages) / max(len(sell_slippages), 1), 4),
            avg_quality_score=round(sum(quality_scores) / n, 2),
        )

    @property
    def results(self) -> List[TCAResult]:
        return list(self._results)

    def clear_results(self) -> None:
        self._results = []
