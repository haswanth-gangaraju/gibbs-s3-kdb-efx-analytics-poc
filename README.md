# gibbs-s3-kdb-efx-analytics-poc

**eFX Market Data Analytics Framework — KDB+/Q Architectural Patterns**

A Python-based proof of concept demonstrating KDB+/Q architectural patterns for eFX market data analytics, built to showcase hands-on expertise in tick-plant design, HDB/RDB architecture, TCA computation, and distributed systems relevant to the Gibbs S3 KDB Specialist role.

---

## What This Demonstrates

This POC simulates the core KDB+/Q architectural patterns used in front-office eFX analytics environments:

### 1. Tick-Plant & Feed Handler (`tick_plant.py`)
- **KDB+ concept:** A tick-plant is the entry point for real-time market data in a KDB+ estate. It receives raw FX tick data from feed handlers and distributes to the RDB via a publish/subscribe mechanism.
- **This POC:** Simulates a `TickPlant` that ingests FX tick events (bid/ask/mid, volume, currency pair), validates them, applies microsecond-precision timestamps, and publishes to downstream subscribers — mimicking `upd` function calls in a real KDB+ tick-plant.

### 2. Real-Time Database (RDB) (`rdb.py`)
- **KDB+ concept:** The RDB holds the current trading day's data in memory, built from tick-plant messages. At end-of-day (EOD), the RDB data is persisted to the HDB and the RDB is reset.
- **This POC:** Simulates an `RDB` class that accumulates intraday tick data, supports Q-style temporal queries (`select from rdb where ...`), computes OHLCV bars on demand, and implements EOD-save mechanics.

### 3. Historical Database (HDB) (`hdb.py`)
- **KDB+ concept:** The HDB stores partitioned historical data (partitioned by date). Queries against the HDB use attributes (sorted, grouped, unique) for performance. Large time-series queries benefit from `select from hdb where date within ...` patterns.
- **This POC:** Simulates a partitioned `HDB` with date-based partitioning, attribute-indexed columns, temporal range queries, and OHLCV aggregation — demonstrating the query optimisation patterns used against multi-TB KDB+ HDBs.

### 4. TCA & Analytics Engine (`tca_engine.py`)
- **KDB+ concept:** Transaction Cost Analysis (TCA) is a core eFX analytics deliverable — computing arrival price slippage, implementation shortfall, spread cost, and execution quality metrics from KDB+ trade and quote data.
- **This POC:** Implements a `TCAEngine` that computes arrival slippage, spread cost, VWAP deviation, and execution summary statistics — the exact analytics produced by KDB+ eFX desk reporting frameworks.

---

## Architecture

```
                    ┌─────────────────────────────────┐
                    │         FX Data Sources          │
                    │  (Reuters/Bloomberg/ECN feeds)   │
                    └──────────────┬──────────────────┘
                                   │ raw tick events
                    ┌──────────────▼──────────────────┐
                    │          TICK-PLANT              │
                    │   (tick_plant.py — TickPlant)    │
                    │  • validates & timestamps ticks  │
                    │  • publishes via upd() pattern   │
                    └──────────────┬──────────────────┘
                                   │ upd / subscribe
              ┌────────────────────┼───────────────────┐
              │                    │                   │
   ┌──────────▼──────────┐         │       ┌──────────▼──────────┐
   │         RDB          │         │       │     Analytics        │
   │   (rdb.py — RDB)     │         │       │     Subscribers      │
   │  • intraday memory   │         │       │  (custom consumers)  │
   │  • OHLCV on demand   │         │       └─────────────────────┘
   │  • EOD save to HDB   │         │
   └──────────┬──────────┘         │
              │ EOD persist        │
   ┌──────────▼──────────┐         │
   │         HDB          │         │
   │   (hdb.py — HDB)     │         │
   │  • date partitions   │         │
   │  • attribute indexes │         │
   │  • range queries     │         │
   └──────────────────────┘         │
                                    │
   ┌────────────────────────────────▼──────┐
   │           TCA ENGINE                  │
   │       (tca_engine.py — TCAEngine)     │
   │  • arrival price slippage             │
   │  • spread cost, VWAP deviation        │
   │  • execution quality metrics          │
   │  • compliance & stakeholder reports   │
   └───────────────────────────────────────┘
```

---

## Key KDB+/Q Concepts Demonstrated

| KDB+ Concept | POC Equivalent | File |
|---|---|---|
| Tick-plant `upd` function | `TickPlant.publish()` | `tick_plant.py` |
| RDB intraday accumulation | `RDB.update()` | `rdb.py` |
| EOD RDB-to-HDB save | `RDB.end_of_day_save()` | `rdb.py` |
| HDB date partitioning | `HDB.save_partition()` | `hdb.py` |
| HDB `select where date within` | `HDB.query()` | `hdb.py` |
| Sorted/grouped attributes | `HDB._build_index()` | `hdb.py` |
| OHLCV `xbar` aggregation | `RDB.get_ohlcv()` / `HDB.get_ohlcv()` | `rdb.py`, `hdb.py` |
| Temporal join (`aj`) for TCA | `TCAEngine._get_arrival_price()` | `tca_engine.py` |
| TCA arrival slippage | `TCAEngine.compute_arrival_slippage()` | `tca_engine.py` |
| Spread cost analysis | `TCAEngine.compute_spread_cost()` | `tca_engine.py` |
| VWAP deviation | `TCAEngine.compute_vwap_deviation()` | `tca_engine.py` |

---

## Project Structure

```
gibbs-s3-kdb-efx-analytics-poc/
├── README.md
├── requirements.txt
├── .gitignore
├── tick_plant.py       # Tick-plant & feed handler simulation
├── rdb.py              # Real-Time Database (RDB) simulation
├── hdb.py              # Historical Database (HDB) with partitioning
├── tca_engine.py       # TCA & eFX analytics engine
└── tests/
    ├── __init__.py
    ├── test_tick_plant.py    # Tick-plant unit tests
    ├── test_rdb.py           # RDB unit tests
    ├── test_hdb.py           # HDB unit tests
    └── test_tca_engine.py    # TCA engine unit tests
```

---

## Running the Tests

```bash
pip install -r requirements.txt
pytest tests/ -v --tb=short
```

Expected output: 80+ tests passing across all 4 modules.

---

## Usage Example

```python
from tick_plant import TickPlant, FXTick
from rdb import RDB
from hdb import HDB
from tca_engine import TCAEngine, TradeOrder
from datetime import datetime, timezone
import numpy as np

# Set up the eFX analytics stack
tick_plant = TickPlant(pairs=["EURUSD", "GBPUSD", "USDJPY"])
rdb = RDB()
hdb = HDB()
tick_plant.subscribe(rdb)

# Simulate FX tick data
tick = FXTick(
    timestamp=datetime.now(timezone.utc),
    pair="EURUSD",
    bid=1.08450,
    ask=1.08452,
    mid=1.08451,
    volume=1_000_000,
    source="ECN"
)
tick_plant.publish(tick)

# Query intraday OHLCV (like KDB+ xbar aggregation)
ohlcv = rdb.get_ohlcv("EURUSD", bar_minutes=5)

# Run TCA on a trade
tca = TCAEngine(rdb=rdb, hdb=hdb)
order = TradeOrder(
    order_id="ORD001",
    pair="EURUSD",
    side="buy",
    notional=5_000_000,
    arrival_time=datetime.now(timezone.utc),
    execution_price=1.08460,
    execution_time=datetime.now(timezone.utc)
)
result = tca.analyse_order(order)
print(f"Arrival slippage: {result.arrival_slippage_bps:.2f} bps")
print(f"Spread cost: {result.spread_cost_bps:.2f} bps")
```

---

## Relevance to Gibbs S3 Role

This POC directly demonstrates the core skills required for the Gibbs S3 KDB Specialist role:

1. **KDB+/Q HDB/RDB/tick-plant architecture** — full stack simulation with accurate KDB+ semantics
2. **eFX market data analytics** — TCA, execution analytics, OHLCV aggregation on FX tick data
3. **Distributed systems / resiliency** — tick-plant subscriber pattern, EOD save mechanics
4. **Performance optimisation** — attribute indexing simulation, partitioned query patterns
5. **Stakeholder reporting** — TCA report generation with arrival slippage, spread cost, VWAP deviation
