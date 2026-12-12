"""Storage Layer for ATLAS - Parquet + SQLite.

Layout (playbook §7):
- Raw files untouched: data/raw/
- Cleaned daily Parquet partitions: data/cleaned/
- Features table: data/features/ (DuckDB/Parquet)
- SQLite for ideas, runs, decisions, orders, fills, positions, P&L: data/experiments.db
- Point-in-time: nothing overwritten, every backtest records snapshot ID
"""

from __future__ import annotations

import json
import logging
import sqlite3
import warnings
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from atlas.quant.keys import leg_key

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)


class StorageManager:
    """Manages ATLAS storage layer: Parquet partitions + SQLite registry."""

    def __init__(self, base_dir: str = "data"):
        """Initialize storage manager.

        Args:
            base_dir: Base data directory
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Subdirectories
        self.raw_dir = self.base_dir / "raw"
        self.cleaned_dir = self.base_dir / "cleaned"
        self.features_dir = self.base_dir / "features"
        self.option_chains_dir = self.base_dir / "option_chains"
        self.bhavcopy_dir = self.base_dir / "bhavcopy"

        for d in [
            self.raw_dir,
            self.cleaned_dir,
            self.features_dir,
            self.option_chains_dir,
            self.bhavcopy_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

        # SQLite database for experiments, ideas, orders, fills, P&L
        self.db_path = self.base_dir / "experiments.db"
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite database with required tables."""
        with self._get_conn() as conn:
            conn.executescript("""
                -- Ideas and strategy specs
                CREATE TABLE IF NOT EXISTS ideas (
                    idea_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,  -- 'AI' or 'human'
                    spec_hash TEXT NOT NULL,
                    spec_version INTEGER NOT NULL,
                    spec_json TEXT NOT NULL,
                    status TEXT NOT NULL,  -- 'proposed', 'backtesting', 'paper', 'live', 'rejected', 'retired'
                    regime_tags TEXT,  -- JSON array
                    notes TEXT
                );

                -- Backtest runs
                CREATE TABLE IF NOT EXISTS backtest_runs (
                    run_id TEXT PRIMARY KEY,
                    idea_id TEXT NOT NULL,
                    spec_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    data_start TEXT NOT NULL,
                    data_end TEXT NOT NULL,
                    era_rules TEXT,  -- JSON array
                    config_hash TEXT,
                    random_seed INTEGER,
                    status TEXT NOT NULL,  -- 'running', 'completed', 'failed'
                    metrics_json TEXT,  -- JSON with all metrics
                    trades_json TEXT,  -- JSON array of trades
                    equity_curve_json TEXT,
                    error_message TEXT,
                    FOREIGN KEY (idea_id) REFERENCES ideas(idea_id)
                );

                -- Validation battery results
                CREATE TABLE IF NOT EXISTS validation_results (
                    run_id TEXT PRIMARY KEY,
                    walk_forward_json TEXT,
                    deflated_sharpe REAL,
                    pbo REAL,
                    null_test_json TEXT,
                    cross_check_json TEXT,
                    stress_tests_json TEXT,
                    sensitivity_tests_json TEXT,
                    gate_r1_passed INTEGER,
                    gate_r1_details_json TEXT,
                    FOREIGN KEY (run_id) REFERENCES backtest_runs(run_id)
                );

                -- Paper/Live trades
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id TEXT PRIMARY KEY,
                    run_id TEXT,
                    idea_id TEXT,
                    spec_hash TEXT,
                    entry_date TEXT NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_date TEXT,
                    exit_time TEXT,
                    exit_reason TEXT,  -- 'target', 'stop', 'time', 'extension'
                    symbol TEXT NOT NULL,
                    legs_json TEXT NOT NULL,  -- JSON array
                    net_pnl REAL,
                    gross_pnl REAL,
                    total_costs REAL,
                    total_slippage REAL,
                    regime_tag TEXT,
                    dte_at_entry INTEGER,
                    days_held INTEGER,
                    max_adverse REAL,
                    max_favorable REAL,
                    status TEXT NOT NULL,  -- 'open', 'closed', 'cancelled'
                    FOREIGN KEY (run_id) REFERENCES backtest_runs(run_id),
                    FOREIGN KEY (idea_id) REFERENCES ideas(idea_id)
                );

                -- Orders and fills
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    trade_id TEXT NOT NULL,
                    leg_symbol TEXT NOT NULL,
                    side TEXT NOT NULL,  -- 'BUY' or 'SELL'
                    quantity INTEGER NOT NULL,
                    order_type TEXT NOT NULL,  -- 'MARKET', 'LIMIT', 'SL'
                    price REAL,
                    trigger_price REAL,
                    status TEXT NOT NULL,  -- 'pending', 'partial', 'filled', 'rejected', 'cancelled'
                    placed_at TEXT NOT NULL,
                    updated_at TEXT,
                    broker_order_id TEXT,
                    FOREIGN KEY (trade_id) REFERENCES trades(trade_id)
                );

                CREATE TABLE IF NOT EXISTS fills (
                    fill_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    fill_price REAL NOT NULL,
                    fill_quantity INTEGER NOT NULL,
                    fill_time TEXT NOT NULL,
                    broker_fill_id TEXT,
                    FOREIGN KEY (order_id) REFERENCES orders(order_id)
                );

                -- Positions and P&L snapshots
                CREATE TABLE IF NOT EXISTS position_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    run_id TEXT,
                    positions_json TEXT NOT NULL,  -- JSON array of open positions
                    equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    unrealized_pnl REAL,
                    realized_pnl REAL,
                    FOREIGN KEY (run_id) REFERENCES backtest_runs(run_id)
                );

                -- Daily reconciliation
                CREATE TABLE IF NOT EXISTS reconciliation (
                    date TEXT PRIMARY KEY,
                    run_id TEXT,
                    expected_positions_json TEXT,
                    actual_positions_json TEXT,
                    expected_cash REAL,
                    actual_cash REAL,
                    position_match INTEGER,  -- 0/1
                    cash_match INTEGER,  -- 0/1
                    discrepancies_json TEXT,
                    reconciled_at TEXT,
                    FOREIGN KEY (run_id) REFERENCES backtest_runs(run_id)
                );

                -- Indexes
                CREATE INDEX IF NOT EXISTS idx_ideas_status ON ideas(status);
                CREATE INDEX IF NOT EXISTS idx_backtest_idea ON backtest_runs(idea_id);
                CREATE INDEX IF NOT EXISTS idx_trades_run ON trades(run_id);
                CREATE INDEX IF NOT EXISTS idx_trades_date ON trades(entry_date);
                CREATE INDEX IF NOT EXISTS idx_orders_trade ON orders(trade_id);
                CREATE INDEX IF NOT EXISTS idx_reconciliation_date ON reconciliation(date);
            """)

    @contextmanager
    def _get_conn(self):
        """Get database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # --- Ideas ---
    def save_idea(
        self,
        idea_id: str,
        spec_hash: str,
        spec_version: int,
        spec_json: dict,
        source: str,
        regime_tags: list[str] | None = None,
        notes: str = "",
    ) -> None:
        """Save a new idea."""
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ideas
                (idea_id, created_at, source, spec_hash, spec_version, spec_json, status, regime_tags, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    idea_id,
                    datetime.now().isoformat(),
                    source,
                    spec_hash,
                    spec_version,
                    json.dumps(spec_json),
                    "proposed",
                    json.dumps(regime_tags or []),
                    notes,
                ),
            )

    def get_idea(self, idea_id: str) -> dict | None:
        """Get idea by ID."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM ideas WHERE idea_id = ?", (idea_id,)).fetchone()
            return dict(row) if row else None

    def update_idea_status(self, idea_id: str, status: str) -> None:
        """Update idea status."""
        with self._get_conn() as conn:
            conn.execute("UPDATE ideas SET status = ? WHERE idea_id = ?", (status, idea_id))

    def list_ideas(self, status: str | None = None) -> list[dict]:
        """List ideas, optionally filtered by status."""
        with self._get_conn() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM ideas WHERE status = ? ORDER BY created_at DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM ideas ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    # --- Backtest Runs ---
    def save_backtest_run(
        self,
        run_id: str,
        idea_id: str,
        spec_hash: str,
        data_start: date,
        data_end: date,
        era_rules: list[str],
        config_hash: str,
        random_seed: int,
    ) -> None:
        """Save a new backtest run."""
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO backtest_runs
                (run_id, idea_id, spec_hash, created_at, data_start, data_end,
                 era_rules, config_hash, random_seed, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    run_id,
                    idea_id,
                    spec_hash,
                    datetime.now().isoformat(),
                    data_start.isoformat(),
                    data_end.isoformat(),
                    json.dumps(era_rules),
                    config_hash,
                    random_seed,
                    "running",
                ),
            )

    def complete_backtest_run(
        self,
        run_id: str,
        metrics: dict,
        trades: list,
        equity_curve: list,
        status: str = "completed",
        error_message: str = "",
    ) -> None:
        """Mark backtest run as completed."""
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE backtest_runs
                SET status = ?, metrics_json = ?, trades_json = ?,
                    equity_curve_json = ?, error_message = ?
                WHERE run_id = ?
            """,
                (
                    status,
                    json.dumps(metrics),
                    json.dumps(trades),
                    json.dumps(equity_curve),
                    error_message,
                    run_id,
                ),
            )

    def get_backtest_run(self, run_id: str) -> dict | None:
        """Get backtest run by ID."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM backtest_runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    # --- Validation Results ---
    def save_validation_results(self, run_id: str, results: dict) -> None:
        """Save validation battery results."""
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO validation_results
                (run_id, walk_forward_json, deflated_sharpe, pbo,
                 null_test_json, cross_check_json, stress_tests_json,
                 sensitivity_tests_json, gate_r1_passed, gate_r1_details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    run_id,
                    json.dumps(results.get("walk_forward")),
                    results.get("deflated_sharpe"),
                    results.get("pbo"),
                    json.dumps(results.get("null_test")),
                    json.dumps(results.get("cross_check")),
                    json.dumps(results.get("stress_tests")),
                    json.dumps(results.get("sensitivity_tests")),
                    int(results.get("gate_r1_passed", False)),
                    json.dumps(results.get("gate_r1_details")),
                ),
            )

    # --- Trades ---
    def save_trade(
        self,
        trade_id: str,
        run_id: str,
        idea_id: str,
        spec_hash: str,
        entry_date: date,
        entry_time: datetime,
        symbol: str,
        legs: list,
        regime_tag: str,
        dte_at_entry: int,
    ) -> None:
        """Save a new trade."""
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO trades
                (trade_id, run_id, idea_id, spec_hash, entry_date, entry_time,
                 symbol, legs_json, regime_tag, dte_at_entry, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    trade_id,
                    run_id,
                    idea_id,
                    spec_hash,
                    entry_date.isoformat(),
                    entry_time.isoformat(),
                    symbol,
                    json.dumps(legs),
                    regime_tag,
                    dte_at_entry,
                    "open",
                ),
            )

    def close_trade(
        self,
        trade_id: str,
        exit_date: date,
        exit_time: datetime,
        exit_reason: str,
        net_pnl: float,
        gross_pnl: float,
        total_costs: float,
        total_slippage: float,
        days_held: int,
        max_adverse: float,
        max_favorable: float,
    ) -> None:
        """Close a trade with P&L."""
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE trades
                SET exit_date = ?, exit_time = ?, exit_reason = ?,
                    net_pnl = ?, gross_pnl = ?, total_costs = ?,
                    total_slippage = ?, days_held = ?,
                    max_adverse = ?, max_favorable = ?, status = 'closed'
                WHERE trade_id = ?
            """,
                (
                    exit_date.isoformat(),
                    exit_time.isoformat(),
                    exit_reason,
                    net_pnl,
                    gross_pnl,
                    total_costs,
                    total_slippage,
                    days_held,
                    max_adverse,
                    max_favorable,
                    trade_id,
                ),
            )

    # --- Orders ---
    def save_order(
        self,
        order_id: str,
        trade_id: str,
        leg_symbol: str,
        side: str,
        quantity: int,
        order_type: str,
        price: float | None = None,
        trigger_price: float | None = None,
    ) -> None:
        """Save a new order."""
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO orders
                (order_id, trade_id, leg_symbol, side, quantity, order_type,
                 price, trigger_price, status, placed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    order_id,
                    trade_id,
                    leg_symbol,
                    side,
                    quantity,
                    order_type,
                    price,
                    trigger_price,
                    "pending",
                    datetime.now().isoformat(),
                ),
            )

    def update_order(
        self,
        order_id: str,
        status: str,
        broker_order_id: str = "",
        filled_price: float | None = None,
        filled_quantity: int | None = None,
    ) -> None:
        """Update order status."""
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE orders
                SET status = ?, broker_order_id = ?, updated_at = ?
                WHERE order_id = ?
            """,
                (status, broker_order_id, datetime.now().isoformat(), order_id),
            )

            if filled_price is not None and filled_quantity is not None:
                conn.execute(
                    """
                    INSERT INTO fills (fill_id, order_id, fill_price, fill_quantity, fill_time)
                    VALUES (?, ?, ?, ?, ?)
                """,
                    (
                        f"{order_id}_fill_{int(datetime.now().timestamp())}",
                        order_id,
                        filled_price,
                        filled_quantity,
                        datetime.now().isoformat(),
                    ),
                )

    # --- Reconciliation ---
    def save_reconciliation(
        self,
        d: date,
        run_id: str,
        expected_positions: list,
        actual_positions: list,
        expected_cash: float,
        actual_cash: float,
        discrepancies: list,
    ) -> None:
        """Save daily reconciliation."""
        position_match = 1 if expected_positions == actual_positions else 0
        cash_match = 1 if abs(expected_cash - actual_cash) < 0.01 else 0

        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO reconciliation
                (date, run_id, expected_positions_json, actual_positions_json,
                 expected_cash, actual_cash, position_match, cash_match,
                 discrepancies_json, reconciled_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    d.isoformat(),
                    run_id,
                    json.dumps(expected_positions),
                    json.dumps(actual_positions),
                    expected_cash,
                    actual_cash,
                    position_match,
                    cash_match,
                    json.dumps(discrepancies),
                    datetime.now().isoformat(),
                ),
            )

    # --- Parquet Helpers ---
    def write_partitioned_parquet(
        self, df: pd.DataFrame, partition_dir: Path, partition_cols: list[str]
    ) -> int:
        """Write DataFrame to partitioned Parquet.

        Args:
            df: DataFrame to write
            partition_dir: Base directory for partitions
            partition_cols: Columns to partition by

        Returns:
            Number of rows written
        """
        if df.empty:
            return 0

        partition_dir.mkdir(parents=True, exist_ok=True)
        rows_written = 0

        grouped = df.groupby(partition_cols)
        for keys, group in grouped:
            # Build partition path
            path_parts = []
            for col, val in zip(
                partition_cols, keys if isinstance(keys, tuple) else (keys,), strict=False
            ):
                safe_val = str(val).replace("/", "_").replace(" ", "_")
                path_parts.append(f"{col}={safe_val}")

            partition_path = partition_dir.joinpath(*path_parts)
            partition_path.mkdir(parents=True, exist_ok=True)

            # Use first partition column as filename
            file_name = (
                f"{partition_cols[0]}={keys[0] if isinstance(keys, tuple) else keys}.parquet"
            )
            file_path = partition_path / file_name

            # Prepare data (drop partition columns)
            write_cols = [c for c in group.columns if c not in partition_cols]
            write_df = group[write_cols].copy()

            if file_path.exists():
                try:
                    existing = pd.read_parquet(file_path)
                    combined = pd.concat([existing, write_df], ignore_index=True)
                    # Deduplicate on timestamp if present
                    if "timestamp" in combined.columns:
                        combined = combined.drop_duplicates(subset=["timestamp"], keep="last")
                    combined.to_parquet(file_path, index=False)
                    rows_written += len(combined) - len(existing)
                except Exception:
                    write_df.to_parquet(file_path, index=False)
                    rows_written += len(write_df)
            else:
                write_df.to_parquet(file_path, index=False)
                rows_written += len(write_df)

        return rows_written

    def read_partition(
        self, partition_dir: Path, filters: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Read partitioned Parquet with optional filters."""
        if not partition_dir.exists():
            return pd.DataFrame()

        # Find all parquet files
        files = list(partition_dir.rglob("*.parquet"))
        if not files:
            return pd.DataFrame()

        dfs = []
        for f in files:
            try:
                df = pd.read_parquet(f)
                dfs.append(df)
            except Exception:
                continue

        if not dfs:
            return pd.DataFrame()

        result = pd.concat(dfs, ignore_index=True)

        # Apply filters
        if filters:
            for col, val in filters.items():
                if col in result.columns:
                    if isinstance(val, (list, tuple)):
                        result = result[result[col].isin(val)]
                    else:
                        result = result[result[col] == val]

        return result

    def read_option_chain(self, underlying: str, trade_date: date, expiry: date) -> dict[str, dict]:
        """Read option chain from partitioned parquet storage.

        Args:
            underlying: Underlying symbol (e.g., "NIFTY", "BANKNIFTY")
            trade_date: Date of the snapshot (trade date)
            expiry: Option expiry date

        Returns:
            Dict keyed by canonical leg_key (strike_int_CE/PE_expiry_iso) with
            fields: strike, option_type, expiry, bid, ask, last, oi, volume,
            iv, delta, gamma, theta, vega. Returns empty dict if no data found.
        """
        # Partition path: option_chains/date=YYYY-MM-DD/expiry=YYYY-MM-DD/
        date_dir = self.option_chains_dir / f"date={trade_date.isoformat()}"
        expiry_dir = date_dir / f"expiry={expiry.isoformat()}"

        if not expiry_dir.exists():
            return {}

        # Read all strike parquet files
        strike_files = list(expiry_dir.rglob("strike=*.parquet"))
        if not strike_files:
            return {}

        dfs = []
        for f in strike_files:
            try:
                df = pd.read_parquet(f)
                dfs.append(df)
            except Exception:
                continue

        if not dfs:
            return {}

        result_df = pd.concat(dfs, ignore_index=True)

        # Filter by underlying if column exists
        if "underlying" in result_df.columns and underlying:
            # The collector stores underlying as "NSE:NIFTY50-INDEX" or "NSE:NIFTYBANK-INDEX"
            # Map short names to the collector's format for exact matching
            underlying_map = {
                "NIFTY": "NSE:NIFTY50-INDEX",
                "BANKNIFTY": "NSE:NIFTYBANK-INDEX",
                "FINNIFTY": "NSE:NIFTYFIN-INDEX",
            }
            search_term = underlying_map.get(underlying.strip().upper(), underlying.strip().upper())
            mask = result_df["underlying"] == search_term
            result_df = result_df[mask]
        elif "underlying" not in result_df.columns and underlying:
            # Underlying filter requested but column missing — log once and return empty
            logger.debug("Underlying column missing from option chain data; returning empty")
            return {}

        if result_df.empty:
            return {}

        # Validate required columns before processing
        required_cols = {"strike", "option_type"}
        if not required_cols.issubset(result_df.columns):
            missing = required_cols - set(result_df.columns)
            logger.warning("Skipping option chain data missing required columns: %s", missing)
            return {}

        # Take the latest snapshot per strike/option_type (by timestamp)
        if "timestamp" in result_df.columns:
            result_df = result_df.sort_values("timestamp").drop_duplicates(
                subset=["strike", "option_type"], keep="last"
            )

        # Build canonical chain dict
        chain: dict[str, dict] = {}
        for _, row in result_df.iterrows():
            strike = float(row["strike"])
            option_type = str(row["option_type"])
            key = leg_key(strike, option_type, expiry)

            chain[key] = {
                "strike": strike,
                "option_type": option_type,
                "expiry": expiry,
                "bid": float(row.get("bid", 0.0)),
                "ask": float(row.get("ask", 0.0)),
                "last": float(row.get("ltp", 0.0)),
                "oi": float(row.get("oi", 0.0)),
                "volume": float(row.get("volume", 0.0)),
                "iv": float(row.get("iv", 0.0)),
                "delta": float(row.get("delta", 0.0)),
                "gamma": float(row.get("gamma", 0.0)),
                "theta": float(row.get("theta", 0.0)),
                "vega": float(row.get("vega", 0.0)),
            }

        return chain


# Convenience functions
def get_storage(base_dir: str = "data") -> StorageManager:
    """Get storage manager instance."""
    return StorageManager(base_dir)


def init_storage(base_dir: str = "data") -> StorageManager:
    """Initialize storage layer."""
    return StorageManager(base_dir)


if __name__ == "__main__":
    # Quick test
    storage = init_storage("data")
    print("Storage initialized")
    print(f"DB: {storage.db_path}")
    print(f"Dirs: {[d for d in storage.base_dir.iterdir() if d.is_dir()]}")

    # Test idea save
    idea_id = "test_idea_001"
    storage.save_idea(idea_id, "hash123", 1, {"name": "test"}, "human", ["trend_up"], "Test idea")
    idea = storage.get_idea(idea_id)
    print(f"Idea: {idea}")

    # Test backtest run
    run_id = "test_run_001"
    storage.save_backtest_run(
        run_id,
        idea_id,
        "hash123",
        date(2026, 1, 1),
        date(2026, 1, 31),
        ["era_2026"],
        "config_hash",
        42,
    )
    storage.complete_backtest_run(run_id, {"net_expectancy": 100.0}, [], [])
    run = storage.get_backtest_run(run_id)
    print(f"Run: {run}")

    print("Storage test passed!")
