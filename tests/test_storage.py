"""Tests for atlas.quant.storage module."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from atlas.quant.storage import StorageManager


class TestStorageManagerOptionChain:
    """Tests for StorageManager.read_option_chain (issue #72)."""

    def test_read_option_chain_returns_empty_when_no_data(self, tmp_path):
        """read_option_chain returns empty dict when no data exists."""
        storage = StorageManager(base_dir=str(tmp_path))
        chain = storage.read_option_chain("NIFTY", date(2026, 1, 5), date(2026, 1, 13))
        assert chain == {}

    def test_read_option_chain_round_trip_preserves_canonical_keys(self, tmp_path):
        """read_option_chain reads stored data and returns canonical leg_key format."""
        storage = StorageManager(base_dir=str(tmp_path))

        # Write test option chain data in collector format
        date_str = "2026-01-05"
        expiry_str = "2026-01-13"
        expiry_dir = storage.option_chains_dir / f"date={date_str}" / f"expiry={expiry_str}"
        expiry_dir.mkdir(parents=True, exist_ok=True)

        # Write both CE and PE for same strike in one file (as collector does)
        record = {
            "timestamp": [
                int(datetime(2026, 1, 5, 10, 0).timestamp() * 1000),
                int(datetime(2026, 1, 5, 10, 0).timestamp() * 1000),
            ],
            "timestamp_iso": ["2026-01-05T10:00:00+05:30", "2026-01-05T10:00:00+05:30"],
            "underlying": ["NSE:NIFTY50-INDEX", "NSE:NIFTY50-INDEX"],
            "symbol": ["NSE:NIFTY26JAN24000CE", "NSE:NIFTY26JAN24000PE"],
            "expiry": [expiry_str, expiry_str],
            "strike": [24000.0, 24000.0],
            "option_type": ["CE", "PE"],
            "bid": [150.0, 80.0],
            "ask": [152.0, 82.0],
            "bid_qty": [100, 100],
            "ask_qty": [100, 100],
            "ltp": [151.0, 81.0],
            "iv": [0.18, 0.18],
            "delta": [0.52, -0.48],
            "gamma": [0.01, 0.01],
            "theta": [-5.0, -5.0],
            "vega": [12.0, 12.0],
            "oi": [50000, 50000],
            "volume": [10000, 10000],
            "underlying_price": [24000.0, 24000.0],
        }
        df = pd.DataFrame(record)
        strike_file = expiry_dir / "strike=24000.parquet"
        df.to_parquet(strike_file, index=False)

        # Read back
        chain = storage.read_option_chain("NIFTY", date(2026, 1, 5), date(2026, 1, 13))

        assert len(chain) == 2
        # Canonical keys with expiry
        assert "24000_CE_2026-01-13" in chain
        assert "24000_PE_2026-01-13" in chain

        ce = chain["24000_CE_2026-01-13"]
        assert ce["strike"] == 24000.0
        assert ce["option_type"] == "CE"
        assert ce["expiry"] == date(2026, 1, 13)
        assert ce["bid"] == 150.0
        assert ce["ask"] == 152.0
        assert ce["delta"] == 0.52

        pe = chain["24000_PE_2026-01-13"]
        assert pe["strike"] == 24000.0
        assert pe["option_type"] == "PE"
        assert pe["expiry"] == date(2026, 1, 13)
        assert pe["bid"] == 80.0
        assert pe["ask"] == 82.0
        assert pe["delta"] == -0.48

    def test_read_option_chain_filters_by_underlying(self, tmp_path):
        """read_option_chain filters by underlying symbol."""
        storage = StorageManager(base_dir=str(tmp_path))

        date_str = "2026-01-05"
        expiry_str = "2026-01-13"
        expiry_dir = storage.option_chains_dir / f"date={date_str}" / f"expiry={expiry_str}"
        expiry_dir.mkdir(parents=True, exist_ok=True)

        # Write NIFTY data
        record_nifty = {
            "timestamp": [int(datetime(2026, 1, 5, 10, 0).timestamp() * 1000)],
            "timestamp_iso": ["2026-01-05T10:00:00+05:30"],
            "underlying": ["NSE:NIFTY50-INDEX"],
            "symbol": ["NSE:NIFTY26JAN24000CE"],
            "expiry": [expiry_str],
            "strike": [24000.0],
            "option_type": ["CE"],
            "bid": [150.0],
            "ask": [152.0],
            "ltp": [151.0],
            "iv": [0.18],
            "delta": [0.52],
            "gamma": [0.01],
            "theta": [-5.0],
            "vega": [12.0],
            "oi": [50000],
            "volume": [10000],
            "underlying_price": [24000.0],
        }
        df_nifty = pd.DataFrame(record_nifty)
        strike_file = expiry_dir / "strike=24000.parquet"
        df_nifty.to_parquet(strike_file, index=False)

        # Write BANKNIFTY data in same directory
        record_bank = record_nifty.copy()
        record_bank["underlying"] = ["NSE:NIFTYBANK-INDEX"]
        record_bank["symbol"] = ["NSE:BANKNIFTY26JAN50000CE"]
        record_bank["strike"] = [50000.0]
        record_bank["bid"] = [200.0]
        record_bank["ask"] = [202.0]
        df_bank = pd.DataFrame(record_bank)
        strike_file_bank = expiry_dir / "strike=50000.parquet"
        df_bank.to_parquet(strike_file_bank, index=False)

        # Read NIFTY only (should match NIFTY50)
        chain_nifty = storage.read_option_chain("NIFTY", date(2026, 1, 5), date(2026, 1, 13))
        assert len(chain_nifty) == 1
        assert "24000_CE_2026-01-13" in chain_nifty
        assert chain_nifty["24000_CE_2026-01-13"]["bid"] == 150.0

        # Read BANKNIFTY only (should match NIFTYBANK)
        chain_bank = storage.read_option_chain("BANKNIFTY", date(2026, 1, 5), date(2026, 1, 13))
        assert len(chain_bank) == 1
        assert "50000_CE_2026-01-13" in chain_bank
        assert chain_bank["50000_CE_2026-01-13"]["bid"] == 200.0

    def test_read_option_chain_latest_snapshot_per_strike(self, tmp_path):
        """read_option_chain returns latest snapshot per strike/option_type."""
        storage = StorageManager(base_dir=str(tmp_path))

        date_str = "2026-01-05"
        expiry_str = "2026-01-13"
        expiry_dir = storage.option_chains_dir / f"date={date_str}" / f"expiry={expiry_str}"
        expiry_dir.mkdir(parents=True, exist_ok=True)

        # Write two snapshots for same strike, different timestamps
        record_early = {
            "timestamp": [int(datetime(2026, 1, 5, 9, 30).timestamp() * 1000)],
            "timestamp_iso": ["2026-01-05T09:30:00+05:30"],
            "underlying": ["NSE:NIFTY50-INDEX"],
            "symbol": ["NSE:NIFTY26JAN24000CE"],
            "expiry": [expiry_str],
            "strike": [24000.0],
            "option_type": ["CE"],
            "bid": [100.0],
            "ask": [102.0],
            "ltp": [101.0],
            "iv": [0.15],
            "delta": [0.40],
            "gamma": [0.01],
            "theta": [-4.0],
            "vega": [10.0],
            "oi": [40000],
            "volume": [5000],
            "underlying_price": [23900.0],
        }
        record_late = record_early.copy()
        record_late["timestamp"] = [int(datetime(2026, 1, 5, 14, 30).timestamp() * 1000)]
        record_late["timestamp_iso"] = ["2026-01-05T14:30:00+05:30"]
        record_late["bid"] = [150.0]
        record_late["ask"] = [152.0]
        record_late["ltp"] = [151.0]
        record_late["delta"] = [0.52]
        record_late["underlying_price"] = [24000.0]

        df_early = pd.DataFrame(record_early)
        df_late = pd.DataFrame(record_late)
        strike_file = expiry_dir / "strike=24000.parquet"
        # Write both to same file (simulating collector append)
        combined = pd.concat([df_early, df_late], ignore_index=True)
        combined.to_parquet(strike_file, index=False)

        chain = storage.read_option_chain("NIFTY", date(2026, 1, 5), date(2026, 1, 13))

        assert len(chain) == 1
        # Should get the LATEST snapshot (14:30)
        ce = chain["24000_CE_2026-01-13"]
        assert ce["bid"] == 150.0  # Late value
        assert ce["delta"] == 0.52  # Late value
