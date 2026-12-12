"""Tests for atlas.backtest engine determinism and cost model.

Uses the mock data adapter only (no live data, no daily_market_scan).
"""

from __future__ import annotations

from datetime import date, datetime

from atlas.backtest.data_adapter import (
    BacktestDataAdapter,
    create_backtest_adapter,
    make_data_loader,
)
from atlas.backtest.engine import (
    DEFAULT_COST_CONFIG,
    BacktestEngine,
    CostConfig,
    Position,
    calculate_slippage,
    calculate_trade_costs,
    get_era_rule,
    leg_key,
)
from atlas.quant.strategy_spec import (
    LegSpec,
    OptionType,
    OrderType,
    StrategyFamily,
    StrategySpec,
)


def make_spec(name: str = "det_bull_spread", expiry: date = date(2026, 1, 13)) -> StrategySpec:
    return StrategySpec(
        name=name,
        version=1,
        family=StrategyFamily.DEBIT_SPREAD,
        setup="deterministic test setup",
        legs=[
            LegSpec(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=expiry,
                action="BUY",
                quantity=1,
                target_delta=0.40,
                selection_rule="delta",
            ),
            LegSpec(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=expiry,
                action="SELL",
                quantity=1,
                target_delta=0.20,
                selection_rule="delta",
            ),
        ],
        exit_target_pct=0.60,
        stop_loss_pct=0.50,
        stop_type=OrderType.SL,
        time_exit_dte=2,
        time_exit_max_days=5,
        risk_per_trade_pct=0.01,
        max_concurrent_trades=3,
        regime_tags=["era_2026_jan_onward"],
        created_by="test",
    )


def make_engine(spec: StrategySpec, seed: int = 42) -> BacktestEngine:
    """Build a BacktestEngine wired to the mock data adapter."""
    adapter = create_backtest_adapter(use_mock=True)
    loader = make_data_loader(adapter)
    return BacktestEngine(
        spec,
        loader,
        cost_config=DEFAULT_COST_CONFIG,
        initial_capital=1_000_000,
        random_seed=seed,
    )


class TestBacktestCostModelDeterminism:
    def test_calculate_trade_costs_is_deterministic(self):
        c1 = calculate_trade_costs("BUY", 1, 100.0, 65)
        c2 = calculate_trade_costs("BUY", 1, 100.0, 65)
        assert c1 == c2

    def test_calculate_trade_costs_normalizes_negative_premium(self):
        negative = calculate_trade_costs("BUY", 1, -150.15, 65)
        positive = calculate_trade_costs("BUY", 1, 150.15, 65)
        assert negative == positive
        assert negative["notional"] > 0
        assert negative["total"] > 0

    def test_calculate_trade_costs_keys_and_values(self):
        c = calculate_trade_costs("BUY", 1, 100.0, 65)
        expected_keys = {
            "brokerage",
            "stt",
            "exchange",
            "sebi",
            "stamp_duty",
            "gst",
            "total",
            "notional",
        }
        assert set(c) == expected_keys
        assert c["notional"] == 100.0 * 65 * 1
        assert c["total"] > 0
        # BUY side: stamp duty applies, STT does not
        assert c["stamp_duty"] > 0
        assert c["stt"] == 0.0

    def test_calculate_trade_costs_sell_side_differs(self):
        buy = calculate_trade_costs("BUY", 1, 100.0, 65)
        sell = calculate_trade_costs("SELL", 1, 100.0, 65)
        assert sell["stt"] > 0
        assert buy["stt"] == 0.0
        assert sell["stamp_duty"] == 0.0
        assert buy["stamp_duty"] > 0

    def test_calculate_slippage_is_deterministic(self):
        s1 = calculate_slippage(100.0, 65, 1, 10.0, "BUY")
        s2 = calculate_slippage(100.0, 65, 1, 10.0, "BUY")
        assert s1 == s2
        assert s1 == 100.0 * 65 * (10.0 / 10000.0)

    def test_cost_config_defaults_are_stable(self):
        cfg = DEFAULT_COST_CONFIG
        assert isinstance(cfg, CostConfig)
        assert cfg.brokerage_per_lot == 20.0
        assert cfg.slippage_bps_per_side == 10.0


class TestBacktestEngineDeterminism:
    def test_same_input_produces_same_output(self):
        spec = make_spec()
        start, end = date(2026, 1, 1), date(2026, 1, 31)

        r1 = make_engine(spec, seed=42).run(start, end)
        r2 = make_engine(spec, seed=42).run(start, end)

        # run_id (uuid4) and timestamp (datetime.now) are intentionally
        # non-deterministic; exclude them from comparison.
        assert r1.data_start == r2.data_start == start
        assert r1.data_end == r2.data_end == end
        assert r1.era_rules_used == r2.era_rules_used
        assert r1.config_hash == r2.config_hash
        assert r1.metrics == r2.metrics
        assert r1.trades == r2.trades
        assert r1.equity_curve == r2.equity_curve
        assert r1.spec.name == r2.spec.name == spec.name

    def test_same_seed_is_repeatable_across_instances(self):
        spec = make_spec()
        start, end = date(2026, 1, 1), date(2026, 2, 28)

        ra = make_engine(spec, seed=7).run(start, end)
        rb = make_engine(spec, seed=7).run(start, end)
        assert ra.equity_curve == rb.equity_curve
        assert ra.metrics == rb.metrics
        assert len(ra.trades) == len(rb.trades)

    def test_engine_uses_mock_adapter_no_live_data(self):
        spec = make_spec()
        result = make_engine(spec, seed=42).run(date(2026, 1, 1), date(2026, 1, 31))
        # Mock adapter produces underlying bars; engine runs without live feeds.
        assert result is not None
        assert result.data_start == date(2026, 1, 1)
        assert result.data_end == date(2026, 1, 31)
        assert result.trades, "mock adapter should exercise the complete entry/exit path"
        assert result.metrics["total_trades"] == len(result.trades)


class TestBacktestEraBoundary:
    def test_era_rule_by_date(self):
        pre = get_era_rule(date(2024, 10, 1))
        assert pre.name == "pre_2024_nov"
        assert pre.lot_size == 75
        assert pre.weekly_expiry_weekday == 3  # Thursday

        new = get_era_rule(date(2026, 1, 15))
        assert new.name == "2026_jan_onward"
        assert new.lot_size == 65  # lot cut from 75 to 65
        assert new.weekly_expiry_weekday == 1  # Tuesday

    def test_era_boundary_no_cross_era_leakage(self):
        """Lot size switches exactly at the era boundary
        (2025_sep_to_2025_dec ends 2025-12-30; 2026_jan_onward starts
        2026-01-01); no date carries the wrong era's lot size."""
        for d in [date(2025, 12, 29), date(2025, 12, 30)]:
            rule = get_era_rule(d)
            assert rule.name == "2025_sep_to_2025_dec"
            assert rule.lot_size == 75
        for d in [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 15)]:
            rule = get_era_rule(d)
            assert rule.name == "2026_jan_onward"
            assert rule.lot_size == 65
        # The lot size never bleeds across the boundary.
        assert get_era_rule(date(2025, 12, 30)).lot_size == 75
        assert get_era_rule(date(2026, 1, 1)).lot_size == 65

    def test_backtest_era_rules_used_spans_boundary(self):
        spec = make_spec()
        start, end = date(2025, 12, 29), date(2026, 1, 5)
        result = make_engine(spec, seed=42).run(start, end)
        assert "2025_sep_to_2025_dec" in result.era_rules_used
        assert "2026_jan_onward" in result.era_rules_used

    def test_regime_tag_reflects_entry_era(self):
        """Each trade's regime_tag is tagged with the era of its entry date
        (no cross-era leakage into regime tags)."""
        spec = make_spec()
        result = make_engine(spec, seed=42).run(date(2025, 12, 29), date(2026, 1, 5))
        assert result.trades, "regime assertions must execute against a real trade"
        for trade in result.trades:
            era_name = get_era_rule(trade.entry_date).name
            assert trade.regime_tag.startswith(f"era_{era_name}_")

    def test_mock_adapter_entry_and_exit_data_are_consumed(self):
        """The engine must create and close trades from adapter chain data."""
        spec = make_spec()
        result = make_engine(spec).run(date(2026, 1, 1), date(2026, 1, 31))

        assert result.trades
        assert all(trade.legs for trade in result.trades)
        assert {trade.exit_reason for trade in result.trades} & {"target", "stop", "time"}


class TestBacktestMockAdapterFeatures:
    def test_mock_underlying_bars_are_weekday_only(self):
        adapter = create_backtest_adapter(use_mock=True)
        bars = adapter.load_underlying_bars("NIFTY", "1d", date(2026, 1, 1), date(2026, 1, 10))
        assert len(bars) > 0
        for bar in bars:
            assert bar.timestamp.weekday() < 5  # Mon-Fri only
            assert bar.symbol == "NIFTY"
            assert bar.high >= bar.low

    def test_mock_option_chain_has_atm_contract(self):
        adapter = create_backtest_adapter(use_mock=True)
        chain = adapter.load_option_chain("NIFTY", date(2026, 1, 13), date(2026, 1, 5))
        assert len(chain) > 0
        # New canonical key format includes expiry
        assert "24000_CE_2026-01-13" in chain
        c = chain["24000_CE_2026-01-13"]
        assert c["bid"] > 0
        assert c["ask"] > c["bid"]
        assert c["option_type"] == "CE"


class TestBacktestRegimeForwardOnly:
    """Tests for the forward-only regime tagging guarantee (issue #97)."""

    def _make_test_engine(self, spec: StrategySpec, trade_date: date) -> BacktestEngine:
        """Create an engine with mocks to reach the regime logic."""
        engine = make_engine(spec, seed=42)
        # Set era_rule (normally set in run())
        engine.era_rule = get_era_rule(trade_date)
        # Mock entry prices so the flow continues past the early return
        engine._get_entry_prices = lambda legs, trade_date: {
            f"{leg.strike}_{leg.option_type.value}": 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, trade_date: True
        return engine

    def test_process_entries_skips_when_trade_date_missing(self):
        """_process_entries should skip entry when trade date not in bars,
        recording a 'no_bar_for_trade_date' skip reason.

        We mock _get_entry_prices to return valid prices so the flow reaches
        the regime logic (the real stub returns {}, causing early return).
        """
        spec = make_spec()
        trade_date = date(2026, 1, 12)  # Monday, not in bars (bars go to Jan 10)
        engine = self._make_test_engine(spec, trade_date)

        # Load bars for Jan 1-10, 2026 (Mon-Fri)
        adapter = create_backtest_adapter(use_mock=True)
        loader = make_data_loader(adapter)
        bars = loader("NIFTY", "1d", date(2026, 1, 1), date(2026, 1, 10))

        engine._process_entries(trade_date, "NIFTY", bars)

        # Should have recorded a skip, not entered a position
        assert len(engine.open_positions) == 0
        assert len(engine.skipped_entries) == 1
        skip = engine.skipped_entries[0]
        assert skip["reason"] == "no_bar_for_trade_date"
        assert skip["date"] == trade_date
        assert skip["symbol"] == "NIFTY"

    def test_process_entries_skips_when_bars_empty(self):
        """_process_entries should skip entry when bars list is empty."""
        spec = make_spec()
        trade_date = date(2026, 1, 5)
        engine = self._make_test_engine(spec, trade_date)

        bars: list = []
        engine._process_entries(trade_date, "NIFTY", bars)

        assert len(engine.open_positions) == 0
        assert len(engine.skipped_entries) == 1
        assert engine.skipped_entries[0]["reason"] == "no_bar_for_trade_date"

    def test_regime_tag_no_future_data_leakage(self):
        """Regime tag must be identical whether computed from bars up to
        trade_date or from bars that include later dates.

        This is the core regression test for issue #97: a later bar in the
        loaded series must not change the regime tag for an earlier trade.
        """
        spec = make_spec()
        engine = make_engine(spec, seed=42)

        adapter = create_backtest_adapter(use_mock=True)
        loader = make_data_loader(adapter)

        # Load bars for Jan 1-15, 2026 (includes days after trade_date)
        bars_full = loader("NIFTY", "1d", date(2026, 1, 1), date(2026, 1, 15))

        # Trade on Jan 5 (a Monday)
        trade_date = date(2026, 1, 5)

        # Find index of trade_date in full bars
        trade_idx = next(i for i, b in enumerate(bars_full) if b.timestamp.date() == trade_date)
        bars_up_to_trade = bars_full[: trade_idx + 1]

        # Compute regime tag with bars up to trade date only
        tag_up_to = engine._get_regime_tag(trade_date, bars_up_to_trade)

        # Compute regime tag with full bars (includes future bars)
        tag_full = engine._get_regime_tag(trade_date, bars_full)

        # They must be identical — no future data leakage
        assert tag_up_to == tag_full, (
            f"Regime tag leaked future data: up_to_trade={tag_up_to}, full={tag_full}"
        )

    def test_process_entries_clamps_to_last_bar_on_or_before_trade_date(self):
        """When trade date exists in bars, regime_bars must include only
        bars up to and including that date (not future bars)."""
        spec = make_spec()
        trade_date = date(2026, 1, 8)  # Thursday
        engine = self._make_test_engine(spec, trade_date)

        adapter = create_backtest_adapter(use_mock=True)
        loader = make_data_loader(adapter)

        # Load bars for Jan 1-15
        bars = loader("NIFTY", "1d", date(2026, 1, 1), date(2026, 1, 15))

        # Call _process_entries directly
        engine._process_entries(trade_date, "NIFTY", bars)

        # Should have entered a position (trade_date is in bars)
        assert len(engine.open_positions) == 1
        pos = engine.open_positions[0]

        # The regime tag should match what _get_regime_tag computes
        # with bars up to trade_date only
        trade_idx = next(i for i, b in enumerate(bars) if b.timestamp.date() == trade_date)
        bars_up_to = bars[: trade_idx + 1]
        expected_tag = engine._get_regime_tag(trade_date, bars_up_to)

        assert pos.regime_tag == expected_tag

    def test_load_option_chain_falls_back_when_storage_empty(self, tmp_path):
        """StorageManager.read_option_chain exists but returns empty for missing data (issue #72).

        load_option_chain must not crash; it should fall back to the mock chain
        and still return canonical keys when no stored data exists.
        """
        from atlas.quant.storage import StorageManager

        class _DummyCollector:
            pass

        adapter = BacktestDataAdapter(
            storage=StorageManager(base_dir=str(tmp_path / "storage")),
            option_chain_collector=_DummyCollector(),
            use_mock=False,
        )
        chain = adapter.load_option_chain("NIFTY", date(2026, 1, 13), date(2026, 1, 5))
        assert len(chain) > 0
        # Canonical key format (with expiry) is returned even via the fallback
        assert "24000_CE_2026-01-13" in chain
        c = chain["24000_CE_2026-01-13"]
        assert c["bid"] > 0
        assert c["ask"] > c["bid"]

    def test_load_option_chain_reads_from_storage_when_data_exists(self, tmp_path):
        """StorageManager.read_option_chain returns stored data with canonical keys (issue #72).

        When option chain data exists in partitioned parquet, the non-mock adapter
        path should read it and return chains keyed by canonical leg_key format.
        """
        from datetime import datetime

        import pandas as pd

        from atlas.quant.storage import StorageManager

        class _DummyCollector:
            pass

        storage = StorageManager(base_dir=str(tmp_path / "storage"))

        # Write test option chain data in collector format
        date_str = "2026-01-05"
        expiry_str = "2026-01-13"
        expiry_dir = storage.option_chains_dir / f"date={date_str}" / f"expiry={expiry_str}"
        expiry_dir.mkdir(parents=True, exist_ok=True)

        record = {
            "timestamp": [int(datetime(2026, 1, 5, 10, 0).timestamp() * 1000)],
            "timestamp_iso": ["2026-01-05T10:00:00+05:30"],
            "underlying": ["NSE:NIFTY50-INDEX"],
            "symbol": ["NSE:NIFTY26JAN24000CE"],
            "expiry": [expiry_str],
            "strike": [24000.0],
            "option_type": ["CE"],
            "bid": [150.0],
            "ask": [152.0],
            "bid_qty": [100],
            "ask_qty": [100],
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
        df = pd.DataFrame(record)
        strike_file = expiry_dir / "strike=24000.parquet"
        df.to_parquet(strike_file, index=False)

        adapter = BacktestDataAdapter(
            storage=storage,
            option_chain_collector=_DummyCollector(),
            use_mock=False,
        )
        chain = adapter.load_option_chain("NIFTY", date(2026, 1, 13), date(2026, 1, 5))

        # Should read from storage, not fall back to mock
        assert len(chain) == 1
        assert "24000_CE_2026-01-13" in chain
        c = chain["24000_CE_2026-01-13"]
        assert c["bid"] == 150.0
        assert c["ask"] == 152.0
        assert c["delta"] == 0.52
        assert c["strike"] == 24000.0
        assert c["option_type"] == "CE"
        assert c["expiry"] == date(2026, 1, 13)


class TestCanonicalKeyIntegration:
    """Test that the canonical key format works end-to-end from adapter to engine."""

    def test_adapter_chain_and_engine_lookup_match(self):
        """Verify that chain keys from adapter match engine's lookup keys.

        This is the core fix for issue #96: the adapter and engine now use
        the same canonical key format via leg_key().
        """
        adapter = create_backtest_adapter(use_mock=True)
        chain = adapter.load_option_chain("NIFTY", date(2026, 1, 13), date(2026, 1, 5))

        # Verify chain uses canonical keys with expiry
        assert "24000_CE_2026-01-13" in chain
        assert "24000_PE_2026-01-13" in chain
        assert "24100_CE_2026-01-13" in chain

        # Build a two-leg position like the issue describes
        spec = make_spec()
        engine = make_engine(spec, seed=42)
        engine.era_rule = get_era_rule(date(2026, 1, 5))

        # Create a position with the same legs as the spec
        pos = Position(
            spec=spec,
            entry_date=date(2026, 1, 5),
            entry_time=datetime(2026, 1, 5, 9, 15),
            legs=[
                {
                    "strike": 24100.0,
                    "option_type": "CE",
                    "action": "BUY",
                    "entry_price": 150.0,
                    "quantity": 1,
                    "expiry": date(2026, 1, 13),
                    "filled": True,
                },
                {
                    "strike": 24200.0,
                    "option_type": "CE",
                    "action": "SELL",
                    "entry_price": 100.0,
                    "quantity": 1,
                    "expiry": date(2026, 1, 13),
                    "filled": True,
                },
            ],
            net_debit=3250.0,
            max_profit=3250.0,
            max_loss=3250.0,
            stop_price=1625.0,
            target_price=5200.0,
            time_exit_date=date(2026, 1, 11),
            regime_tag="era_2026_jan_onward",
            leg_fill_status="both",
        )

        # Mock chain loading with prices CLOSE to entry prices so no
        # stop/target triggers on first check (old test used adapter's chain
        # which had very different prices, incorrectly triggering stop with
        # the new signed convention)
        mock_chain = {
            "24100_CE_2026-01-13": {"bid": 149, "ask": 151, "option_type": "CE"},  # mid ~150
            "24200_CE_2026-01-13": {"bid": 99, "ask": 101, "option_type": "CE"},  # mid ~100
        }
        engine._load_chain_for_position = lambda p, d: mock_chain

        # Check exit - this tests that the key lookup works
        # The position may not exit on first bar (no exit condition met yet),
        # but we can verify prices ARE found by checking internal logic
        chain_data = engine._load_chain_for_position(pos, date(2026, 1, 5))

        # Verify both leg keys are found in chain data using canonical format
        key1 = leg_key(24100.0, "CE", date(2026, 1, 13))
        key2 = leg_key(24200.0, "CE", date(2026, 1, 13))

        assert key1 in chain_data, f"Key {key1} should be in chain"
        assert key2 in chain_data, f"Key {key2} should be in chain"

        # Verify mid prices are valid (> 0)
        mid1 = (chain_data[key1].get("bid", 0) + chain_data[key1].get("ask", 0)) / 2
        mid2 = (chain_data[key2].get("bid", 0) + chain_data[key2].get("ask", 0)) / 2

        assert mid1 > 0, f"Mid price for {key1} should be > 0"
        assert mid2 > 0, f"Mid price for {key2} should be > 0"

        # Now test that _check_exit builds current_prices correctly (doesn't return empty)
        # We can't easily test the internal current_prices dict, but we can verify
        # that if an exit condition IS met, it works

        # Test close_position with these prices works
        exit_prices = {key1: mid1, key2: mid2}
        closed = engine._close_position(
            pos, "target", datetime(2026, 1, 10, 15, 30), exit_prices, 0.0
        )

        # Gross P&L should be zero (exited at entry prices with same sign convention)
        assert closed.gross_pnl == 0.0, "Gross P&L should be zero when exiting at entry prices"

        # Both legs should have contributed to exit
        assert len(closed.legs) == 2
        assert closed.legs[0]["filled"] is True
        assert closed.legs[1]["filled"] is True

        # Now test a time exit scenario on the time_exit_date
        result = engine._check_exit(pos, date(2026, 1, 11), "NIFTY")  # time_exit_date
        assert result is not None, "Time exit should trigger"
        exit_reason, exit_time, exit_prices, stop_fill_price = result
        assert exit_reason == "time"

        # Verify both legs have prices in exit_prices
        assert key1 in exit_prices
        assert key2 in exit_prices
        assert exit_prices[key1] > 0
        assert exit_prices[key2] > 0


class TestBacktestCreditSpreadExitSign:
    """Regression tests for issue #95: _check_exit sums all leg prices
    without the BUY/SELL sign, so credit spreads stop out immediately.

    These tests verify that current_value is computed with the correct
    sign convention (same as _close_position), so credit spread
    stop/target logic works correctly.
    """

    def make_credit_spread_position(self) -> tuple[Position, dict]:
        """Create a bear call credit spread position and chain data.

        Bear call spread: SELL 24100 CE @ 100, BUY 24200 CE @ 90
        Net debit = -10 (credit of 10 received)
        stop_price = abs(-10) * 1.5 = 15
        target_value = -10 - 0.6 * 10 = -16
        """
        spec = StrategySpec(
            name="test_bear_call_spread",
            version=1,
            family=StrategyFamily.CREDIT_SPREAD,
            setup="test setup",
            legs=[
                LegSpec(
                    option_type=OptionType.CALL,
                    strike=24100.0,
                    expiry=date(2026, 1, 13),
                    action="SELL",
                    quantity=1,
                ),
                LegSpec(
                    option_type=OptionType.CALL,
                    strike=24200.0,
                    expiry=date(2026, 1, 13),
                    action="BUY",
                    quantity=1,
                ),
            ],
            exit_target_pct=0.60,
            stop_loss_pct=0.50,
            stop_type=OrderType.SL,
            time_exit_dte=2,
            time_exit_max_days=5,
            risk_per_trade_pct=0.01,
            max_concurrent_trades=3,
            regime_tags=["era_2026_jan_onward"],
            created_by="test",
        )

        pos = Position(
            spec=spec,
            entry_date=date(2026, 1, 5),
            entry_time=datetime(2026, 1, 5, 9, 15),
            legs=[
                {
                    "strike": 24100.0,
                    "option_type": "CE",
                    "action": "SELL",
                    "entry_price": 100.0,  # Short leg: higher premium (lower strike)
                    "quantity": 1,
                    "expiry": date(2026, 1, 13),
                    "filled": True,
                },
                {
                    "strike": 24200.0,
                    "option_type": "CE",
                    "action": "BUY",
                    "entry_price": 90.0,  # Long leg: lower premium (higher strike)
                    "quantity": 1,
                    "expiry": date(2026, 1, 13),
                    "filled": True,
                },
            ],
            net_debit=-650.0,
            max_profit=650.0,
            max_loss=5850.0,
            # In net_debit convention (long - short):
            stop_price=-975.0,
            target_price=-260.0,
            time_exit_date=date(2026, 1, 11),
            regime_tag="era_2026_jan_onward",
            leg_fill_status="both",
        )

        # Chain data with prices at entry levels: short leg at 100, long leg at 90
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 99, "ask": 101, "option_type": "CE"},  # mid = 100
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},  # mid = 90
        }
        return pos, chain_data

    def make_debit_spread_position(self) -> tuple[Position, dict]:
        """Create a bull call debit spread position and chain data.

        Bull call spread: BUY 24100 CE @ 100, SELL 24200 CE @ 90
        Net debit = 10 (debit of 10 paid)
        stop_price = 10 * (1 - 0.5) = 5
        target_value = 10 + 0.6 * 10 = 16
        """
        spec = StrategySpec(
            name="test_bull_call_spread",
            version=1,
            family=StrategyFamily.DEBIT_SPREAD,
            setup="test setup",
            legs=[
                LegSpec(
                    option_type=OptionType.CALL,
                    strike=24100.0,
                    expiry=date(2026, 1, 13),
                    action="BUY",
                    quantity=1,
                ),
                LegSpec(
                    option_type=OptionType.CALL,
                    strike=24200.0,
                    expiry=date(2026, 1, 13),
                    action="SELL",
                    quantity=1,
                ),
            ],
            exit_target_pct=0.60,
            stop_loss_pct=0.50,
            stop_type=OrderType.SL,
            time_exit_dte=2,
            time_exit_max_days=5,
            risk_per_trade_pct=0.01,
            max_concurrent_trades=3,
            regime_tags=["era_2026_jan_onward"],
            created_by="test",
        )

        pos = Position(
            spec=spec,
            entry_date=date(2026, 1, 5),
            entry_time=datetime(2026, 1, 5, 9, 15),
            legs=[
                {
                    "strike": 24100.0,
                    "option_type": "CE",
                    "action": "BUY",
                    "entry_price": 100.0,
                    "quantity": 1,
                    "expiry": date(2026, 1, 13),
                    "filled": True,
                },
                {
                    "strike": 24200.0,
                    "option_type": "CE",
                    "action": "SELL",
                    "entry_price": 90.0,
                    "quantity": 1,
                    "expiry": date(2026, 1, 13),
                    "filled": True,
                },
            ],
            net_debit=650.0,
            max_profit=650.0,
            max_loss=650.0,
            stop_price=325.0,
            target_price=1040.0,
            time_exit_date=date(2026, 1, 11),
            regime_tag="era_2026_jan_onward",
            leg_fill_status="both",
        )

        # Chain data with prices: long leg at 100, short leg at 90
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 99, "ask": 101, "option_type": "CE"},
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},
        }
        return pos, chain_data

    def test_credit_spread_current_value_is_signed(self):
        """Credit spread current_value should be net market value (signed).

        Bear call spread: SELL 24100 CE @ 100, BUY 24200 CE @ 90
        Net debit = -10 (credit of 10 received)
        With prices at entry (100 and 90):
        - Short leg (SELL 24100): -100 (buying back costs cash, negative in net_debit convention)
        - Long leg (BUY 24200): +90 (selling returns cash, positive in net_debit convention)
        current_value = -100 + 90 = -10 (same as net_debit at entry)

        This is the correct signed convention. The OLD buggy code would
        compute 100 + 90 = 190 (unsigned sum), which incorrectly
        triggered the stop immediately.
        """
        pos, chain_data = self.make_credit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Mock chain loading
        engine._load_chain_for_position = lambda p, d: chain_data

        # Call _check_exit - should compute current_value with signs
        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")

        # Should NOT exit on stop (current_value=-10 > stop_price=-15 for credit)
        # Should NOT exit on target (current_value=-10 < target_price=-4 for credit)
        # Should return None (no exit)
        assert result is None, (
            f"Credit spread should not exit on first check with prices at entry levels. "
            f"Got exit_reason={result[0] if result else None}"
        )

    def test_credit_spread_stop_triggers_at_buyback_level(self):
        """Credit spread stop should trigger when current_value <= stop_price.

        Credit stop_price = -15 (net_debit convention: more negative = worse).
        Position starts at current_value = -10.
        Stop triggers when value drops to -15 or below (more negative).

        If short leg rises to 110, long leg stays at 90:
        current_value = -110 + 90 = -20 <= -15 -> STOP TRIGGERS
        """
        pos, _ = self.make_credit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Prices that make current_value = -20 (past stop of -15)
        # Short leg at 110, long leg at 90 -> -110 + 90 = -20
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 109, "ask": 111, "option_type": "CE"},
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},
        }
        engine._load_chain_for_position = lambda p, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger when value drops further"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"

    def test_credit_spread_target_triggers_when_value_drops(self):
        """Credit spread target should trigger when current_value >= target_price.

        Credit target_price = -4 (net_debit convention: closer to zero = better).
        Position starts at current_value = -10.
        Target triggers when value rises to -4 or above (closer to zero).

        If short leg drops to 90, long leg rises to 95:
        current_value = -90 + 95 = +5 >= -4 -> TARGET TRIGGERS
        """
        pos, _ = self.make_credit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Prices that make current_value = +5 (past target of -4)
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},  # short = 90
            "24200_CE_2026-01-13": {"bid": 94, "ask": 96, "option_type": "CE"},  # long = 95
        }
        engine._load_chain_for_position = lambda p, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Target should trigger when value rises toward zero"
        assert result[0] == "target", f"Expected target exit, got {result[0]}"

    def test_debit_spread_current_value_is_signed(self):
        """Debit spread current_value should be net market value (signed).

        Bull call spread: BUY 24100 CE @ 100, SELL 24200 CE @ 90
        Net debit = +10 (debit of 10 paid)
        With prices at entry (100 and 90):
        - Long leg (BUY 24100): +100 (selling returns cash, positive in net_debit convention)
        - Short leg (SELL 24200): -90 (buying back costs cash, negative in net_debit convention)
        current_value = +100 - 90 = +10 (same as net_debit at entry)

        Note: The OLD buggy code would compute 100 + 90 = 190 (unsigned sum),
        which incorrectly suppressed the stop test.
        """
        pos, chain_data = self.make_debit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        engine._load_chain_for_position = lambda p, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")

        # At entry prices: current_value = +100 - 90 = +10
        # Debit stop_price = 5, current_value (+10) > 5 -> NO STOP (correct, at entry)
        # Debit target_price = 16, current_value (+10) < 16 -> NO TARGET (correct, at entry)
        assert result is None, (
            f"Debit spread should not exit on first check with prices at entry levels. "
            f"Got exit_reason={result[0] if result else None}"
        )

    def test_debit_spread_stop_triggers_at_correct_level(self):
        """Debit spread stop should trigger when current_value <= stop_price.

        Debit stop_price = 5.
        Position starts at net_debit = +10.
        Stop triggers when value drops to 5 or below.

        If long leg drops to 60, short leg stays at 90:
        current_value = +60 - 90 = -30 <= 5 -> STOP TRIGGERS
        """
        pos, _ = self.make_debit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Prices that make current_value = -30 (past stop of 5)
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 59, "ask": 61, "option_type": "CE"},
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},
        }
        engine._load_chain_for_position = lambda p, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger when value drops"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"

    def test_debit_spread_target_triggers_when_value_rises(self):
        """Debit spread target should trigger when current_value >= target_price.

        Debit target_price = 16.
        Position starts at net_debit = +10.
        Target triggers when value rises to 16 or above.

        For a bull call spread (long lower strike, short higher strike),
        the position profits when the underlying rises, so the long leg gains
        more than the short leg. The spread width is 100 points (24200 - 24100).
        Max profit = width - debit = 100 - 10 = 90.
        Target = debit + 0.6 * max_profit = 10 + 54 = 64.

        But the position has target_price = 16 (simplified in test).
        With net_debit convention: current_value = +long - short
        At entry: +100 - 90 = +10
        Target triggers when current_value >= 16.

        If long leg rises to 115, short leg to 95:
        current_value = +115 - 95 = +20 >= 16 -> TARGET TRIGGERS
        """
        pos, _ = self.make_debit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Need current_value >= 16
        # +long - short >= 16
        # e.g., long=115, short=95 -> 115 - 95 = 20 >= 16 -> TARGET
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 114, "ask": 116, "option_type": "CE"},  # long = 115
            "24200_CE_2026-01-13": {"bid": 94, "ask": 96, "option_type": "CE"},  # short = 95
        }
        engine._load_chain_for_position = lambda p, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Target should trigger when spread widens enough"
        assert result[0] == "target", f"Expected target exit, got {result[0]}"

    def test_close_position_matches_check_exit_convention(self):
        """Verify _close_position uses the same sign convention as fixed _check_exit.

        This ensures the exit decision and P&L calculation are consistent.
        """
        pos, chain_data = self.make_credit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Use mid prices from chain
        mid1 = (
            chain_data["24100_CE_2026-01-13"]["bid"] + chain_data["24100_CE_2026-01-13"]["ask"]
        ) / 2  # 90
        mid2 = (
            chain_data["24200_CE_2026-01-13"]["bid"] + chain_data["24200_CE_2026-01-13"]["ask"]
        ) / 2  # 100

        exit_prices = {"24100_CE_2026-01-13": mid1, "24200_CE_2026-01-13": mid2}

        # Close position at entry prices
        closed = engine._close_position(
            pos, "target", datetime(2026, 1, 10, 15, 30), exit_prices, 0.0
        )

        # Gross P&L should be 0 (exited at entry prices)
        # exit_value = +mid1 - mid2 = +90 - 100 = -10
        # entry_value = net_debit * lot_size = -10 * 65 = -650
        # gross_pnl = exit_value * lot_size - entry_value = -10*65 - (-10*65) = 0
        assert closed.gross_pnl == 0.0, (
            f"Gross P&L should be 0 at entry prices, got {closed.gross_pnl}"
        )

    def test_credit_spread_legacy_positive_stop_price(self):
        """Legacy positive buy-back stop must not stop a credit spread at entry.

        Issue #95 repro builds a Position with net_debit=-10 and
        stop_price=15.0 (positive buy-back level, pre-fix convention).
        In the net_debit convention that level is -15, so at entry prices
        (V = 90 - 100 = -10) there is no exit, and the stop fires only
        once the spread widens past the buy-back level (V <= -15).
        """
        pos, chain_data = self.make_credit_spread_position()
        pos.stop_price = 975.0
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)
        engine._load_chain_for_position = lambda p, d: chain_data

        assert engine._check_exit(pos, date(2026, 1, 6), "NIFTY") is None

        widened = {
            "24100_CE_2026-01-13": {"bid": 109, "ask": 111, "option_type": "CE"},  # short 110
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},  # long 90
        }
        engine._load_chain_for_position = lambda p, d: widened
        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger past the buy-back level"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"

    def test_debit_spread_stop_at_exact_net_value(self):
        """Issue #95 debit example: long 50, short 45 -> net value 5.

        The unsigned sum (95) suppressed the stop; the signed value (5)
        must trigger a 5-point stop exactly at the boundary.
        """
        pos, _ = self.make_debit_spread_position()
        engine = make_engine(pos.spec, seed=42)
        engine.era_rule = get_era_rule(pos.entry_date)

        chain_data = {
            "24100_CE_2026-01-13": {"bid": 49, "ask": 51, "option_type": "CE"},  # long 50
            "24200_CE_2026-01-13": {"bid": 44, "ask": 46, "option_type": "CE"},  # short 45
        }
        engine._load_chain_for_position = lambda p, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger at net value 5"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"
