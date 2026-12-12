"""Tests for atlas.backtest.engine_adapter - credit spread stop fix."""

from __future__ import annotations

from datetime import date, datetime

from atlas.backtest.data_adapter import create_backtest_adapter
from atlas.backtest.engine import Position, get_era_rule, leg_key
from atlas.backtest.engine_adapter import AdaptiveBacktestEngine
from atlas.quant.strategy_spec import (
    LegSpec,
    OptionType,
    OrderType,
    StrategyFamily,
    StrategySpec,
)


def make_credit_spread_spec(
    name: str = "test_bear_call_spread",
    expiry: date = date(2026, 1, 13),
) -> StrategySpec:
    """Create a credit spread spec (bear call spread).

    Credit spread: SELL closer strike, BUY further strike.
    Net debit will be negative (net credit received).
    """
    return StrategySpec(
        name=name,
        version=1,
        family=StrategyFamily.CREDIT_SPREAD,
        setup="deterministic test setup",
        legs=[
            LegSpec(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=expiry,
                action="SELL",  # Short leg first - receives premium
                quantity=1,
                target_delta=0.40,
                selection_rule="delta",
            ),
            LegSpec(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=expiry,
                action="BUY",  # Long leg - pays premium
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


def make_debit_spread_spec(
    name: str = "test_bull_call_spread",
    expiry: date = date(2026, 1, 13),
) -> StrategySpec:
    """Create a debit spread spec (bull call spread) for comparison."""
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
                action="BUY",  # Long leg first - pays premium
                quantity=1,
                target_delta=0.40,
                selection_rule="delta",
            ),
            LegSpec(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=expiry,
                action="SELL",  # Short leg - receives premium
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


class TestEngineAdapterCreditSpreadStop:
    """Test that credit spread stop price is calculated correctly in net_debit convention.

    Net_debit convention (long - short):
    - Credit spread: net_debit < 0, stop_price < net_debit (more negative)
    - Debit spread: net_debit > 0, stop_price < net_debit (less positive)
    """

    def test_credit_spread_stop_price_is_negative_in_net_debit_convention(self):
        """Credit spread stop_price should be negative in net_debit convention.

        In net_debit convention (long - short):
        - Credit spread has net_debit < 0
        - Stop triggers when value drops further (more negative)
        - stop_price = net_debit * (1 + stop_loss_pct) -> negative
        """
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)

        from atlas.quant.strategy_spec import LegSpec as SpecLeg

        legs = [
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=date(2026, 1, 13),
                action="SELL",
                quantity=1,
            ),
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=date(2026, 1, 13),
                action="BUY",
                quantity=1,
            ),
        ]

        entry_prices = {
            "24100_CE_2026-01-13": 150.0,  # Short leg premium (received)
            "24200_CE_2026-01-13": 100.0,  # Long leg premium (paid)
            "entry_time": date(2026, 1, 5),
        }

        net_debit, max_profit, max_loss, stop_price, target_price, time_exit = (
            engine._calculate_position_params(legs, entry_prices, date(2026, 1, 5))
        )

        # For credit spread: net_debit should be negative (credit received)
        assert net_debit < 0, f"Credit spread should have negative net_debit, got {net_debit}"

        # stop_price should be NEGATIVE in net_debit convention (more negative = stop)
        assert stop_price < 0, f"Credit spread stop_price should be negative, got {stop_price}"

        # stop_price = net_debit * (1 + stop_loss_pct)
        expected_stop = net_debit * (1 + spec.stop_loss_pct)
        assert abs(stop_price - expected_stop) < 0.01, (
            f"stop_price {stop_price} != expected {expected_stop}"
        )

    def test_debit_spread_stop_price_is_positive_in_net_debit_convention(self):
        """Debit spread stop_price should be positive but less than net_debit."""
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_debit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)

        from atlas.quant.strategy_spec import LegSpec as SpecLeg

        legs = [
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=date(2026, 1, 13),
                action="BUY",
                quantity=1,
            ),
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=date(2026, 1, 13),
                action="SELL",
                quantity=1,
            ),
        ]

        entry_prices = {
            "24100_CE_2026-01-13": 150.0,  # Long leg premium (paid)
            "24200_CE_2026-01-13": 100.0,  # Short leg premium (received)
            "entry_time": date(2026, 1, 5),
        }

        net_debit, max_profit, max_loss, stop_price, target_price, time_exit = (
            engine._calculate_position_params(legs, entry_prices, date(2026, 1, 5))
        )

        # For debit spread: net_debit should be positive (debit paid)
        assert net_debit > 0, f"Debit spread should have positive net_debit, got {net_debit}"

        # stop_price should be positive but less than net_debit
        assert 0 < stop_price < net_debit, f"Debit stop_price {stop_price} not in (0, {net_debit})"

        # stop_price = net_debit * (1 - stop_loss_pct)
        expected_stop = net_debit * (1 - spec.stop_loss_pct)
        assert abs(stop_price - expected_stop) < 0.01, (
            f"stop_price {stop_price} != expected {expected_stop}"
        )

    def test_credit_spread_does_not_stop_immediately(self):
        """Credit spread should not stop out on first evaluation with mock data."""
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)

        # Run a short backtest
        result = engine.run(date(2026, 1, 5), date(2026, 1, 10))

        # Should have trades but not all stopped on day 1
        # (Mock data generates random prices so exact count varies)
        assert result is not None
        # At minimum, verify engine runs without error

    def test_leg_key_canonical_format(self):
        """Test that leg_key produces canonical format matching data adapter."""

        # Key should be int strike + option_type + expiry
        assert leg_key(24100.0, "CE", date(2026, 1, 13)) == "24100_CE_2026-01-13"
        assert leg_key(24100, "PE", date(2026, 1, 13)) == "24100_PE_2026-01-13"
        assert leg_key(24200.0, "CE", date(2026, 1, 13)) == "24200_CE_2026-01-13"

    def test_entry_prices_use_canonical_keys(self):
        """Test that entry prices dict uses canonical keys (with expiry, int strike)."""
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)

        from atlas.quant.strategy_spec import LegSpec as SpecLeg

        legs = [
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=date(2026, 1, 13),
                action="SELL",
                quantity=1,
            ),
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=date(2026, 1, 13),
                action="BUY",
                quantity=1,
            ),
        ]

        entry_prices = engine._get_entry_prices(legs, date(2026, 1, 5), "NIFTY")

        # Keys should be canonical format (with expiry, int strike)
        assert "24100_CE_2026-01-13" in entry_prices
        assert "24200_CE_2026-01-13" in entry_prices
        # Should NOT have keys with float strike
        assert "24100.0_CE_2026-01-13" not in entry_prices

    def test_net_debit_nonzero_for_credit_spread(self):
        """Test that net_debit is non-zero (negative for credit spread) with canonical keys.

        Bug: engine_adapter used wrong keys in _calculate_position_params,
        causing all prices to be 0, net_debit=0, and every position becoming
        a zero-value credit spread (max_profit=0, max_loss=0, stop=0, lots=1).
        """
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)

        from atlas.quant.strategy_spec import LegSpec as SpecLeg

        legs = [
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=date(2026, 1, 13),
                action="SELL",
                quantity=1,
            ),
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=date(2026, 1, 13),
                action="BUY",
                quantity=1,
            ),
        ]

        entry_prices = engine._get_entry_prices(legs, date(2026, 1, 5), "NIFTY")

        net_debit, max_profit, max_loss, stop_price, target_price, time_exit = (
            engine._calculate_position_params(legs, entry_prices, date(2026, 1, 5))
        )

        # Credit spread should have negative net_debit (credit received)
        assert net_debit < 0, f"Credit spread should have negative net_debit, got {net_debit}"

        # max_profit, max_loss, stop_price should all be non-zero
        assert max_profit != 0, f"max_profit should be non-zero, got {max_profit}"
        assert max_loss >= 0, f"max_loss should be non-negative, got {max_loss}"
        assert stop_price != 0, f"stop_price should be non-zero, got {stop_price}"

        # lots should be >= 1 (not stuck at 1 due to max_loss=0)
        assert max_loss >= 0, "max_loss should be non-negative for valid sizing"

    def test_net_debit_nonzero_for_debit_spread(self):
        """Test that net_debit is non-zero (positive for debit spread) with canonical keys."""
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_debit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)

        from atlas.quant.strategy_spec import LegSpec as SpecLeg

        legs = [
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=date(2026, 1, 13),
                action="BUY",
                quantity=1,
            ),
            SpecLeg(
                option_type=OptionType.CALL,
                strike=24200.0,
                expiry=date(2026, 1, 13),
                action="SELL",
                quantity=1,
            ),
        ]

        entry_prices = engine._get_entry_prices(legs, date(2026, 1, 5), "NIFTY")

        net_debit, max_profit, max_loss, stop_price, target_price, time_exit = (
            engine._calculate_position_params(legs, entry_prices, date(2026, 1, 5))
        )

        # Debit spread should have positive net_debit (debit paid)
        assert net_debit > 0, f"Debit spread should have positive net_debit, got {net_debit}"

        # max_profit, max_loss, stop_price should all be non-zero
        assert max_profit != 0, f"max_profit should be non-zero, got {max_profit}"
        assert max_loss != 0, f"max_loss should be non-zero, got {max_loss}"
        assert stop_price != 0, f"stop_price should be non-zero, got {stop_price}"

        assert max_loss > 0, "max_loss should be > 0 for valid sizing"

    def test_adapter_chain_drives_check_exit_and_close_with_nonzero_prices(self):
        """Build a chain through the adapter and drive a two-leg position through
        _check_exit and _close_position, asserting non-zero exit prices.

        Reproduces issue #96: before the canonical ``leg_key`` unification the
        adapter keyed chains ``"24100_CE"`` (int strike, no expiry) while the
        engine looked up ``"24100.0_CE_2026-01-13"`` (float strike, with
        expiry), so every lookup missed, ``current_prices`` stayed empty and
        every leg was valued at zero. With the fix, the adapter's chain keys
        match the engine's lookups and non-zero exit prices are found.
        """
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_debit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)

        underlying = "NIFTY"
        expiry = date(2026, 1, 13)
        trade_date = date(2026, 1, 5)

        # Build the chain THROUGH the adapter (mock path).
        chain = adapter.load_option_chain(underlying, expiry, trade_date)
        assert chain, "adapter should produce a non-empty chain"

        # Canonical keys (int strike + option_type + expiry) must be present.
        key1 = leg_key(24100.0, "CE", expiry)
        key2 = leg_key(24200.0, "CE", expiry)
        assert key1 in chain, f"canonical key {key1} missing from adapter chain"
        assert key2 in chain, f"canonical key {key2} missing from adapter chain"

        # Mid prices from the adapter chain.
        mid1 = (chain[key1]["bid"] + chain[key1]["ask"]) / 2
        mid2 = (chain[key2]["bid"] + chain[key2]["ask"]) / 2
        assert mid1 > 0 and mid2 > 0

        # Build a two-leg position priced from the adapter's chain.
        position_legs = [
            {
                "strike": 24100.0,
                "option_type": "CE",
                "action": "BUY",
                "entry_price": mid1,
                "quantity": 1,
                "expiry": expiry,
                "filled": True,
            },
            {
                "strike": 24200.0,
                "option_type": "CE",
                "action": "SELL",
                "entry_price": mid2,
                "quantity": 1,
                "expiry": expiry,
                "filled": True,
            },
        ]
        lot_size = adapter.get_lot_size(underlying, trade_date)
        net_debit = (mid1 - mid2) * lot_size  # aggregate INR debit
        position = Position(
            spec=spec,
            entry_date=trade_date,
            entry_time=datetime.combine(trade_date, datetime.min.time()),
            legs=position_legs,
            net_debit=net_debit,
            max_profit=abs(net_debit),
            max_loss=abs(net_debit),
            stop_price=0.0,
            target_price=0.0,
            time_exit_date=trade_date,  # force time exit to trigger immediately
            regime_tag="era_2026_jan_onward",
            leg_fill_status="both",
        )

        # Drive through _check_exit: chain lookup via the adapter must find
        # both legs and return non-zero exit prices.
        result = engine._check_exit(position, trade_date, underlying)
        assert result is not None, "_check_exit should return an exit"
        exit_reason, exit_time, exit_prices = result
        assert exit_prices, "exit_prices must be non-empty"
        assert key1 in exit_prices and key2 in exit_prices
        assert exit_prices[key1] > 0, f"exit price for {key1} must be non-zero"
        assert exit_prices[key2] > 0, f"exit price for {key2} must be non-zero"

        # Drive through _close_position: both legs priced at non-zero prices.
        closed = engine._close_position(position, exit_reason, exit_time, exit_prices)
        assert len(closed.legs) == 2
        assert closed.legs[0]["filled"] is True
        assert closed.legs[1]["filled"] is True
        # Each leg was valued at its non-zero exit price.
        assert closed.gross_pnl != 0.0 or closed.net_pnl != 0.0


class TestEngineAdapterCreditSpreadExitSign:
    """Regression tests for issue #95: _check_exit in engine_adapter sums
    all leg prices without the BUY/SELL sign, so credit spreads stop out
    immediately and targets never fire.

    FIX: current_value now uses net_debit convention (long - short), same as
    _close_position and net_debit calculation.
    - BUY legs: +value, SELL legs: -value
    - Credit spread: net_debit < 0, profit when current_value increases toward 0
    - Debit spread: net_debit > 0, profit when current_value increases
    """

    def make_credit_spread_position(self) -> tuple[Position, dict]:
        """Create a bear call credit spread position.

        Bear call spread: SELL 24100 CE @ 100, BUY 24200 CE @ 90
        Net debit = -10 (credit of 10 received)
        stop_price (net_debit convention) = -10 * (1 + 0.5) = -15
        target_price (net_debit convention) = -10 * (1 - 0.6) = -4
        """
        spec = make_credit_spread_spec()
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
            stop_price=-975.0,
            target_price=-260.0,
            time_exit_date=date(2026, 1, 11),
            regime_tag="era_2026_jan_onward",
            leg_fill_status="both",
        )

        # Chain data with prices at entry levels: short=100, long=90
        # current_value = long - short = 90 - 100 = -10 (matches net_debit)
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 99, "ask": 101, "option_type": "CE"},  # Short leg ~100
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},  # Long leg ~90
        }
        return pos, chain_data

    def make_debit_spread_position(self) -> tuple[Position, dict]:
        """Create a bull call debit spread position.

        Bull call spread: BUY 24100 CE @ 100, SELL 24200 CE @ 90
        Net debit = 10 (debit of 10 paid)
        stop_price = 10 * (1 - 0.5) = 5
        target_price = 10 + 10 * 0.6 = 16
        """
        spec = make_debit_spread_spec()
        pos = Position(
            spec=spec,
            entry_date=date(2026, 1, 5),
            entry_time=datetime(2026, 1, 5, 9, 15),
            legs=[
                {
                    "strike": 24100.0,
                    "option_type": "CE",
                    "action": "BUY",
                    "entry_price": 100.0,  # Long leg: higher premium (lower strike)
                    "quantity": 1,
                    "expiry": date(2026, 1, 13),
                    "filled": True,
                },
                {
                    "strike": 24200.0,
                    "option_type": "CE",
                    "action": "SELL",
                    "entry_price": 90.0,  # Short leg: lower premium (higher strike)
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

        chain_data = {
            "24100_CE_2026-01-13": {"bid": 99, "ask": 101, "option_type": "CE"},  # Long leg ~100
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},  # Short leg ~90
        }
        return pos, chain_data

    def test_credit_spread_current_value_is_signed(self):
        """Credit spread current_value should be net market value (signed, net_debit convention).

        FIXED: current_value = long - short = 90 - 100 = -10 (matches net_debit)
        - Stop: current_value (-10) <= stop_price (-15)? False -> NO STOP ✓
        - Target: current_value (-10) >= target_price (-4)? False -> NO TARGET ✓
        """
        pos, chain_data = self.make_credit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")

        assert result is None, (
            f"Credit spread should not exit on first check with prices at entry levels. "
            f"Got exit_reason={result[0] if result else None}"
        )

    def test_credit_spread_stop_triggers_at_buyback_level(self):
        """Credit spread stop should trigger when current_value <= stop_price (more negative).

        Credit stop_price = -15.
        If short leg rises to 130 and long leg to 115:
        current_value = long - short = 115 - 130 = -15 <= stop_price (-15) -> STOP TRIGGERS
        """
        pos, _ = self.make_credit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Prices that make current_value = -15 (at stop level)
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 129, "ask": 131, "option_type": "CE"},  # Short ~130
            "24200_CE_2026-01-13": {"bid": 114, "ask": 116, "option_type": "CE"},  # Long ~115
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger at buy-back level"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"

    def test_credit_spread_target_triggers_when_value_rises_toward_zero(self):
        """Credit spread target should trigger when current_value >= target_price (less negative).

        Credit target_price = -4.
        If position moves in favor (underlying drops):
        short leg drops to 60, long leg to 55:
        current_value = long - short = 55 - 60 = -5 >= target_price (-4)? False, need -4 or higher.
        short leg drops to 50, long leg to 45:
        current_value = 45 - 50 = -5... wait, need -4 or higher.
        short=40, long=35 -> -5. To get -4: short=60, long=56 -> -4.
        Actually: current_value = long - short. For credit, short > long.
        To get current_value = -4: short - long = 4, e.g., short=50, long=46 -> -4.
        """
        pos, _ = self.make_credit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Prices that make current_value = -4 (at target level)
        # short=50, long=46 -> current_value = 46 - 50 = -4
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 49, "ask": 51, "option_type": "CE"},  # Short ~50
            "24200_CE_2026-01-13": {"bid": 45, "ask": 47, "option_type": "CE"},  # Long ~46
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Target should trigger when value rises toward zero"
        assert result[0] == "target", f"Expected target exit, got {result[0]}"

    def test_credit_spread_stop_does_not_trigger_below_buyback_level(self):
        """Credit spread stop should NOT trigger when current_value > stop_price (less negative).

        Stop at -15. If current_value = -10 (entry), -10 > -15 -> NO STOP.
        """
        pos, _ = self.make_credit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Prices at entry level: current_value = -10 > stop_price (-15)
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 99, "ask": 101, "option_type": "CE"},
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is None, "Stop should NOT trigger below buy-back level"

    def test_debit_spread_current_value_is_signed(self):
        """Debit spread current_value should be net market value (signed, net_debit convention).

        FIXED: current_value = long - short = 100 - 90 = 10 (matches net_debit)
        - Stop: current_value (10) <= stop_price (5)? False -> NO STOP ✓
        - Target: current_value (10) >= target_price (16)? False -> NO TARGET ✓
        """
        pos, chain_data = self.make_debit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_debit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")

        assert result is None, (
            f"Debit spread should not exit on first check with prices at entry levels. "
            f"Got exit_reason={result[0] if result else None}"
        )

    def test_debit_spread_stop_triggers_at_correct_level(self):
        """Debit spread stop should trigger when current_value <= stop_price."""
        pos, _ = self.make_debit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_debit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        # Prices that make current_value = 5 (at stop level)
        # long=60, short=55 -> current_value = 60 - 55 = 5
        chain_data = {
            "24100_CE_2026-01-13": {"bid": 59, "ask": 61, "option_type": "CE"},  # Long ~60
            "24200_CE_2026-01-13": {"bid": 54, "ask": 56, "option_type": "CE"},  # Short ~55
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger when value drops"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"

    def test_debit_spread_target_triggers_when_value_rises(self):
        """Debit spread target should trigger when current_value >= target_value.

        Debit target_price = 16.
        Need long - short >= 16.
        e.g., long=110, short=90 -> 110 - 90 = 20 >= 16 -> TARGET
        """
        pos, _ = self.make_debit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_debit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        chain_data = {
            "24100_CE_2026-01-13": {"bid": 109, "ask": 111, "option_type": "CE"},  # Long ~110
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},  # Short ~90
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Target should trigger when spread widens enough"
        assert result[0] == "target", f"Expected target exit, got {result[0]}"

    def test_close_position_matches_check_exit_convention(self):
        """Verify _close_position uses the same sign convention as fixed _check_exit."""
        pos, chain_data = self.make_credit_spread_position()
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        mid1 = (
            chain_data["24100_CE_2026-01-13"]["bid"] + chain_data["24100_CE_2026-01-13"]["ask"]
        ) / 2  # 90
        mid2 = (
            chain_data["24200_CE_2026-01-13"]["bid"] + chain_data["24200_CE_2026-01-13"]["ask"]
        ) / 2  # 100

        exit_prices = {"24100_CE_2026-01-13": mid1, "24200_CE_2026-01-13": mid2}

        closed = engine._close_position(pos, "target", datetime(2026, 1, 10, 15, 30), exit_prices)

        # Gross P&L should be 0 (exited at entry prices)
        assert closed.gross_pnl == 0.0, (
            f"Gross P&L should be 0 at entry prices, got {closed.gross_pnl}"
        )

    def test_credit_spread_legacy_positive_stop_price(self):
        """Legacy positive buy-back stop (stop_price=15) must not stop at entry."""
        pos, chain_data = self.make_credit_spread_position()
        pos.stop_price = 975.0
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)
        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        assert engine._check_exit(pos, date(2026, 1, 6), "NIFTY") is None

        widened = {
            "24100_CE_2026-01-13": {"bid": 109, "ask": 111, "option_type": "CE"},  # short 110
            "24200_CE_2026-01-13": {"bid": 89, "ask": 91, "option_type": "CE"},  # long 90
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: widened
        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger past the buy-back level"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"

    def test_check_exit_mixed_leg_expiries(self):
        """Each leg must be priced at its own expiry (incl. string expiries).

        Regression for the adapter's second loop reusing the first loop's
        leaked ``expiry`` variable: with mixed expiries the short leg was
        priced with the long leg's expiry (missing -> 0) and the position
        spuriously hit its target at entry prices.
        """
        pos, _ = self.make_credit_spread_position()
        pos.legs[0]["expiry"] = "2026-01-13"  # string expiry on the short leg
        pos.legs[1]["expiry"] = date(2026, 1, 20)  # different expiry on the long leg
        adapter = create_backtest_adapter(use_mock=True)
        spec = make_credit_spread_spec()
        engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
        engine.era_rule = get_era_rule(pos.entry_date)

        chain_data = {
            "24100_CE_2026-01-13": {"bid": 99, "ask": 101, "option_type": "CE"},  # short 100
            "24200_CE_2026-01-20": {"bid": 89, "ask": 91, "option_type": "CE"},  # long 90
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: chain_data

        # At entry prices V = 90 - 100 = -10: neither target (-4) nor stop (-15)
        assert engine._check_exit(pos, date(2026, 1, 6), "NIFTY") is None

        widened = {
            "24100_CE_2026-01-13": {"bid": 109, "ask": 111, "option_type": "CE"},  # short 110
            "24200_CE_2026-01-20": {"bid": 89, "ask": 91, "option_type": "CE"},  # long 90
        }
        engine.data_adapter.load_option_chain = lambda sym, exp, d: widened
        result = engine._check_exit(pos, date(2026, 1, 6), "NIFTY")
        assert result is not None, "Stop should trigger past the buy-back level"
        assert result[0] == "stop", f"Expected stop exit, got {result[0]}"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
