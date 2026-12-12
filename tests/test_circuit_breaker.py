"""Position/concentration limits + circuit-breaker (Phase 3 item Q-6).

Backtest-only enforcement, NOT wired to live execution or daily scan.

Covers:
- Defaults permissive: no halting, no limits enforced.
- max_position_size_pct blocks oversized position.
- max_concentration_pct blocks same-symbol concentration.
- max_concurrent_positions blocks when at limit.
- circuit_breaker_max_dd_pct halts trading after drawdown breach.
- Circuit breaker halts entries but processes exits for existing positions.
- halt_info recorded in result when halted.

Uses the mock-friendly engine internals directly (no live data, no
daily_market_scan).
"""

from __future__ import annotations

from datetime import date, datetime

from atlas.backtest.engine import BacktestBar, BacktestEngine, Position, leg_key
from atlas.quant.strategy_spec import (
    LegSpec,
    OptionType,
    OrderType,
    StrategyFamily,
    StrategySpec,
)

ENTRY_DATE = date(2026, 1, 5)
EXPIRY = date(2026, 1, 13)


def make_spec(risk_per_trade_pct: float = 0.01) -> StrategySpec:
    return StrategySpec(
        name="cb_spec",
        version=1,
        family=StrategyFamily.DEBIT_SPREAD,
        setup="circuit breaker test setup",
        legs=[
            LegSpec(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=EXPIRY,
                action="BUY",
                quantity=1,
                target_delta=0.40,
                selection_rule="delta",
            ),
        ],
        exit_target_pct=0.60,
        stop_loss_pct=0.50,
        stop_type=OrderType.SL,
        time_exit_dte=2,
        time_exit_max_days=5,
        risk_per_trade_pct=risk_per_trade_pct,
        max_concurrent_trades=3,
        regime_tags=["era_2026_jan_onward"],
        created_by="test",
    )


def make_engine(**kwargs) -> BacktestEngine:
    defaults = {
        "spec": make_spec(),
        "data_loader": lambda *a, **k: [],
        "initial_capital": 1_000_000,
        "random_seed": 42,
    }
    defaults.update(kwargs)
    return BacktestEngine(**defaults)


def make_position(
    net_debit: float = 100.0,
    entry_date: date = ENTRY_DATE,
) -> Position:
    """Build a single-leg debit position."""
    return Position(
        spec=make_spec(),
        entry_date=entry_date,
        entry_time=datetime(2026, 1, 5, 9, 15),
        legs=[
            {
                "strike": 24100.0,
                "option_type": "CE",
                "action": "BUY",
                "entry_price": abs(net_debit),
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            }
        ],
        net_debit=net_debit,
        max_profit=abs(net_debit),
        max_loss=abs(net_debit),
        stop_price=abs(net_debit) * 0.5,
        target_price=abs(net_debit) * 1.5,
        time_exit_date=date(2026, 1, 11),
        regime_tag="era_2026_jan_onward",
        leg_fill_status="both",
    )


class TestDefaultsPermissive:
    def test_defaults_no_limits_enforced(self):
        engine = make_engine()
        assert engine.max_position_size_pct == 1.0
        assert engine.max_concentration_pct == 1.0
        assert engine.circuit_breaker_max_dd_pct is None
        assert engine.max_concurrent_positions == 10
        assert engine.halted is False
        assert engine.halt_date is None
        assert engine.halt_reason is None
        assert engine.skipped_entries == []

    def test_run_defaults_no_halt(self):
        engine = make_engine()
        result = engine.run(date(2026, 1, 1), date(2026, 1, 5))
        assert result.halt_info is None
        assert result.skipped_entries == []


class TestMaxPositionSizePct:
    def test_blocks_oversized_position(self):
        engine = make_engine(max_position_size_pct=0.10)  # limit = 100,000 INR
        engine._get_entry_prices = lambda legs, d: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, d: True
        engine._calculate_entry_costs = lambda p: 0.0

        engine._process_entries(ENTRY_DATE, "NIFTY", [])

        skips = [s for s in engine.skipped_entries if s["reason"] == "max_position_size_pct"]
        assert skips, "expected max_position_size_pct skip"
        assert skips[0]["symbol"] == "NIFTY"
        # 100 premium points * 100 lots * 65 units/lot = 650,000 INR.
        assert skips[0]["detail"] == ("position_capital 650000.00 > limit 100000.00")
        assert engine.open_positions == []

    def test_allows_within_limit(self):
        engine = make_engine(
            spec=make_spec(risk_per_trade_pct=0.001),
            max_position_size_pct=0.10,
        )
        engine._get_entry_prices = lambda legs, d: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, d: True
        engine._calculate_entry_costs = lambda p: 0.0

        # Provide a bar for ENTRY_DATE so regime check passes (issue #97)
        bars = [
            BacktestBar(
                timestamp=datetime.combine(ENTRY_DATE, datetime.min.time()),
                symbol="NIFTY",
                open=24000,
                high=24100,
                low=23900,
                close=24050,
                volume=1_000_000,
            )
        ]
        engine._process_entries(ENTRY_DATE, "NIFTY", bars)

        skips = [s for s in engine.skipped_entries if s["reason"] == "max_position_size_pct"]
        assert not skips
        assert len(engine.open_positions) == 1
        # 100 premium points * 10 lots * 65 units/lot = 65,000 INR.
        assert engine.open_positions[0].legs[0]["quantity"] == 10
        assert engine._symbol_exposure("NIFTY") == 65_000.0


class TestMaxConcentrationPct:
    def test_blocks_same_symbol_concentration(self):
        engine = make_engine(
            spec=make_spec(risk_per_trade_pct=0.001),
            max_position_size_pct=0.10,
            max_concentration_pct=0.10,
        )
        # Existing and candidate positions are each 65,000 INR: both are
        # individually compliant, but their combined exposure exceeds 100,000 INR.
        engine.open_positions.append(make_position(net_debit=1000.0))
        engine._get_entry_prices = lambda legs, d: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, d: True
        engine._calculate_entry_costs = lambda p: 0.0

        engine._process_entries(ENTRY_DATE, "NIFTY", [])

        skips = [s for s in engine.skipped_entries if s["reason"] == "max_concentration_pct"]
        assert skips, "expected max_concentration_pct skip"
        assert not any(s["reason"] == "max_position_size_pct" for s in engine.skipped_entries)
        assert skips[0]["detail"] == "exposure 130000.00 > limit 100000.00"
        assert len(engine.open_positions) == 1

    def test_allows_within_concentration_limit(self):
        engine = make_engine(
            spec=make_spec(risk_per_trade_pct=0.001),
            max_concentration_pct=0.10,
        )
        engine.open_positions.append(make_position(net_debit=100.0))
        engine._get_entry_prices = lambda legs, d: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, d: True
        engine._calculate_entry_costs = lambda p: 0.0

        # Provide a bar for ENTRY_DATE so regime check passes (issue #97)
        bars = [
            BacktestBar(
                timestamp=datetime.combine(ENTRY_DATE, datetime.min.time()),
                symbol="NIFTY",
                open=24000,
                high=24100,
                low=23900,
                close=24050,
                volume=1_000_000,
            )
        ]
        engine._process_entries(ENTRY_DATE, "NIFTY", bars)

        skips = [s for s in engine.skipped_entries if s["reason"] == "max_concentration_pct"]
        assert not skips
        assert len(engine.open_positions) == 2
        # Existing 6,500 INR + candidate 65,000 INR = 71,500 INR.
        assert engine._symbol_exposure("NIFTY") == 71_500.0


class TestMaxConcurrentPositions:
    def test_blocks_at_limit(self):
        engine = make_engine(max_concurrent_positions=1)
        engine.open_positions.append(make_position(net_debit=100.0))
        engine._get_entry_prices = lambda legs, d: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, d: True
        engine._calculate_entry_costs = lambda p: 0.0
        engine._process_entries(ENTRY_DATE, "NIFTY", [])
        skips = [s for s in engine.skipped_entries if s["reason"] == "max_concurrent_positions"]
        assert skips, "expected max_concurrent_positions skip"


class TestCircuitBreakerAboveInitialCapital:
    """Regression: the breaker must trip on drawdown from peak equity even
    when capital is ABOVE initial capital (deep drawdown during a profitable
    period). The old ``capital < initial_capital`` guard suppressed this."""

    def test_trips_when_capital_above_initial(self):
        engine = make_engine(circuit_breaker_max_dd_pct=0.10)
        engine.equity_curve = [
            (date(2026, 1, 1), 1_000_000.0),
            (date(2026, 1, 2), 1_500_000.0),  # peak
        ]
        engine.capital = 1_300_000.0  # > initial, but 13.3% below peak
        engine._check_circuit_breaker(date(2026, 1, 5))
        assert engine.halted is True
        assert engine.halt_date == date(2026, 1, 5)
        assert engine.halt_reason is not None
        assert "circuit_breaker_max_dd_pct breached" in engine.halt_reason

    def test_no_trip_when_drawdown_below_threshold(self):
        engine = make_engine(circuit_breaker_max_dd_pct=0.10)
        engine.equity_curve = [
            (date(2026, 1, 1), 1_000_000.0),
            (date(2026, 1, 2), 1_500_000.0),  # peak
        ]
        engine.capital = 1_400_000.0  # 6.7% below peak, above initial
        engine._check_circuit_breaker(date(2026, 1, 5))
        assert engine.halted is False
        assert engine.halt_date is None

    def test_trips_when_capital_below_initial(self):
        # Original behavior preserved: loss below initial capital trips.
        engine = make_engine(circuit_breaker_max_dd_pct=0.10)
        engine.capital = 850_000.0  # 15% below the 1_000_000 initial point
        engine._check_circuit_breaker(date(2026, 1, 5))
        assert engine.halted is True

    def test_no_trip_at_peak_equity(self):
        engine = make_engine(circuit_breaker_max_dd_pct=0.10)
        engine.capital = 1_000_000.0  # at peak, zero drawdown
        engine._check_circuit_breaker(date(2026, 1, 5))
        assert engine.halted is False

    def test_disabled_breaker_never_trips(self):
        engine = make_engine()  # circuit_breaker_max_dd_pct=None
        engine.capital = 100.0
        engine._check_circuit_breaker(date(2026, 1, 5))
        assert engine.halted is False


class TestCircuitBreaker:
    def test_halt_blocks_entries(self):
        engine = make_engine()
        engine.halted = True
        engine.halt_date = date(2026, 1, 3)
        engine.halt_reason = "circuit_breaker_max_dd_pct breached"
        engine._get_entry_prices = lambda legs, d: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, d: True
        engine._calculate_entry_costs = lambda p: 0.0
        engine._process_entries(ENTRY_DATE, "NIFTY", [])
        skips = [s for s in engine.skipped_entries if s["reason"] == "halted"]
        assert skips, "expected halted skip"
        assert skips[0]["symbol"] == "NIFTY"

    def test_halt_info_recorded_when_halted(self):
        engine = make_engine()
        engine.halted = True
        engine.halt_date = date(2026, 1, 3)
        engine.halt_reason = "circuit_breaker_max_dd_pct breached"
        result = engine.run(date(2026, 1, 1), date(2026, 1, 5))
        assert result.halt_info is not None
        assert result.halt_info["halted"] is True
        assert result.halt_info["halt_date"] == date(2026, 1, 3)
        assert result.halt_info["halt_reason"] == "circuit_breaker_max_dd_pct breached"

    def test_drawdown_breach_triggers_halt_in_run(self):
        # Drain capital each day via a large entry cost so drawdown breaches.
        engine = make_engine(circuit_breaker_max_dd_pct=0.10)  # 10% DD
        engine._get_entry_prices = lambda legs, d: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }
        engine._check_liquidity = lambda legs, d: True
        engine._calculate_entry_costs = lambda p: 200_000.0  # drains capital

        # Use the mock data adapter so run() has trading days to iterate.
        from atlas.backtest.data_adapter import create_backtest_adapter, make_data_loader

        adapter = create_backtest_adapter(use_mock=True)
        engine.data_loader = make_data_loader(adapter)

        result = engine.run(date(2026, 1, 1), date(2026, 1, 9))
        assert result.halt_info is not None
        assert result.halt_info["halted"] is True
        assert engine.halted is True
        # After halt, no further positions accumulate: exactly one position
        # entered on the breach day (halt applies to subsequent entries).
        # It may be closed by its time exit before the backtest ends.
        assert len(engine.open_positions) + len(engine.closed_trades) == 1

    def test_halted_engine_still_records_halt_info(self):
        engine = make_engine(circuit_breaker_max_dd_pct=0.10)
        engine.halted = True
        engine.halt_date = date(2026, 1, 3)
        engine.halt_reason = "breached"
        result = engine.run(date(2026, 1, 1), date(2026, 1, 5))
        assert result.halt_info is not None
        assert result.halt_info["halted"] is True
