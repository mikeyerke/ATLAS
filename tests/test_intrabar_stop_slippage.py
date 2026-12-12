"""Intrabar stop slippage modeling (Phase 3 item Q-8).

Additive modeling only -- backtest fill convention, not live execution.

Covers:
- ``intrabar_stop_slippage_bps`` defaults to 0 (existing behavior preserved).
- Debit (long premium) stop-loss fills worse (LOWER) than stop price when slippage > 0.
- Credit (short premium) stop-loss buys back worse (HIGHER) than stop price when
  slippage > 0, represented by a negative signed fill and a realized loss.
- Slippage amount matches bps calculation.
- Target exits unaffected by stop slippage.

Uses the mock-friendly engine internals directly (no live data, no
daily_market_scan).
"""

from __future__ import annotations

from datetime import date, datetime

import pytest

from atlas.backtest.engine import (
    BacktestEngine,
    Position,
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

ENTRY_DATE = date(2026, 1, 5)
EXPIRY = date(2026, 1, 13)
LOT_SIZE = 65


def make_spec(debit: bool = True) -> StrategySpec:
    """Debit (long) or credit (short) spread spec."""
    leg_action = "BUY" if debit else "SELL"
    return StrategySpec(
        name="stop_slippage_spec",
        version=1,
        family=StrategyFamily.DEBIT_SPREAD,
        setup="stop slippage test setup",
        legs=[
            LegSpec(
                option_type=OptionType.CALL,
                strike=24100.0,
                expiry=EXPIRY,
                action=leg_action,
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
        risk_per_trade_pct=0.01,
        max_concurrent_trades=3,
        regime_tags=["era_2026_jan_onward"],
        created_by="test",
    )


def make_engine(debit: bool = True, **kwargs) -> BacktestEngine:
    return BacktestEngine(
        make_spec(debit=debit),
        lambda *a, **k: [],
        initial_capital=1_000_000,
        random_seed=42,
        **kwargs,
    )


def engine_with_era(engine: BacktestEngine) -> BacktestEngine:
    engine.era_rule = get_era_rule(ENTRY_DATE)
    return engine


def make_position(
    net_debit: float,
    stop_price: float,
    exit_reason: str = "stop",
) -> Position:
    """Build a position from point-level inputs converted to INR aggregates."""
    action = "BUY" if net_debit > 0 else "SELL"
    return Position(
        spec=make_spec(debit=(net_debit > 0)),
        entry_date=ENTRY_DATE,
        entry_time=datetime(2026, 1, 5, 9, 15),
        legs=[
            {
                "strike": 24100.0,
                "option_type": "CE",
                "action": action,
                "entry_price": abs(net_debit),
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            }
        ],
        net_debit=net_debit * LOT_SIZE,
        max_profit=abs(net_debit) * LOT_SIZE,
        max_loss=abs(net_debit) * LOT_SIZE,
        stop_price=stop_price * LOT_SIZE,
        target_price=abs(net_debit) * 1.5 * LOT_SIZE,
        time_exit_date=date(2026, 1, 11),
        regime_tag="era_2026_jan_onward",
        leg_fill_status="both",
        lot_size=LOT_SIZE,
    )


def chain_at(mid: float) -> dict:
    """Return chain data whose mid price is ``mid`` for the position leg."""
    return {leg_key(24100.0, "CE", EXPIRY): {"bid": mid - 0.5, "ask": mid + 0.5}}


class TestDefaultSlippagePreservesBehavior:
    def test_intrabar_stop_slippage_defaults_to_zero(self):
        engine = make_engine()
        assert engine.intrabar_stop_slippage_bps == 0.0

    def test_stop_with_zero_slippage_records_zero_fill_price(self):
        engine = make_engine(intrabar_stop_slippage_bps=0.0)
        pos = make_position(net_debit=100.0, stop_price=50.0)
        engine._load_chain_for_position = lambda p, d: chain_at(40.0)  # triggers stop
        result = engine._check_exit(pos, ENTRY_DATE, "NIFTY")
        assert result is not None
        reason, _time, _prices, stop_fill_price = result
        assert reason == "stop"
        assert stop_fill_price == 0.0  # slippage off


class TestDebitStopLossFillsWorse:
    """Debit spread (long premium): stop triggers on value DROP.
    Adverse fill = sell at LOWER price than stop.
    """

    def test_debit_stop_fills_below_stop_price(self):
        engine = make_engine(intrabar_stop_slippage_bps=10.0)
        pos = make_position(net_debit=100.0, stop_price=50.0)
        engine._load_chain_for_position = lambda p, d: chain_at(40.0)  # triggers stop
        result = engine._check_exit(pos, ENTRY_DATE, "NIFTY")
        assert result is not None
        _reason, _time, _prices, stop_fill_price = result
        # Debit stop-loss: worse fill = LOWER than stop.
        assert stop_fill_price == pytest.approx(50.0 * LOT_SIZE * (1 - 10.0 / 10000.0))
        assert 0.0 < stop_fill_price < 50.0 * LOT_SIZE

    def test_debit_stop_slippage_matches_bps(self):
        engine = make_engine(intrabar_stop_slippage_bps=25.0)
        pos = make_position(net_debit=100.0, stop_price=100.0)
        engine._load_chain_for_position = lambda p, d: chain_at(90.0)
        result = engine._check_exit(pos, ENTRY_DATE, "NIFTY")
        _reason, _time, _prices, stop_fill_price = result
        assert stop_fill_price == pytest.approx(100.0 * LOT_SIZE * (1 - 25.0 / 10000.0))


class TestCreditStopPrice:
    def test_credit_stop_is_negative_in_net_debit_convention(self):
        engine = make_engine(debit=False, intrabar_stop_slippage_bps=10.0)
        net_debit, _max_profit, _max_loss, stop_price, _target, _time_exit = (
            engine._calculate_position_params(
                engine.spec.legs,
                {leg_key(24100.0, "CE", EXPIRY): 100.0},
                ENTRY_DATE,
            )
        )
        assert net_debit == -6500.0
        # In net_debit convention, credit stop_price is negative
        assert stop_price == -9750.0

        pos = make_position(net_debit=-100.0, stop_price=-150.0)
        # For credit: stop triggers when current_value <= stop_price (more negative)
        # current_value = long - short = -100 - mid (since short leg, negative contribution)
        # At mid=100: current_value = -100 - 100 = -200 (wait, this is a single leg test)
        # For single leg SELL: current_value = -mid (negative)
        # Stop triggers when -mid <= -150 -> mid >= 150
        engine._load_chain_for_position = lambda p, d: chain_at(149.0)
        assert engine._check_exit(pos, ENTRY_DATE, "NIFTY") is None

        engine._load_chain_for_position = lambda p, d: chain_at(150.0)
        result = engine._check_exit(pos, ENTRY_DATE, "NIFTY")
        assert result is not None
        reason, _time, _prices, stop_fill_price = result
        assert reason == "stop"
        # stop_fill_price in net_debit convention is also negative
        assert stop_fill_price == pytest.approx(-150.0 * LOT_SIZE * (1 + 10.0 / 10000.0))


class TestCreditStopLossFillsWorse:
    """Credit spread (short premium): stop triggers when value DROPS (more negative).
    Adverse fill = buy back at HIGHER cost (more negative fill).
    """

    def test_credit_stop_fill_is_negative_after_higher_buyback(self):
        engine = make_engine(intrabar_stop_slippage_bps=10.0)
        # In net_debit convention: stop_price = -150
        pos = make_position(net_debit=-100.0, stop_price=-150.0)
        # Chain mid=160: current_value = -160 (for single SELL leg)
        # -160 <= -150 -> triggers stop
        engine._load_chain_for_position = lambda p, d: chain_at(160.0)
        result = engine._check_exit(pos, ENTRY_DATE, "NIFTY")
        assert result is not None
        _reason, _time, _prices, stop_fill_price = result
        # Credit stop-loss: higher buy-back is worse (more negative fill).
        assert stop_fill_price == pytest.approx(-150.0 * LOT_SIZE * (1 + 10.0 / 10000.0))
        assert stop_fill_price < 0.0
        assert abs(stop_fill_price) > 150.0 * LOT_SIZE

    def test_credit_stop_slippage_matches_bps(self):
        engine = make_engine(intrabar_stop_slippage_bps=20.0)
        pos = make_position(net_debit=-100.0, stop_price=-200.0)
        engine._load_chain_for_position = lambda p, d: chain_at(210.0)
        result = engine._check_exit(pos, ENTRY_DATE, "NIFTY")
        _reason, _time, _prices, stop_fill_price = result
        assert stop_fill_price == pytest.approx(-200.0 * LOT_SIZE * (1 + 20.0 / 10000.0))


class TestStopFillPriceRecordedOnClosedTrade:
    def test_stop_fill_price_recorded_on_close(self):
        engine = engine_with_era(make_engine(intrabar_stop_slippage_bps=10.0))
        pos = make_position(net_debit=100.0, stop_price=50.0)
        engine._load_chain_for_position = lambda p, d: chain_at(40.0)
        # Debit stop: fill at LOWER price (50 * 0.999 = 49.95)
        exit_prices = {leg_key(24100.0, "CE", EXPIRY): 40.0}
        closed = engine._close_position(
            pos,
            "stop",
            datetime(2026, 1, 10, 15, 30),
            exit_prices,
            50.0 * LOT_SIZE * (1 - 10.0 / 10000.0),
        )
        assert closed.stop_fill_price == pytest.approx(49.95 * LOT_SIZE)

    def test_negative_credit_stop_fill_is_not_bypassed(self):
        engine = engine_with_era(make_engine(debit=False, intrabar_stop_slippage_bps=10.0))
        # In net_debit convention: stop_price = -150
        pos = make_position(net_debit=-100.0, stop_price=-150.0)
        stop_fill_price = -150.0 * (1 + 10.0 / 10000.0)
        exit_prices = {leg_key(24100.0, "CE", EXPIRY): 160.0}
        closed = engine._close_position(
            pos,
            "stop",
            datetime(2026, 1, 10, 15, 30),
            exit_prices,
            stop_fill_price * LOT_SIZE,
        )
        lot_size = engine.era_rule.lot_size
        assert closed.gross_pnl == pytest.approx(stop_fill_price * lot_size - pos.net_debit)
        assert closed.stop_fill_price == pytest.approx(stop_fill_price * LOT_SIZE)

    def test_credit_stop_end_to_end_records_loss_and_leg_costs(self):
        engine = engine_with_era(make_engine(debit=False, intrabar_stop_slippage_bps=10.0))
        pos = make_position(net_debit=-100.0, stop_price=-150.0)
        pos.legs = [
            {
                "strike": 24100.0,
                "option_type": "CE",
                "action": "SELL",
                "entry_price": 160.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
            {
                "strike": 24200.0,
                "option_type": "CE",
                "action": "BUY",
                "entry_price": 60.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
        ]
        engine.open_positions = [pos]
        exit_prices = {
            leg_key(24100.0, "CE", EXPIRY): 200.0,
            leg_key(24200.0, "CE", EXPIRY): 50.0,
        }
        engine._load_chain_for_position = lambda p, d: {
            key: {"bid": price - 0.5, "ask": price + 0.5} for key, price in exit_prices.items()
        }

        engine._process_exits(ENTRY_DATE, "NIFTY")

        assert engine.open_positions == []
        assert len(engine.closed_trades) == 1
        closed = engine.closed_trades[0]
        lot_size = engine.era_rule.lot_size
        expected_stop_fill = -150.0 * LOT_SIZE * (1 + 10.0 / 10000.0)
        assert closed.exit_reason == "stop"
        assert closed.stop_fill_price == pytest.approx(expected_stop_fill)
        assert closed.gross_pnl == pytest.approx(expected_stop_fill - pos.net_debit)
        expected_exit_costs = sum(
            calculate_trade_costs(
                side="BUY" if leg["action"] == "SELL" else "SELL",
                quantity=leg["quantity"],
                premium=exit_prices[leg_key(leg["strike"], leg["option_type"], leg["expiry"])],
                lot_size=lot_size,
                config=engine.cost_config,
            )["total"]
            for leg in pos.legs
        )
        assert closed.total_costs == pytest.approx(expected_exit_costs)
        assert closed.gross_pnl < 0.0
        assert closed.net_pnl == pytest.approx(
            closed.gross_pnl - expected_exit_costs - closed.total_slippage
        )
        assert closed.net_pnl < 0.0
        assert engine.capital == pytest.approx(engine.initial_capital + closed.net_pnl)

    def test_credit_stop_does_not_trigger_with_missing_filled_leg_quote(self):
        engine = engine_with_era(make_engine(debit=False, intrabar_stop_slippage_bps=10.0))
        pos = make_position(net_debit=-100.0, stop_price=-150.0)
        pos.legs = [
            {
                "strike": 24100.0,
                "option_type": "CE",
                "action": "SELL",
                "entry_price": 160.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
            {
                "strike": 24200.0,
                "option_type": "CE",
                "action": "BUY",
                "entry_price": 60.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
        ]
        engine._load_chain_for_position = lambda p, d: {
            leg_key(24100.0, "CE", EXPIRY): {
                "bid": 199.5,
                "ask": 200.5,
            }
        }

        assert engine._check_exit(pos, ENTRY_DATE, "NIFTY") is None
        with pytest.raises(ValueError, match="Missing exit price for filled leg"):
            engine._close_position(
                pos,
                "stop",
                datetime(2026, 1, 10, 15, 30),
                {leg_key(24100.0, "CE", EXPIRY): 200.0},
                -150.0 * (1 + 10.0 / 10000.0),
            )

    def test_credit_time_exit_closes_when_a_filled_leg_quote_is_missing(self):
        engine = engine_with_era(make_engine(debit=False, intrabar_stop_slippage_bps=10.0))
        pos = make_position(net_debit=-100.0, stop_price=-150.0)
        pos.time_exit_date = ENTRY_DATE
        pos.legs = [
            {
                "strike": 24100.0,
                "option_type": "CE",
                "action": "SELL",
                "entry_price": 160.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
            {
                "strike": 24200.0,
                "option_type": "CE",
                "action": "BUY",
                "entry_price": 60.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
        ]
        engine.open_positions = [pos]
        engine._load_chain_for_position = lambda p, d: {
            leg_key(24100.0, "CE", EXPIRY): {"bid": 199.5, "ask": 200.5}
        }

        engine._process_exits(ENTRY_DATE, "NIFTY")

        assert engine.open_positions == []
        assert len(engine.closed_trades) == 1
        assert engine.closed_trades[0].exit_reason == "time"

    def test_stop_fill_price_zero_when_slippage_off(self):
        engine = engine_with_era(make_engine(intrabar_stop_slippage_bps=0.0))
        pos = make_position(net_debit=100.0, stop_price=50.0)
        exit_prices = {leg_key(24100.0, "CE", EXPIRY): 40.0}
        closed = engine._close_position(
            pos, "stop", datetime(2026, 1, 10, 15, 30), exit_prices, 0.0
        )
        assert closed.stop_fill_price == 0.0


class TestTargetExitsUnaffected:
    def test_target_exit_records_zero_stop_fill_price(self):
        engine = engine_with_era(make_engine(intrabar_stop_slippage_bps=10.0))
        pos = make_position(net_debit=100.0, stop_price=50.0)
        # Target exit path: stop slippage must not apply.
        exit_prices = {leg_key(24100.0, "CE", EXPIRY): 160.0}
        closed = engine._close_position(
            pos, "target", datetime(2026, 1, 10, 15, 30), exit_prices, 0.0
        )
        assert closed.exit_reason == "target"
        assert closed.stop_fill_price == 0.0

    def test_non_stop_exit_does_not_apply_stop_slippage(self):
        engine = engine_with_era(make_engine(intrabar_stop_slippage_bps=10.0))
        pos = make_position(net_debit=100.0, stop_price=50.0)
        exit_prices = {leg_key(24100.0, "CE", EXPIRY): 160.0}
        for reason in ("target", "time", "extension"):
            closed = engine._close_position(
                pos, reason, datetime(2026, 1, 10, 15, 30), exit_prices, 0.0
            )
            assert closed.stop_fill_price == 0.0
