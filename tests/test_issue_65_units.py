"""Regression tests for issue #65 position-unit consistency."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from atlas.backtest.data_adapter import create_backtest_adapter, make_data_loader
from atlas.backtest.engine import (
    BacktestBar,
    BacktestEngine,
    Position,
    get_era_rule,
    leg_key,
)
from atlas.backtest.engine_adapter import AdaptiveBacktestEngine
from atlas.quant.strategy_spec import LegSpec, OptionType, OrderType, StrategyFamily, StrategySpec

ENTRY_DATE = date(2026, 1, 5)
EXPIRY = date(2026, 1, 13)
LOT_SIZE = 65


def make_debit_spec() -> StrategySpec:
    return StrategySpec(
        name="issue_65_debit_spread",
        family=StrategyFamily.DEBIT_SPREAD,
        setup="deterministic issue 65 setup",
        legs=[
            LegSpec(OptionType.CALL, 24100.0, EXPIRY, "BUY"),
            LegSpec(OptionType.CALL, 24200.0, EXPIRY, "SELL"),
        ],
        exit_target_pct=0.60,
        stop_loss_pct=0.50,
        stop_type=OrderType.SL,
        time_exit_dte=2,
        time_exit_max_days=5,
        risk_per_trade_pct=0.01,
        max_concurrent_trades=3,
    )


def entry_prices() -> dict[str, float]:
    return {
        leg_key(24100.0, "CE", EXPIRY): 100.0,
        leg_key(24200.0, "CE", EXPIRY): 90.0,
    }


def test_main_engine_uses_rupees_for_sizing_and_position_limits():
    spec = make_debit_spec()
    adapter = create_backtest_adapter(use_mock=True)
    engine = BacktestEngine(
        spec,
        make_data_loader(adapter),
        initial_capital=1_000_000,
    )
    engine.era_rule = get_era_rule(ENTRY_DATE)

    params = engine._calculate_position_params(spec.legs, entry_prices(), ENTRY_DATE)
    net_debit, max_profit, max_loss, stop_price, target_price, _ = params
    assert net_debit == pytest.approx(650.0)
    assert max_profit == pytest.approx(5_850.0)
    assert max_loss == pytest.approx(650.0)
    assert stop_price == pytest.approx(325.0)
    assert target_price == pytest.approx(4_160.0)

    engine._get_entry_prices = lambda legs, trade_date: entry_prices()
    engine._check_liquidity = lambda legs, trade_date: True
    engine._calculate_entry_costs = lambda position: 0.0
    bars = [
        BacktestBar(
            timestamp=datetime.combine(ENTRY_DATE, datetime.min.time()),
            symbol="NIFTY",
            open=24_000,
            high=24_100,
            low=23_900,
            close=24_050,
            volume=1_000_000,
        )
    ]
    engine._process_entries(ENTRY_DATE, "NIFTY", bars)

    assert len(engine.open_positions) == 1
    position = engine.open_positions[0]
    # ₹10,000 risk / ₹650 loss per lot = 15 lots, not 1,000 lots.
    assert position.legs[0]["quantity"] == 15
    assert position.net_debit == pytest.approx(9_750.0)
    assert position.max_loss == pytest.approx(9_750.0)


def test_adaptive_engine_debit_target_is_reachable_in_rupees():
    spec = make_debit_spec()
    adapter = create_backtest_adapter(use_mock=True)
    engine = AdaptiveBacktestEngine(spec, adapter, initial_capital=1_000_000)
    engine.era_rule = get_era_rule(ENTRY_DATE)

    params = engine._calculate_position_params(spec.legs, entry_prices(), ENTRY_DATE)
    net_debit, max_profit, max_loss, stop_price, target_price, time_exit_date = params
    assert (net_debit, max_profit, max_loss) == pytest.approx((650.0, 5_850.0, 650.0))
    assert target_price == pytest.approx(4_160.0)

    position = Position(
        spec=spec,
        entry_date=ENTRY_DATE,
        entry_time=datetime.combine(ENTRY_DATE, datetime.min.time()),
        legs=[
            {
                "strike": 24100.0,
                "option_type": "CE",
                "action": "BUY",
                "entry_price": 100.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
            {
                "strike": 24200.0,
                "option_type": "CE",
                "action": "SELL",
                "entry_price": 90.0,
                "quantity": 1,
                "expiry": EXPIRY,
                "filled": True,
            },
        ],
        net_debit=net_debit,
        max_profit=max_profit,
        max_loss=max_loss,
        stop_price=stop_price,
        target_price=target_price,
        time_exit_date=time_exit_date,
        regime_tag="era_2026_jan_onward",
        lot_size=LOT_SIZE,
    )
    target_chain = {
        "24100_CE_2026-01-13": {"bid": 164.5, "ask": 165.5},
        "24200_CE_2026-01-13": {"bid": 99.5, "ask": 100.5},
    }
    engine.data_adapter.load_option_chain = lambda symbol, expiry, trade_date: target_chain

    result = engine._check_exit(position, date(2026, 1, 6), "NIFTY")

    assert result is not None
    assert result[0] == "target"
