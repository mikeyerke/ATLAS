"""Legged-fill contingency modeling for debit spreads (Phase 3 item Q-7).

Additive modeling only -- backtest fill convention, not live execution.

Covers:
- Position / ClosedTrade carry a ``leg_fill_status`` (default "both").
- ``simulate_legged_fills=False`` preserves existing behavior exactly.
- ``simulate_legged_fills=True`` models both-legs-fill vs leg1-only-fill.
- Leg1-only exit: only the filled leg is exited, with per-leg slippage.
- Per-leg slippage applied to each leg separately.
- One-leg-fill exit PnL calculated correctly.

Uses the mock data adapter only (no live data, no daily_market_scan).
"""

from __future__ import annotations

from datetime import date, datetime

import pytest

from atlas.backtest.data_adapter import create_backtest_adapter, make_data_loader
from atlas.backtest.engine import (
    DEFAULT_COST_CONFIG,
    BacktestBar,
    BacktestEngine,
    ClosedTrade,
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

ENTRY_DATE = date(2026, 1, 5)
EXPIRY = date(2026, 1, 13)
LOT_SIZE = 65  # 2026_jan_onward era


def make_spec(
    name: str = "bull_spread",
    expiry: date = EXPIRY,
) -> StrategySpec:
    return StrategySpec(
        name=name,
        version=1,
        family=StrategyFamily.DEBIT_SPREAD,
        setup="deterministic legged-fill test setup",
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


def make_engine(spec: StrategySpec, seed: int = 42, **kwargs) -> BacktestEngine:
    adapter = create_backtest_adapter(use_mock=True)
    loader = make_data_loader(adapter)
    return BacktestEngine(
        spec,
        loader,
        cost_config=DEFAULT_COST_CONFIG,
        initial_capital=1_000_000,
        random_seed=seed,
        **kwargs,
    )


def make_position(leg_fill_status: str = "both", lots: int = 1) -> Position:
    """Build a two-leg debit spread position.

    leg1: BUY 24100 CE @ 100
    leg2: SELL 24200 CE @ 90
    When ``leg_fill_status == "leg1_only"`` leg2 has quantity 0 and filled=False.
    """
    leg1_qty = 1 * lots
    leg2_qty = 1 * lots if leg_fill_status == "both" else 0
    leg2_filled = leg_fill_status == "both"

    # Position aggregates are stored in INR; leg entry prices remain points.
    if leg_fill_status == "leg1_only":
        net_debit = 100.0 * lots * LOT_SIZE
    else:
        net_debit = (100.0 - 90.0) * lots * LOT_SIZE

    legs = [
        {
            "strike": 24100.0,
            "option_type": "CE",
            "action": "BUY",
            "entry_price": 100.0,
            "quantity": leg1_qty,
            "expiry": EXPIRY,
            "filled": True,
        },
        {
            "strike": 24200.0,
            "option_type": "CE",
            "action": "SELL",
            "entry_price": 90.0,
            "quantity": leg2_qty,
            "expiry": EXPIRY,
            "filled": leg2_filled,
        },
    ]
    return Position(
        spec=make_spec(),
        entry_date=ENTRY_DATE,
        entry_time=datetime(2026, 1, 5, 9, 15),
        legs=legs,
        net_debit=net_debit,
        max_profit=10.0 * lots * LOT_SIZE,
        max_loss=10.0 * lots * LOT_SIZE,
        stop_price=5.0 * lots * LOT_SIZE,
        target_price=15.0 * lots * LOT_SIZE,
        time_exit_date=date(2026, 1, 11),
        regime_tag="era_2026_jan_onward_trend_up_vol_med",
        leg_fill_status=leg_fill_status,
        lot_size=LOT_SIZE,
    )


def leg_market_key(strike: float, option_type: str, expiry: date = EXPIRY) -> str:
    """Engine keys legs using canonical leg_key format (e.g. 24100_CE_2026-01-13)."""
    return leg_key(strike, option_type, expiry)


def engine_with_era(engine: BacktestEngine) -> BacktestEngine:
    engine.era_rule = get_era_rule(ENTRY_DATE)
    return engine


class TestPositionAndClosedTradeDefaults:
    def test_position_default_leg_fill_status_is_both(self):
        pos = make_position()
        assert pos.leg_fill_status == "both"

    def test_leg1_only_position_has_unfilled_leg2(self):
        pos = make_position("leg1_only")
        assert pos.leg_fill_status == "leg1_only"
        assert pos.legs[0]["filled"] is True
        assert pos.legs[1]["filled"] is False
        assert pos.legs[1]["quantity"] == 0

    def test_closed_trade_default_leg_fill_status_is_both(self):
        ct = ClosedTrade(
            spec_name="x",
            spec_version=1,
            spec_hash="h",
            entry_date=ENTRY_DATE,
            entry_time=datetime(2026, 1, 5, 9, 15),
            exit_date=ENTRY_DATE,
            exit_time=datetime(2026, 1, 5, 15, 30),
            exit_reason="target",
            legs=[],
            net_pnl=0.0,
            gross_pnl=0.0,
            total_costs=0.0,
            total_slippage=0.0,
            regime_tag="era_x",
            dte_at_entry=0,
            days_held=0,
            max_adverse=0.0,
            max_favorable=0.0,
        )
        assert ct.leg_fill_status == "both"


class TestFlagsPreserveExistingBehavior:
    def test_new_flags_default_to_false(self):
        engine = make_engine(make_spec())
        assert engine.simulate_legged_fills is False
        assert engine.per_leg_slippage is False

    def test_simulate_legged_fills_false_preserves_existing_behavior(self):
        spec = make_spec()
        start, end = date(2026, 1, 1), date(2026, 1, 5)
        r_default = make_engine(spec, seed=42).run(start, end)
        r_explicit = make_engine(
            spec, seed=42, simulate_legged_fills=False, per_leg_slippage=False
        ).run(start, end)
        assert r_default.trades == r_explicit.trades
        assert r_default.equity_curve == r_explicit.equity_curve
        assert r_default.metrics == r_explicit.metrics


class TestLeggedFillEntry:
    def _monkeypatch_entry_prices(self, engine: BacktestEngine) -> None:
        engine._get_entry_prices = lambda legs, td: {
            leg_key(leg.strike, leg.option_type.value, leg.expiry): 100.0 for leg in legs
        }

    def test_simulate_legged_fills_true_sets_valid_leg_fill_status(self):
        spec = make_spec()
        for seed in range(10):
            engine = engine_with_era(make_engine(spec, seed=seed, simulate_legged_fills=True))
            self._monkeypatch_entry_prices(engine)
            bar = BacktestBar(
                timestamp=datetime(2026, 1, 5, 15, 30),
                symbol="NIFTY",
                open=24000,
                high=24100,
                low=23900,
                close=24000,
                volume=1000,
            )
            engine._process_entries(ENTRY_DATE, "NIFTY", [bar])
            assert len(engine.open_positions) == 1
            pos = engine.open_positions[0]
            assert pos.leg_fill_status in ("both", "leg1_only")
            if pos.leg_fill_status == "leg1_only":
                assert pos.legs[1]["filled"] is False
                assert pos.legs[1]["quantity"] == 0

    def test_simulate_legged_fills_false_always_both(self):
        spec = make_spec()
        engine = engine_with_era(make_engine(spec, seed=42, simulate_legged_fills=False))
        self._monkeypatch_entry_prices(engine)
        bar = BacktestBar(
            timestamp=datetime(2026, 1, 5, 15, 30),
            symbol="NIFTY",
            open=24000,
            high=24100,
            low=23900,
            close=24000,
            volume=1000,
        )
        engine._process_entries(ENTRY_DATE, "NIFTY", [bar])
        assert len(engine.open_positions) == 1
        assert engine.open_positions[0].leg_fill_status == "both"
        assert all(leg["filled"] is True for leg in engine.open_positions[0].legs)


class TestPerLegSlippage:
    def test_entry_slippage_is_per_leg(self):
        """With per_leg_slippage=True each leg's slippage is premium x lot x bps x qty."""
        engine = engine_with_era(make_engine(make_spec(), per_leg_slippage=True))
        pos = make_position("both")
        entry_costs = engine._calculate_entry_costs(pos)
        lot = engine.era_rule.lot_size
        bps = engine.cost_config.slippage_bps_per_side
        expected_slippage = sum(
            calculate_slippage(leg["entry_price"], lot, leg["quantity"], bps, leg["action"])
            for leg in pos.legs
        )
        # Recompute entry costs splitting out slippage to isolate it.
        total_cost_only = 0.0
        total_slip_only = 0.0
        for leg in pos.legs:
            c = calculate_trade_costs(
                leg["action"], leg["quantity"], leg["entry_price"], lot, engine.cost_config
            )
            total_cost_only += c["total"]
            total_slip_only += calculate_slippage(
                leg["entry_price"], lot, leg["quantity"], bps, leg["action"]
            )
        assert entry_costs == pytest.approx(total_cost_only + total_slip_only)
        assert entry_costs == pytest.approx(total_cost_only + expected_slippage)


class TestLeg1OnlyExit:
    """One-leg-fill contingency: leg2 never filled, exit leg1 only."""

    def _close(self, pos: Position, exit_prices: dict) -> ClosedTrade:
        engine = engine_with_era(make_engine(make_spec()))
        return engine._close_position(pos, "target", datetime(2026, 1, 10, 15, 30), exit_prices)

    def test_leg1_only_exits_filled_leg_only(self):
        pos = make_position("leg1_only")
        exit_prices = {leg_market_key(24100.0, "CE"): 110.0, leg_market_key(24200.0, "CE"): 95.0}
        closed = self._close(pos, exit_prices)

        # Only leg1 contributed to exit value/costs/slippage.
        assert closed.leg_fill_status == "leg1_only"
        # Exit value reflects leg1 SELL only (110 x qty x lot).
        lot = LOT_SIZE
        assert closed.total_slippage == pytest.approx(
            calculate_slippage(110.0, lot, 1, DEFAULT_COST_CONFIG.slippage_bps_per_side, "SELL")
        )
        assert closed.total_costs > 0
        # net_pnl matches the filled-leg-only computation.
        entry_value = pos.net_debit
        exit_value = 110.0 * 1 * lot
        gross = exit_value - entry_value
        expected_net = gross - closed.total_costs - closed.total_slippage
        assert closed.gross_pnl == pytest.approx(gross)
        assert closed.net_pnl == pytest.approx(expected_net)

    def test_leg1_only_exit_pnl_is_positive_on_leg1_profit(self):
        pos = make_position("leg1_only")
        # leg1 BUY @100, exit SELL @110 -> profit before costs.
        exit_prices = {leg_market_key(24100.0, "CE"): 110.0, leg_market_key(24200.0, "CE"): 95.0}
        closed = self._close(pos, exit_prices)
        assert closed.gross_pnl > 0
        assert closed.leg_fill_status == "leg1_only"

    def test_both_legs_fill_normal_exit(self):
        pos = make_position("both")
        exit_prices = {leg_market_key(24100.0, "CE"): 110.0, leg_market_key(24200.0, "CE"): 95.0}
        closed = self._close(pos, exit_prices)
        assert closed.leg_fill_status == "both"
        # Both legs contribute: leg1 SELL @110 (credit), leg2 BUY @95 (debit).
        lot = LOT_SIZE
        exit_value = 110.0 * 1 * lot - 95.0 * 1 * lot
        entry_value = pos.net_debit
        assert closed.gross_pnl == pytest.approx(exit_value - entry_value)
        assert closed.total_slippage == pytest.approx(
            calculate_slippage(110.0, lot, 1, DEFAULT_COST_CONFIG.slippage_bps_per_side, "SELL")
            + calculate_slippage(95.0, lot, 1, DEFAULT_COST_CONFIG.slippage_bps_per_side, "BUY")
        )


class TestOneLegFillPnL:
    def test_one_leg_fill_exit_pnl_matches_manual_computation(self):
        pos = make_position("leg1_only")
        engine = engine_with_era(make_engine(make_spec()))
        exit_prices = {leg_market_key(24100.0, "CE"): 110.0, leg_market_key(24200.0, "CE"): 95.0}
        closed = engine._close_position(pos, "stop", datetime(2026, 1, 10, 15, 30), exit_prices)

        lot = engine.era_rule.lot_size
        bps = engine.cost_config.slippage_bps_per_side

        # Manual: only leg1 (filled) is exited.
        exit_action = "SELL"  # leg1 was BUY
        costs = calculate_trade_costs(exit_action, 1, 110.0, lot, engine.cost_config)
        slippage = calculate_slippage(110.0, lot, 1, bps, exit_action)
        exit_value = 110.0 * 1 * lot
        entry_value = pos.net_debit
        gross = exit_value - entry_value
        expected_net = gross - costs["total"] - slippage

        assert closed.total_slippage == pytest.approx(slippage)
        assert closed.total_costs == pytest.approx(costs["total"])
        assert closed.gross_pnl == pytest.approx(gross)
        assert closed.net_pnl == pytest.approx(expected_net)
        assert closed.leg_fill_status == "leg1_only"


class TestPerLegSlippageOnClose:
    def test_close_slippage_applied_per_leg(self):
        pos = make_position("both")
        engine = engine_with_era(make_engine(make_spec(), per_leg_slippage=True))
        exit_prices = {leg_market_key(24100.0, "CE"): 110.0, leg_market_key(24200.0, "CE"): 95.0}
        closed = engine._close_position(pos, "target", datetime(2026, 1, 10, 15, 30), exit_prices)

        lot = engine.era_rule.lot_size
        bps = engine.cost_config.slippage_bps_per_side
        expected = calculate_slippage(110.0, lot, 1, bps, "SELL") + calculate_slippage(
            95.0, lot, 1, bps, "BUY"
        )
        assert closed.total_slippage == pytest.approx(expected)
