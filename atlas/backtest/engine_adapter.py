"""Backtest engine integrated with ATLAS data adapter."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any
from uuid import uuid4

import numpy as np

from atlas.backtest.data_adapter import BacktestDataAdapter
from atlas.backtest.engine import (
    DEFAULT_COST_CONFIG,
    BacktestBar,
    BacktestResult,
    ClosedTrade,
    CostConfig,
    EraRule,
    Position,
    calculate_slippage,
    calculate_trade_costs,
    get_era_rule,
    leg_key,
)
from atlas.quant.strategy_spec import (
    LegSpec,
    StrategySpec,
)


class AdaptiveBacktestEngine:
    """Backtest engine that uses BacktestDataAdapter for option chain data."""

    def __init__(
        self,
        spec: StrategySpec,
        data_adapter: BacktestDataAdapter,
        cost_config: CostConfig = DEFAULT_COST_CONFIG,
        initial_capital: float = 10_00_000,
        random_seed: int = 42,
    ):
        self.spec = spec
        self.data_adapter = data_adapter
        self.cost_config = cost_config
        self.initial_capital = initial_capital
        self.random_seed = random_seed
        np.random.seed(random_seed)

        # Runtime state
        self.capital = initial_capital
        self.open_positions: list[Position] = []
        self.closed_trades: list[ClosedTrade] = []
        self.equity_curve: list[tuple[date, float]] = []
        self.current_date: date | None = None
        self.era_rule: EraRule | None = None

    def run(
        self,
        start_date: date,
        end_date: date,
        underlying_symbol: str = "NIFTY",
    ) -> BacktestResult:
        """Run backtest over date range."""
        self.current_date = start_date

        # Load underlying data for setup evaluation
        underlying_bars = self.data_adapter.load_underlying_bars(
            underlying_symbol, "1d", start_date, end_date + timedelta(days=30)
        )

        # Initialize equity curve with starting capital
        self.equity_curve = [(start_date, self.initial_capital)]

        # Main replay loop: iterate through each trading day
        trading_days = self._get_trading_days(underlying_bars, start_date, end_date)

        for trade_date in trading_days:
            self.current_date = trade_date
            self.era_rule = get_era_rule(trade_date)

            # 1. Check exits for open positions
            self._process_exits(trade_date, underlying_symbol)

            # 2. Evaluate setups for new entries
            self._process_entries(trade_date, underlying_symbol, underlying_bars)

            # 3. Record equity
            self.equity_curve.append((trade_date, self.capital))

        return self._compile_result(start_date, end_date)

    def _get_trading_days(
        self,
        bars: list[BacktestBar],
        start: date,
        end: date,
    ) -> list[date]:
        """Extract unique trading days from bars."""
        days = set()
        for bar in bars:
            d = bar.timestamp.date()
            if start <= d <= end:
                days.add(d)
        return sorted(days)

    def _process_exits(self, trade_date: date, underlying_symbol: str) -> None:
        """Check and execute exits for all open positions."""
        remaining = []
        for pos in self.open_positions:
            exit_result = self._check_exit(pos, trade_date, underlying_symbol)
            if exit_result:
                exit_reason, exit_time, exit_prices = exit_result
                closed = self._close_position(pos, exit_reason, exit_time, exit_prices)
                self.closed_trades.append(closed)
                self.capital += closed.net_pnl
            else:
                remaining.append(pos)
        self.open_positions = remaining

    def _check_exit(
        self,
        pos: Position,
        trade_date: date,
        underlying_symbol: str,
    ) -> tuple[str, datetime, dict] | None:
        """Check if position should exit. Returns (reason, time, prices) or None."""
        # Load option chain data for this date
        # Use the first leg's expiry for the chain
        if not pos.legs:
            return None

        first_leg = pos.legs[0]
        expiry = first_leg["expiry"]
        if isinstance(expiry, str):
            expiry = date.fromisoformat(expiry)

        chain_data = self.data_adapter.load_option_chain(underlying_symbol, expiry, trade_date)
        if not chain_data:
            return None

        # Current prices for each leg
        current_prices = {}
        for leg in pos.legs:
            # Chain data keys are canonical format with expiry
            expiry = leg["expiry"]
            if isinstance(expiry, str):
                expiry = date.fromisoformat(expiry)
            key = leg_key(leg["strike"], leg["option_type"], expiry)
            leg_data = chain_data.get(key)
            if leg_data:
                # Use mid price for mark-to-market
                mid = (leg_data.get("bid", 0) + leg_data.get("ask", 0)) / 2
                if mid > 0:
                    current_prices[key] = mid

        if not current_prices:
            return None

        # Calculate current market value in the same INR unit as Position's
        # aggregate values and use the same signed convention as
        # ``net_debit``: long value minus short value.
        current_value = 0.0
        for leg in pos.legs:
            leg_expiry = leg["expiry"]
            if isinstance(leg_expiry, str):
                leg_expiry = date.fromisoformat(leg_expiry)
            key = leg_key(leg["strike"], leg["option_type"], leg_expiry)
            price = current_prices.get(key, 0)
            leg_value = price * leg["quantity"] * pos.lot_size
            if leg["action"] == "BUY":
                current_value += leg_value  # Long leg: positive (asset value)
            else:
                current_value -= leg_value  # Short leg: negative (liability)

        is_debit = pos.net_debit > 0

        # Check target
        if is_debit:
            # Debit spread: net_debit > 0, profit when current_value increases
            target_value = pos.net_debit + pos.max_profit * self.spec.exit_target_pct
            if current_value >= target_value:
                return ("target", datetime.combine(trade_date, datetime.min.time()), current_prices)
        else:
            # Credit spread: net_debit < 0, profit when current_value increases (toward 0)
            # Target at 60% of max profit: current_value = net_debit + abs(net_debit) * exit_target_pct
            target_value = pos.net_debit + abs(pos.net_debit) * self.spec.exit_target_pct
            if current_value >= target_value:
                return ("target", datetime.combine(trade_date, datetime.min.time()), current_prices)

        # Check stop (stop-limit with gap slippage)
        # pos.stop_price is stored in net_debit convention (long - short) for both debit and credit.
        stop_price_net = pos.stop_price
        if not is_debit and stop_price_net > 0:
            # Legacy positions store the credit stop as a positive buy-back
            # level; in the net_debit convention it must be negative (below
            # the entry credit), otherwise the stop fires immediately.
            stop_price_net = -stop_price_net
        if is_debit:
            if current_value <= stop_price_net:
                return ("stop", datetime.combine(trade_date, datetime.min.time()), current_prices)
        else:
            # Credit: stop_price_net is negative; stop triggers when value drops further (more negative)
            if current_value <= stop_price_net:
                return ("stop", datetime.combine(trade_date, datetime.min.time()), current_prices)

        # Check time exit (DTE or max days)
        if trade_date >= pos.time_exit_date:
            return ("time", datetime.combine(trade_date, datetime.min.time()), current_prices)

        # Check max days held
        days_held = (trade_date - pos.entry_date).days
        if days_held >= self.spec.time_exit_max_days:
            return ("time", datetime.combine(trade_date, datetime.min.time()), current_prices)

        return None

    def _process_entries(
        self, trade_date: date, underlying_symbol: str, underlying_bars: list
    ) -> None:
        """Evaluate setups and enter new positions."""
        # Check max concurrent trades
        if len(self.open_positions) >= self.spec.max_concurrent_trades:
            return

        # Evaluate setup conditions
        if not self._evaluate_setup(trade_date, underlying_bars):
            return

        # Select strikes and expiry per leg specs
        legs = self._select_legs(trade_date, underlying_symbol)
        if not legs:
            return

        # Calculate entry prices (next session open per spec)
        entry_prices = self._get_entry_prices(legs, trade_date, underlying_symbol)
        if not entry_prices:
            return

        # Validate liquidity
        if not self._check_liquidity(legs, trade_date, underlying_symbol):
            return

        # Calculate position parameters
        net_debit, max_profit, max_loss, stop_price, target_price, time_exit_date = (
            self._calculate_position_params(legs, entry_prices, trade_date)
        )

        # Sizing: risk per trade = risk_pct * capital
        risk_amount = self.capital * self.spec.risk_per_trade_pct
        if max_loss > 0:
            lots = max(1, int(risk_amount / max_loss))
        else:
            lots = 1

        # Create position
        position = Position(
            spec=self.spec,
            entry_date=trade_date,
            entry_time=entry_prices.get(
                "entry_time", datetime.combine(trade_date, datetime.min.time())
            ),
            legs=[
                {
                    "strike": leg.strike,
                    "option_type": leg.option_type.value,
                    "action": leg.action,
                    "entry_price": entry_prices.get(
                        leg_key(leg.strike, leg.option_type.value, leg.expiry), 0
                    ),
                    "quantity": leg.quantity * lots,
                    "expiry": leg.expiry,
                }
                for leg in legs
            ],
            net_debit=net_debit * lots,
            max_profit=max_profit * lots,
            max_loss=max_loss * lots,
            stop_price=stop_price * lots,
            target_price=target_price * lots,
            time_exit_date=time_exit_date,
            regime_tag=self._get_regime_tag(trade_date, underlying_bars),
            lot_size=self.era_rule.lot_size if self.era_rule else 65,
        )

        # Deduct costs from capital
        entry_costs = self._calculate_entry_costs(position)
        self.capital -= entry_costs

        self.open_positions.append(position)

    def _evaluate_setup(self, trade_date: date, underlying_bars: list) -> bool:
        """Evaluate setup conditions from spec.setup string."""
        # TODO: Parse and evaluate setup rules
        # For now, enter on every trading day for testing
        return True

    def _select_legs(self, trade_date: date, underlying_symbol: str) -> list[LegSpec]:
        """Select strikes/expiries per leg selection rules."""
        selected_legs = []

        for leg_spec in self.spec.legs:
            # Get expiry
            if leg_spec.expiry and leg_spec.expiry <= trade_date:
                continue  # Expired

            if leg_spec.target_delta:
                # Find strikes near target delta
                strikes = self.data_adapter.get_strikes_for_delta(
                    underlying_symbol,
                    leg_spec.expiry,
                    leg_spec.target_delta,
                    leg_spec.option_type.value,
                    trade_date,
                )
                if not strikes:
                    continue
                strike = strikes[0]
            else:
                # Use ATM or specified strike
                strike = (
                    leg_spec.strike
                    if leg_spec.strike > 0
                    else self.data_adapter.get_atm_strike(underlying_symbol, trade_date)
                )

            # Create selected leg
            selected_legs.append(
                LegSpec(
                    option_type=leg_spec.option_type,
                    strike=strike,
                    expiry=leg_spec.expiry,
                    action=leg_spec.action,
                    quantity=leg_spec.quantity,
                    target_delta=leg_spec.target_delta,
                    selection_rule=leg_spec.selection_rule,
                )
            )

        return selected_legs

    def _get_entry_prices(
        self, legs: list[LegSpec], trade_date: date, underlying_symbol: str
    ) -> dict:
        """Get entry prices for legs at next session open."""
        # Use first leg's expiry for chain
        if not legs:
            return {}

        expiry = legs[0].expiry
        chain_data = self.data_adapter.load_option_chain(underlying_symbol, expiry, trade_date)

        prices = {"entry_time": datetime.combine(trade_date, datetime.min.time())}

        for leg in legs:
            # Chain data keys are canonical format with expiry
            key = leg_key(leg.strike, leg.option_type.value, leg.expiry)
            leg_data = chain_data.get(key)
            if leg_data:
                # Use mid price for entry
                mid = (leg_data.get("bid", 0) + leg_data.get("ask", 0)) / 2
                prices[key] = mid

        return prices

    def _check_liquidity(
        self, legs: list[LegSpec], trade_date: date, underlying_symbol: str
    ) -> bool:
        """Check OI, volume, spread filters."""
        if not legs:
            return False

        expiry = legs[0].expiry
        chain_data = self.data_adapter.load_option_chain(underlying_symbol, expiry, trade_date)

        for leg in legs:
            key = leg_key(leg.strike, leg.option_type.value, leg.expiry)
            leg_data = chain_data.get(key)
            if not leg_data:
                return False

            # Check OI
            if leg_data.get("oi", 0) < self.spec.min_oi_per_leg:
                return False

            # Check volume
            if leg_data.get("volume", 0) < self.spec.min_volume_per_leg:
                return False

            # Check spread
            bid = leg_data.get("bid", 0)
            ask = leg_data.get("ask", 0)
            if bid > 0 and ask > 0:
                mid = (bid + ask) / 2
                spread_bps = (ask - bid) / mid * 10000
                if spread_bps > self.spec.max_spread_bps:
                    return False

        return True

    def _calculate_position_params(
        self,
        legs: list[LegSpec],
        entry_prices: dict,
        trade_date: date,
    ) -> tuple[float, float, float, float, float, date]:
        """Calculate net debit/credit, max profit/loss, stop, target, time exit."""
        lot_size = self.data_adapter.get_lot_size("NIFTY", trade_date)
        net_debit = 0.0
        for leg in legs:
            price = entry_prices.get(leg_key(leg.strike, leg.option_type.value, leg.expiry), 0)
            if leg.action == "BUY":
                net_debit += price * leg.quantity * lot_size
            else:
                net_debit -= price * leg.quantity * lot_size

        is_debit = net_debit > 0

        if is_debit:
            # Debit spread: max profit = width - debit
            strikes = sorted({leg.strike for leg in legs})
            if len(strikes) >= 2:
                width = strikes[-1] - strikes[0]
                spread_quantity = min(leg.quantity for leg in legs)
                max_profit = width * lot_size * spread_quantity - net_debit
                max_loss = net_debit
            else:
                max_profit = abs(net_debit)
                max_loss = net_debit
        else:
            # Credit spread: max profit = credit, max loss = width - credit
            strikes = sorted({leg.strike for leg in legs})
            if len(strikes) >= 2:
                width = strikes[-1] - strikes[0]
                max_profit = abs(net_debit)
                spread_quantity = min(leg.quantity for leg in legs)
                max_loss = max(0.0, width * lot_size * spread_quantity - abs(net_debit))
            else:
                max_profit = abs(net_debit)
                max_loss = 0

        # Stop loss and target in net_debit convention (long - short, same as net_debit).
        # Debit: net_debit > 0, stop lowers value, target raises value.
        # Credit: net_debit < 0, stop lowers value (more negative), target raises value (toward 0).
        if is_debit:
            stop_price = net_debit * (1 - self.spec.stop_loss_pct)
            target_price = net_debit + max_profit * self.spec.exit_target_pct
        else:
            # Credit: net_debit < 0
            # Stop: value drops further (more negative) by stop_loss_pct of credit
            stop_price = net_debit * (1 + self.spec.stop_loss_pct)
            # Target: value rises toward 0 by exit_target_pct of max profit (credit received)
            target_price = net_debit * (1 - self.spec.exit_target_pct)

        # Time exit: DTE or max days
        expiries = [leg.expiry for leg in legs]
        nearest_expiry = min(expiries)
        time_exit_date = nearest_expiry - timedelta(days=self.spec.time_exit_dte)

        return net_debit, max_profit, max_loss, stop_price, target_price, time_exit_date

    def _calculate_entry_costs(self, pos: Position) -> float:
        """Calculate entry costs (brokerage, STT, etc.) for all legs."""
        total = 0.0
        lot_size = pos.lot_size

        for leg in pos.legs:
            costs = calculate_trade_costs(
                side=leg["action"],
                quantity=leg["quantity"],
                premium=leg["entry_price"],
                lot_size=lot_size,
                config=self.cost_config,
            )
            # Add slippage
            slippage = calculate_slippage(
                premium=leg["entry_price"],
                lot_size=lot_size,
                quantity=leg["quantity"],
                bps=self.cost_config.slippage_bps_per_side,
                side=leg["action"],
            )
            total += costs["total"] + slippage
        return total

    def _close_position(
        self,
        pos: Position,
        exit_reason: str,
        exit_time: datetime,
        exit_prices: dict,
    ) -> ClosedTrade:
        """Close position and calculate P&L."""
        exit_value = 0.0
        exit_costs = 0.0
        exit_slippage = 0.0

        lot_size = pos.lot_size

        for leg in pos.legs:
            # Chain data keys are canonical format with expiry
            expiry = leg["expiry"]
            if isinstance(expiry, str):
                expiry = date.fromisoformat(expiry)
            key = leg_key(leg["strike"], leg["option_type"], expiry)
            price = exit_prices.get(key, 0)

            exit_action = "SELL" if leg["action"] == "BUY" else "BUY"

            costs = calculate_trade_costs(
                side=exit_action,
                quantity=leg["quantity"],
                premium=price,
                lot_size=lot_size,
                config=self.cost_config,
            )
            slippage = calculate_slippage(
                premium=price,
                lot_size=lot_size,
                quantity=leg["quantity"],
                bps=self.cost_config.slippage_bps_per_side,
                side=exit_action,
            )

            leg_value = price * leg["quantity"] * lot_size
            if exit_action == "SELL":
                exit_value += leg_value
            else:
                exit_value -= leg_value

            exit_costs += costs["total"]
            exit_slippage += slippage

        entry_value = pos.net_debit
        gross_pnl = exit_value - entry_value
        net_pnl = gross_pnl - exit_costs - exit_slippage

        days_held = (exit_time.date() - pos.entry_date).days

        return ClosedTrade(
            spec_name=self.spec.name,
            spec_version=self.spec.version,
            spec_hash=self.spec.spec_hash,
            entry_date=pos.entry_date,
            entry_time=pos.entry_time,
            exit_date=exit_time.date(),
            exit_time=exit_time,
            exit_reason=exit_reason,
            legs=pos.legs,
            net_pnl=net_pnl,
            gross_pnl=gross_pnl,
            total_costs=exit_costs,
            total_slippage=exit_slippage,
            regime_tag=pos.regime_tag,
            dte_at_entry=0,
            days_held=days_held,
            max_adverse=0.0,
            max_favorable=0.0,
        )

    def _get_regime_tag(self, trade_date: date, underlying_bars: list) -> str:
        """Determine regime tag for this trade."""
        era = get_era_rule(trade_date).name
        return f"era_{era}"

    def _compile_result(self, start: date, end: date) -> BacktestResult:
        """Compile final backtest result."""
        return BacktestResult(
            spec=self.spec,
            data_start=start,
            data_end=end,
            era_rules_used=list({get_era_rule(d).name for d in [start, end]}),
            config_hash="",
            trades=self.closed_trades,
            equity_curve=self.equity_curve,
            metrics=self._calculate_metrics(),
            run_id=uuid4().hex[:8],
            timestamp=datetime.now(),
        )

    def _calculate_metrics(self) -> dict[str, Any]:
        """Calculate backtest metrics per playbook §6.5."""
        if not self.closed_trades:
            return {}

        trades = self.closed_trades
        n = len(trades)
        wins = [t for t in trades if t.net_pnl > 0]
        losses = [t for t in trades if t.net_pnl <= 0]

        gross_profits = sum(t.gross_pnl for t in wins)
        gross_losses = abs(sum(t.gross_pnl for t in losses))

        return {
            "total_trades": n,
            "win_rate": len(wins) / n if n > 0 else 0,
            "avg_win": np.mean([t.net_pnl for t in wins]) if wins else 0,
            "avg_loss": np.mean([t.net_pnl for t in losses]) if losses else 0,
            "profit_factor": gross_profits / gross_losses if gross_losses > 0 else float("inf"),
            "net_expectancy": np.mean([t.net_pnl for t in trades]),
            "max_drawdown": self._calculate_max_drawdown(),
            "sharpe": self._calculate_sharpe(),
            "trades_by_regime": self._trades_by_regime(),
        }

    def _calculate_max_drawdown(self) -> float:
        """Calculate max drawdown from equity curve."""
        if len(self.equity_curve) < 2:
            return 0.0
        equity = [e[1] for e in self.equity_curve]
        peak = equity[0]
        max_dd = 0.0
        for v in equity:
            if v > peak:
                peak = v
            dd = (peak - v) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
        return max_dd

    def _calculate_sharpe(self) -> float:
        """Calculate Sharpe ratio (simplified)."""
        if len(self.closed_trades) < 2:
            return 0.0
        returns = [t.net_pnl / self.initial_capital for t in self.closed_trades]
        if np.std(returns) == 0:
            return 0.0
        return float(np.mean(returns) / np.std(returns) * np.sqrt(252))  # type: ignore[return-value]

    def _trades_by_regime(self) -> dict[str, int]:
        """Count trades by regime tag."""
        counts: dict[str, int] = {}
        for t in self.closed_trades:
            counts[t.regime_tag] = counts.get(t.regime_tag, 0) + 1
        return counts


def run_adaptive_backtest(
    spec: StrategySpec,
    data_adapter: BacktestDataAdapter,
    start_date: date,
    end_date: date,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
    initial_capital: float = 10_00_000,
) -> BacktestResult:
    """Run a backtest with data adapter and return result."""
    engine = AdaptiveBacktestEngine(spec, data_adapter, cost_config, initial_capital)
    return engine.run(start_date, end_date)


if __name__ == "__main__":
    # Quick test
    from atlas.backtest.data_adapter import create_backtest_adapter
    from atlas.quant.strategy_spec import create_example_bull_call_spread

    spec = create_example_bull_call_spread()
    adapter = create_backtest_adapter(use_mock=True)

    result = run_adaptive_backtest(spec, adapter, date(2026, 1, 1), date(2026, 3, 31))
    print(f"Backtest run: {result.run_id}")
    print(f"Trades: {len(result.trades)}")
    print(f"Metrics: {result.metrics}")
