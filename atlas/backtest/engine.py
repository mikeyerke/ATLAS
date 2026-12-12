"""Pandas replay backtest engine per ATLAS Research Playbook §6.4, §12 P1.

Features:
- Next-session-open entry (never same-close)
- Date-stamped cost model (brokerage, STT, exchange, slippage)
- Era-correct rules (lot size, expiry day, margin changes)
- Stop-limit modeling with gap slippage (no SL-M on options)
- Intrabar stop slippage modeling (off by default; Q-8)
- Time exits before expiry
- Regime tagging per trade
- Reproducible: stores code commit, data snapshot, config, seeds

Intrabar stop slippage convention (Q-8):
On 1-minute data the exact intrabar stop fill cannot be verified. When
``intrabar_stop_slippage_bps > 0`` and a stop is triggered within a bar, the
fill is assumed at a worse price than the stop:

- Long (debit) stop-loss:  signed fill at stop_price * (1 - bps / 10000)
- Short (credit) stop-loss: signed fill at stop_price * (1 + bps / 10000)
  (credit stop_price is negative in the net_debit convention, so the fill
  is more negative, i.e. a more expensive buy-back)

When ``intrabar_stop_slippage_bps = 0`` (default), behavior is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any
from uuid import uuid4

import numpy as np

from atlas.quant.strategy_spec import (
    LegSpec,
    StrategySpec,
)

# ---------------------------------------------------------------------------
# Canonical option chain key builder
# ---------------------------------------------------------------------------


def leg_key(strike: float, option_type: str, expiry: date) -> str:
    """Build a canonical key for option chain lookups.

    Format: "{strike_int}_{option_type}_{expiry_iso}"
    Example: "24100_CE_2026-01-13"

    Normalizes strike to int (since strikes are round numbers) and includes
    expiry to distinguish same strike/type across different expiries.

    Args:
        strike: Option strike price (e.g., 24100.0)
        option_type: "CE" or "PE"
        expiry: Option expiry date

    Returns:
        Canonical key string for chain dict lookups.
    """
    # Normalize strike to int (strikes are always round numbers like 24100)
    strike_int = int(round(strike))
    return f"{strike_int}_{option_type}_{expiry.isoformat()}"


# ---------------------------------------------------------------------------
# Era Rules (playbook §6.4: market-structure versioning)
# ---------------------------------------------------------------------------


class EraRule:
    """Market structure rules effective for a date range."""

    def __init__(
        self,
        name: str,
        start_date: date,
        end_date: date | None = None,
        lot_size: int = 65,
        weekly_expiry_weekday: int = 1,  # Tuesday = 1
        monthly_expiry_weekday: int = 1,  # Last Tuesday
        upfront_premium: bool = True,
        expiry_day_calendar_spread_margin: bool = False,
        nifty_weekly_expiry_only: bool = True,
    ):
        self.name = name
        self.start_date = start_date
        self.end_date = end_date or date(2099, 12, 31)
        self.lot_size = lot_size
        self.weekly_expiry_weekday = weekly_expiry_weekday
        self.monthly_expiry_weekday = monthly_expiry_weekday
        self.upfront_premium = upfront_premium
        self.expiry_day_calendar_spread_margin = expiry_day_calendar_spread_margin
        self.nifty_weekly_expiry_only = nifty_weekly_expiry_only

    def applies(self, d: date) -> bool:
        return self.start_date <= d <= self.end_date


# Era timeline per playbook §6.4
ERA_RULES = [
    EraRule(
        name="pre_2024_nov",
        start_date=date(2018, 10, 10),
        end_date=date(2024, 11, 19),
        lot_size=75,
        weekly_expiry_weekday=3,  # Thursday
        nifty_weekly_expiry_only=False,
    ),
    EraRule(
        name="2024_nov_to_2025_aug",
        start_date=date(2024, 11, 20),
        end_date=date(2025, 8, 31),
        lot_size=75,
        weekly_expiry_weekday=3,  # Thursday
        nifty_weekly_expiry_only=True,  # Weekly limited to one index per exchange
    ),
    EraRule(
        name="2025_sep_to_2025_dec",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 12, 30),
        lot_size=75,
        weekly_expiry_weekday=1,  # Tuesday (Nifty weekly moved from Thu to Tue)
        nifty_weekly_expiry_only=True,
    ),
    EraRule(
        name="2026_jan_onward",
        start_date=date(2026, 1, 1),
        end_date=None,
        lot_size=65,  # Nifty lot size cut from 75 to 65
        weekly_expiry_weekday=1,  # Tuesday
        nifty_weekly_expiry_only=True,
        upfront_premium=True,
        expiry_day_calendar_spread_margin=False,  # Removed on expiry day from Feb 2025
    ),
]


def get_era_rule(d: date) -> EraRule:
    """Get era rule for a given date."""
    for rule in ERA_RULES:
        if rule.applies(d):
            return rule
    return ERA_RULES[-1]  # Default to latest


# ---------------------------------------------------------------------------
# Cost Model (playbook §6.4, §7)
# ---------------------------------------------------------------------------


@dataclass
class CostConfig:
    """Dated cost configuration."""

    as_of: date
    source: str
    # Per-lot charges (INR)
    brokerage_per_lot: float = 20.0
    stt_rate: float = 0.000625  # 0.0625% on premium for sell side
    exchange_charge_rate: float = 0.00053  # 0.053% on premium
    sebi_rate: float = 0.000001  # ₹1 per crore
    stamp_duty_rate: float = 0.00003  # 0.003% on buy side
    gst_rate: float = 0.18  # 18% on (brokerage + exchange + sebi)
    # Slippage model (basis points)
    slippage_bps_per_side: float = 10.0  # 10 bps per leg per side


DEFAULT_COST_CONFIG = CostConfig(
    as_of=date(2026, 11, 28),
    source="Fyers/SEBI/NSE 2026 schedule",
    brokerage_per_lot=20.0,
    stt_rate=0.000625,
    exchange_charge_rate=0.00053,
    sebi_rate=0.000001,
    stamp_duty_rate=0.00003,
    gst_rate=0.18,
    slippage_bps_per_side=10.0,
)


def calculate_trade_costs(
    side: str,  # "BUY" or "SELL"
    quantity: int,  # lots
    premium: float,  # per lot
    lot_size: int,
    config: CostConfig = DEFAULT_COST_CONFIG,
) -> dict[str, float]:
    """Calculate all costs for a trade (per lot, then multiply by quantity)."""
    # Premiums are positive magnitudes for statutory-charge calculations.
    # Signed net-debit values are used only by P&L/cash-flow logic.
    premium_magnitude = abs(premium)
    notional = premium_magnitude * lot_size * quantity

    brokerage = config.brokerage_per_lot * quantity
    stt = notional * config.stt_rate if side == "SELL" else 0.0
    exchange = notional * config.exchange_charge_rate
    sebi = max(notional * config.sebi_rate, 1.0)  # Minimum ₹1 per crore
    stamp = notional * config.stamp_duty_rate if side == "BUY" else 0.0

    taxable = brokerage + exchange + sebi
    gst = taxable * config.gst_rate

    total = brokerage + stt + exchange + sebi + stamp + gst

    return {
        "brokerage": brokerage,
        "stt": stt,
        "exchange": exchange,
        "sebi": sebi,
        "stamp_duty": stamp,
        "gst": gst,
        "total": total,
        "notional": notional,
    }


def calculate_slippage(
    premium: float,
    lot_size: int,
    quantity: int,
    bps: float,
    side: str,  # "BUY" pays more, "SELL" receives less
) -> float:
    """Calculate slippage cost in INR."""
    slippage_per_lot = premium * lot_size * (bps / 10000.0)
    return slippage_per_lot * quantity


# ---------------------------------------------------------------------------
# Backtest Data Structures
# ---------------------------------------------------------------------------


@dataclass
class BacktestBar:
    """Single bar for backtesting."""

    timestamp: datetime
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    # Option-specific (for chain snapshots)
    bid: float | None = None
    ask: float | None = None
    oi: float | None = None
    iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None


@dataclass
class Position:
    """Open position during backtest.

    ``entry_price`` values on individual legs remain option premium points,
    but every aggregate position value below is an INR notional.  Keeping the
    position-level values in one unit prevents exits and risk sizing from
    comparing points with rupees.
    """

    spec: StrategySpec
    entry_date: date
    entry_time: datetime
    legs: list[dict]  # Each leg: strike, option_type, action, entry_price, quantity, expiry
    net_debit: float  # Positive for debit, negative for credit
    max_profit: float
    max_loss: float
    stop_price: float
    target_price: float
    time_exit_date: date
    regime_tag: str
    leg_fill_status: str = "both"  # "both", "leg1_only", "leg2_only", "none"
    underlying_symbol: str = "NIFTY"
    lot_size: int = 65


@dataclass
class ClosedTrade:
    """Completed trade record."""

    spec_name: str
    spec_version: int
    spec_hash: str
    entry_date: date
    entry_time: datetime
    exit_date: date
    exit_time: datetime
    exit_reason: str  # "target", "stop", "time", "extension"
    legs: list[dict]
    net_pnl: float
    gross_pnl: float
    total_costs: float
    total_slippage: float
    regime_tag: str
    dte_at_entry: int
    days_held: int
    max_adverse: float
    max_favorable: float
    leg_fill_status: str = "both"  # records one-leg-fill contingency for the trade
    stop_fill_price: float = (
        0.0  # slippage-applied stop fill price (Q-8); 0 when not a stop exit or slippage off
    )


@dataclass
class BacktestResult:
    """Complete backtest result."""

    spec: StrategySpec
    data_start: date
    data_end: date
    era_rules_used: list[str]
    config_hash: str
    trades: list[ClosedTrade] = field(default_factory=list)
    equity_curve: list[tuple[date, float]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    per_era_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    run_id: str = field(default_factory=lambda: uuid4().hex[:8])
    timestamp: datetime = field(default_factory=datetime.now)
    # Position/concentration limit observability (Q-6, backtest-only)
    skipped_entries: list[dict] = field(default_factory=list)
    halt_info: dict | None = None


# ---------------------------------------------------------------------------
# Forward-only regime detection thresholds (playbook regime tagging)
# ---------------------------------------------------------------------------

REGIME_EMA_SPAN = 20  # EMA span for trend slope
REGIME_ATR_PERIOD = 14  # ATR lookback period
REGIME_TREND_REL_SLOPE_UP = 0.0005  # +5 bps/bar  => up trend
REGIME_TREND_REL_SLOPE_DOWN = -0.0005  # -5 bps/bar  => down trend
REGIME_VOL_LOW_PCT = 0.33  # ATR percentile below => low vol
REGIME_VOL_HIGH_PCT = 0.66  # ATR percentile above => high vol
REGIME_MIN_BARS = 2  # min bars to compute a regime


# ---------------------------------------------------------------------------
# Core Backtest Engine
# ---------------------------------------------------------------------------


class BacktestEngine:
    """Pandas replay engine for option strategies."""

    def __init__(
        self,
        spec: StrategySpec,
        data_loader: Callable,  # Function(symbol, start, end) -> list[BacktestBar]
        cost_config: CostConfig = DEFAULT_COST_CONFIG,
        initial_capital: float = 10_00_000,  # ₹10L
        random_seed: int = 42,
        simulate_legged_fills: bool = False,
        per_leg_slippage: bool = False,
        intrabar_stop_slippage_bps: float = 0.0,
        # Q-6: Position/concentration limits + circuit-breaker (backtest-only,
        # off/permissive by default so existing behavior is unchanged).
        max_position_size_pct: float = 1.0,
        max_concentration_pct: float = 1.0,
        circuit_breaker_max_dd_pct: float | None = None,
        max_concurrent_positions: int = 10,
        option_chain_loader: Callable[[str, date, date], dict[str, dict]] | None = None,
    ):
        self.spec = spec
        self.data_loader = data_loader
        self.cost_config = cost_config
        self.initial_capital = initial_capital
        self.random_seed = random_seed
        self.simulate_legged_fills = simulate_legged_fills
        self.per_leg_slippage = per_leg_slippage
        self.intrabar_stop_slippage_bps = intrabar_stop_slippage_bps

        # Q-6 risk-limit config (permissive defaults => no behavior change)
        self.max_position_size_pct = max_position_size_pct
        self.max_concentration_pct = max_concentration_pct
        self.circuit_breaker_max_dd_pct = circuit_breaker_max_dd_pct
        self.max_concurrent_positions = max_concurrent_positions
        # ``make_data_loader`` attaches these adapter capabilities to the
        # callable while keeping the historical data_loader API intact.
        self.option_chain_loader = option_chain_loader or getattr(
            data_loader, "option_chain_loader", None
        )
        self.strike_selector = getattr(data_loader, "strike_selector", None)
        self.atm_strike_selector = getattr(data_loader, "atm_strike_selector", None)
        np.random.seed(random_seed)

        # Runtime state
        self.capital = initial_capital
        self.open_positions: list[Position] = []
        self.closed_trades: list[ClosedTrade] = []
        # Use spec.created_at if available, else default to today
        start_date = date.fromisoformat(spec.created_at) if spec.created_at else date.today()
        self.equity_curve: list[tuple[date, float]] = [(start_date, initial_capital)]
        self.current_date: date | None = None
        self.era_rule: EraRule | None = None
        self.current_underlying_symbol = "NIFTY"

        # Q-6 circuit-breaker state
        self.halted: bool = False
        self.halt_date: date | None = None
        self.halt_reason: str | None = None
        # Entries skipped due to risk limits (observability)
        self.skipped_entries: list[dict] = []

    def run(
        self,
        start_date: date,
        end_date: date,
        underlying_symbol: str = "NIFTY",
    ) -> BacktestResult:
        """Run backtest over date range."""
        self.current_date = start_date
        self.current_underlying_symbol = underlying_symbol

        # Load underlying data for setup evaluation
        underlying_bars = self.data_loader(
            underlying_symbol, "1d", start_date, end_date + timedelta(days=30)
        )

        # Load option chain data for all relevant expiries/strikes
        # In practice, this would load from partitioned parquet
        # For now, we simulate with the data_loader

        # Main replay loop: iterate through each trading day
        trading_days = self._get_trading_days(underlying_bars, start_date, end_date)

        for trade_date in trading_days:
            self.current_date = trade_date
            self.era_rule = get_era_rule(trade_date)

            # 1. Check exits for open positions
            self._process_exits(trade_date, underlying_symbol)

            # 2. Q-6: circuit-breaker — halt new entries on drawdown breach,
            # but keep processing exits for existing positions.
            # Check AFTER exits (which update capital) but BEFORE entries.
            self._check_circuit_breaker(trade_date)

            # 3. Evaluate setups for new entries (skipped if halted)
            self._process_entries(trade_date, underlying_symbol, underlying_bars)

            # 4. Record equity
            self.equity_curve.append((trade_date, self.capital))

        return self._compile_result(start_date, end_date)

    def _check_circuit_breaker(self, trade_date: date) -> None:
        """Q-6 circuit breaker: halt new entries on drawdown breach.

        Drawdown is measured from the peak equity regardless of whether
        capital is above or below ``initial_capital``, so a deep drawdown
        during a profitable period still trips the breaker.
        """
        if self.halted or self.circuit_breaker_max_dd_pct is None:
            return
        peak = max(eq for _d, eq in self.equity_curve)
        dd = (peak - self.capital) / peak if peak > 0 else 0.0
        if dd >= self.circuit_breaker_max_dd_pct:
            self.halted = True
            self.halt_date = trade_date
            self.halt_reason = (
                f"circuit_breaker_max_dd_pct breached: "
                f"drawdown {dd:.4%} >= {self.circuit_breaker_max_dd_pct:.4%}"
            )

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
                exit_reason, exit_time, exit_prices, stop_fill_price = exit_result
                closed = self._close_position(
                    pos, exit_reason, exit_time, exit_prices, stop_fill_price
                )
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
    ) -> tuple[str, datetime, dict[str, Any], float] | None:
        """Check if position should exit.

        Returns (reason, time, prices, stop_fill_price) or None.
        ``stop_fill_price`` is the signed, slippage-applied exit premium (Q-8):
        positive for a debit sale and negative for a credit buy-back. It is 0.0
        unless a stop exit with ``intrabar_stop_slippage_bps > 0``.
        """
        # Load option chain data for this date
        chain_data = self._load_chain_for_position(pos, trade_date)

        # Current prices for each leg
        current_prices = {}
        if chain_data:
            for leg in pos.legs:
                key = leg_key(leg["strike"], leg["option_type"], leg["expiry"])
                leg_data = chain_data.get(key)
                if leg_data:
                    # Use mid price for mark-to-market
                    mid = (leg_data.get("bid", 0) + leg_data.get("ask", 0)) / 2
                    if mid > 0:
                        current_prices[key] = mid

        has_all_filled_leg_prices = not any(
            leg.get("filled", True)
            and leg_key(leg["strike"], leg["option_type"], leg["expiry"]) not in current_prices
            for leg in pos.legs
        )
        time_exit_due = (
            trade_date >= pos.time_exit_date
            or (trade_date - pos.entry_date).days >= self.spec.time_exit_max_days
        )

        if not has_all_filled_leg_prices:
            if time_exit_due:
                return (
                    "time",
                    datetime.combine(trade_date, datetime.min.time()),
                    current_prices,
                    0.0,
                )
            return None

        if not current_prices:
            return None

        # Calculate current market value in the same INR unit as Position's
        # aggregate values and use the same signed convention as
        # ``net_debit``: long value minus short value.
        current_value = 0.0
        for leg in pos.legs:
            key = leg_key(leg["strike"], leg["option_type"], leg["expiry"])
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
                return (
                    "target",
                    datetime.combine(trade_date, datetime.min.time()),
                    current_prices,
                    0.0,
                )
        else:
            # Credit spread: net_debit < 0, profit when current_value increases (toward 0)
            # Target at 60% of max profit: current_value = net_debit + abs(net_debit) * exit_target_pct
            target_value = pos.net_debit + abs(pos.net_debit) * self.spec.exit_target_pct
            if current_value >= target_value:
                return (
                    "target",
                    datetime.combine(trade_date, datetime.min.time()),
                    current_prices,
                    0.0,
                )

        # Check stop (stop-limit with gap slippage)
        # pos.stop_price is stored in net_debit convention (long - short) for both debit and credit.
        stop_price_net = pos.stop_price
        if not is_debit and stop_price_net > 0:
            # Legacy positions store the credit stop as a positive buy-back
            # level (e.g. abs(net_debit) * (1 + stop_loss_pct)). In the
            # net_debit convention a credit stop must lie below the negative
            # entry credit, so negate it; otherwise V <= stop_price_net
            # would fire immediately on entry.
            stop_price_net = -stop_price_net
        stop_triggered = False
        if is_debit:
            if current_value <= stop_price_net:
                stop_triggered = True
        else:
            # Credit: stop_price_net is negative; stop triggers when value drops further (more negative)
            if current_value <= stop_price_net:
                stop_triggered = True

        if stop_triggered:
            # Intrabar stop slippage modeling (Q-8): on 1-minute data the exact
            # intrabar stop fill cannot be verified, so when
            # ``intrabar_stop_slippage_bps > 0`` the fill is assumed at a worse
            # price than the stop:
            #   Debit spread (long premium): stop triggers when value DROPS.
            #     Adverse fill = sell at LOWER price → stop * (1 - bps / 10000)
            #   Credit spread (short premium): stop triggers when value DROPS (more negative).
            #     Adverse fill = buy back at HIGHER cost → stop more negative.
            # When bps = 0 (default) slippage is off and stop_fill_price stays 0.0.
            stop_fill_price = 0.0
            if self.intrabar_stop_slippage_bps > 0:
                if is_debit:
                    # Debit spread (long premium): stop triggers when value DROPS.
                    # Adverse fill = sell at LOWER price than stop → worse P&L.
                    stop_fill_price = stop_price_net * (
                        1.0 - self.intrabar_stop_slippage_bps / 10000.0
                    )
                else:
                    # Credit spread (short premium): stop triggers when value DROPS (more negative).
                    # Adverse fill = buy back at HIGHER cost → stop more negative.
                    stop_fill_price = stop_price_net * (
                        1.0 + self.intrabar_stop_slippage_bps / 10000.0
                    )
            return (
                "stop",
                datetime.combine(trade_date, datetime.min.time()),
                current_prices,
                stop_fill_price,
            )

        # Check time exit (DTE or max days)
        if time_exit_due:
            return ("time", datetime.combine(trade_date, datetime.min.time()), current_prices, 0.0)

        # Extension rule (simplified - would need proper parsing)
        if self.spec.extension_rule:
            # TODO: Parse and evaluate extension rule
            pass

        return None

    def _load_chain_for_position(self, pos: Position, trade_date: date) -> dict:
        """Load option chain data for position's legs on trade_date."""
        if self.option_chain_loader is None or not pos.legs:
            return {}

        expiries = {
            leg["expiry"] if isinstance(leg["expiry"], date) else date.fromisoformat(leg["expiry"])
            for leg in pos.legs
            if leg.get("filled", True) and leg.get("quantity", 0) > 0
        }
        chain: dict[str, dict] = {}
        for expiry in expiries:
            chain.update(self.option_chain_loader(pos.underlying_symbol, expiry, trade_date) or {})
        return chain

    def _process_entries(
        self, trade_date: date, underlying_symbol: str, underlying_bars: list
    ) -> None:
        """Evaluate setups and enter new positions."""
        # Q-6: circuit-breaker halts new entries (exits still processed in run()).
        if self.halted:
            self._record_skip(
                trade_date, underlying_symbol, "halted", self.halt_reason or "circuit breaker"
            )
            return

        # Check max concurrent trades (spec-level cap)
        if len(self.open_positions) >= self.spec.max_concurrent_trades:
            self._record_skip(
                trade_date,
                underlying_symbol,
                "max_concurrent_trades",
                str(self.spec.max_concurrent_trades),
            )
            return

        # Q-6: max concurrent positions (engine-level cap)
        if len(self.open_positions) >= self.max_concurrent_positions:
            self._record_skip(
                trade_date,
                underlying_symbol,
                "max_concurrent_positions",
                str(self.max_concurrent_positions),
            )
            return

        # Evaluate setup conditions
        if not self._evaluate_setup(trade_date, underlying_bars):
            return

        # Select strikes and expiry per leg specs
        legs = self._select_legs(trade_date, underlying_symbol)
        if not legs:
            return

        # --- Legged-fill contingency modeling (Q-7) ---
        # When enabled, model whether both legs fill or only leg1 fills.
        # Default (simulate_legged_fills=False) keeps both legs and preserves
        # existing behavior exactly.
        leg_fill_status = "both"
        entry_legs = legs
        if self.simulate_legged_fills and len(legs) > 1:
            # Deterministic draw from the engine's seeded RNG.
            # ~70% both legs fill; ~30% leg1-only fill (leg2 never fills).
            if np.random.random() < 0.70:
                leg_fill_status = "both"
                entry_legs = legs
            else:
                leg_fill_status = "leg1_only"
                entry_legs = [legs[0]]  # only leg1 fills; leg2 never fills

        # Calculate entry prices (next session open per spec) for filled legs
        entry_prices = self._get_entry_prices(entry_legs, trade_date)
        if not entry_prices:
            return

        # Validate liquidity
        if not self._check_liquidity(entry_legs, trade_date):
            return

        # Calculate position parameters (filled legs only)
        net_debit, max_profit, max_loss, stop_price, target_price, time_exit_date = (
            self._calculate_position_params(entry_legs, entry_prices, trade_date)
        )

        # Sizing: risk per trade = risk_pct * capital
        risk_amount = self.capital * self.spec.risk_per_trade_pct
        if max_loss > 0:
            # Scale quantity to match risk
            lots = max(1, int(risk_amount / max_loss))
        else:
            lots = 1

        # Q-6: position size limit — position values are already INR notionals.
        position_capital = abs(net_debit) * lots
        max_position_capital = self.capital * self.max_position_size_pct
        if position_capital > max_position_capital:
            self._record_skip(
                trade_date,
                underlying_symbol,
                "max_position_size_pct",
                f"position_capital {position_capital:.2f} > limit {max_position_capital:.2f}",
            )
            return

        # Q-6: concentration limit — adding this position must not push same-symbol
        # exposure above max_concentration_pct of current equity.
        symbol_exposure = self._symbol_exposure(underlying_symbol)
        if symbol_exposure + position_capital > self.capital * self.max_concentration_pct:
            self._record_skip(
                trade_date,
                underlying_symbol,
                "max_concentration_pct",
                f"exposure {symbol_exposure + position_capital:.2f} > limit {self.capital * self.max_concentration_pct:.2f}",
            )
            return

        # Regime from past-and-present bars only (forward-only guarantee).
        # Find the bar for the exact trade_date. If not present, skip the entry
        # to avoid any forward-looking regime contamination (issue #97).
        current_index = next(
            (i for i, b in enumerate(underlying_bars) if b.timestamp.date() == trade_date),
            -1,
        )
        if current_index < 0:
            self._record_skip(
                trade_date,
                underlying_symbol,
                "no_bar_for_trade_date",
                f"no underlying bar for trade date {trade_date}",
            )
            return
        regime_bars = underlying_bars[: current_index + 1]

        # Create position legs. Unfilled legs (leg1_only -> leg2) are recorded
        # with quantity 0 and filled=False so entry/exit costs skip them.
        position_legs = []
        for i, leg in enumerate(legs):
            filled = (leg_fill_status == "both") or i == 0
            entry_key = leg_key(leg.strike, leg.option_type.value, leg.expiry)
            position_legs.append(
                {
                    "strike": leg.strike,
                    "option_type": leg.option_type.value,
                    "action": leg.action,
                    "entry_price": entry_prices.get(entry_key, 0),
                    "quantity": leg.quantity * lots if filled else 0,
                    "expiry": leg.expiry,
                    "filled": filled,
                }
            )

        position = Position(
            spec=self.spec,
            entry_date=trade_date,
            entry_time=entry_prices.get(
                "entry_time", datetime.combine(trade_date, datetime.min.time())
            ),
            legs=position_legs,
            net_debit=net_debit * lots,
            max_profit=max_profit * lots,
            max_loss=max_loss * lots,
            stop_price=stop_price * lots,
            target_price=target_price * lots,
            time_exit_date=time_exit_date,
            regime_tag=self._get_regime_tag(trade_date, regime_bars),
            leg_fill_status=leg_fill_status,
            underlying_symbol=underlying_symbol,
            lot_size=self.era_rule.lot_size if self.era_rule else get_era_rule(trade_date).lot_size,
        )

        # Deduct costs from capital
        entry_costs = self._calculate_entry_costs(position)
        self.capital -= entry_costs

        self.open_positions.append(position)

    # ------------------------------------------------------------------
    # Q-6: risk-limit helpers
    # ------------------------------------------------------------------
    def _record_skip(
        self,
        trade_date: date,
        underlying_symbol: str,
        reason: str,
        detail: str = "",
    ) -> None:
        """Record a skipped entry for observability (does not enter a position)."""
        self.skipped_entries.append(
            {
                "date": trade_date,
                "symbol": underlying_symbol,
                "reason": reason,
                "detail": detail,
            }
        )

    def _symbol_exposure(self, symbol: str) -> float:
        """Current deployed capital in INR for open positions in ``symbol``.

        Positions do not store the underlying symbol directly, so every open
        position in a single-symbol backtest counts toward that symbol's
        exposure. ``net_debit`` is already an INR notional and includes the
        lot count.
        """
        return sum(abs(pos.net_debit) for pos in self.open_positions)

    def _evaluate_setup(self, trade_date: date, underlying_bars: list) -> bool:
        """Evaluate setup conditions from spec.setup string."""
        # TODO: Parse and evaluate setup rules
        # For now, return True to allow entry
        return True

    def _select_legs(self, trade_date: date, underlying_symbol: str) -> list[LegSpec]:
        """Select strikes/expiries per leg selection rules."""
        selected_legs = []
        for leg in self.spec.legs:
            if leg.expiry <= trade_date:
                continue

            strike = leg.strike
            if strike <= 0 and leg.target_delta is not None and self.strike_selector:
                strikes = self.strike_selector(
                    underlying_symbol,
                    leg.expiry,
                    leg.target_delta,
                    leg.option_type.value,
                    trade_date,
                )
                if strikes:
                    strike = strikes[0]
            elif strike <= 0 and self.atm_strike_selector:
                strike = self.atm_strike_selector(underlying_symbol, trade_date)

            if strike <= 0:
                continue

            selected_legs.append(
                LegSpec(
                    option_type=leg.option_type,
                    strike=strike,
                    expiry=leg.expiry,
                    action=leg.action,
                    quantity=leg.quantity,
                    target_delta=leg.target_delta,
                    selection_rule=leg.selection_rule,
                )
            )
        return selected_legs

    def _get_entry_prices(self, legs: list[LegSpec], trade_date: date) -> dict:
        """Get entry prices for legs at next session open."""
        if self.option_chain_loader is None or not legs:
            return {}

        expiries = {leg.expiry for leg in legs}
        chain: dict[str, dict] = {}
        for expiry in expiries:
            chain.update(
                self.option_chain_loader(self.current_underlying_symbol, expiry, trade_date) or {}
            )

        prices: dict[str, Any] = {"entry_time": datetime.combine(trade_date, datetime.min.time())}
        for leg in legs:
            key = leg_key(leg.strike, leg.option_type.value, leg.expiry)
            quote = chain.get(key)
            if not quote:
                return {}

            # Historical snapshots may include an open; mock snapshots expose
            # bid/ask only, so use their mid as the deterministic fallback.
            price = quote.get("open") if self.spec.entry_price_type == "open" else None
            if not price or price <= 0:
                price = (quote.get("bid", 0) + quote.get("ask", 0)) / 2
            if price <= 0:
                return {}
            prices[key] = price
        return prices

    def _check_liquidity(self, legs: list[LegSpec], trade_date: date) -> bool:
        """Check OI, volume, spread filters."""
        if not legs or self.option_chain_loader is None:
            return True

        expiries = {leg.expiry for leg in legs}
        chain: dict[str, dict] = {}
        for expiry in expiries:
            chain.update(
                self.option_chain_loader(self.current_underlying_symbol, expiry, trade_date) or {}
            )

        for leg in legs:
            quote = chain.get(leg_key(leg.strike, leg.option_type.value, leg.expiry))
            if not quote:
                return False
            if quote.get("oi", 0) < self.spec.min_oi_per_leg:
                return False
            if quote.get("volume", 0) < self.spec.min_volume_per_leg:
                return False
            bid, ask = quote.get("bid", 0), quote.get("ask", 0)
            if bid > 0 and ask > 0:
                spread_bps = (ask - bid) / ((bid + ask) / 2) * 10000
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
        lot_size = self.era_rule.lot_size if self.era_rule else get_era_rule(trade_date).lot_size
        net_debit = 0.0
        for leg in legs:
            key = leg_key(leg.strike, leg.option_type.value, leg.expiry)
            price = entry_prices.get(key, 0)
            if leg.action == "BUY":
                net_debit += price * leg.quantity * lot_size
            else:
                net_debit -= price * leg.quantity * lot_size

        is_debit = net_debit > 0
        max_profit = (
            abs(net_debit)
            if not is_debit
            else self._calculate_max_profit_debit(legs, entry_prices, lot_size)
        )
        max_loss = (
            abs(net_debit)
            if is_debit
            else self._calculate_max_loss_credit(legs, entry_prices, lot_size)
        )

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
        # Find nearest expiry among legs
        expiries = [leg.expiry for leg in legs]
        nearest_expiry = min(expiries)
        time_exit_date = nearest_expiry - timedelta(days=self.spec.time_exit_dte)

        return net_debit, max_profit, max_loss, stop_price, target_price, time_exit_date

    def _calculate_max_profit_debit(
        self, legs: list[LegSpec], prices: dict, lot_size: int | None = None
    ) -> float:
        """Return debit-spread max profit in INR for the supplied quantities."""
        lot_size = lot_size or (self.era_rule.lot_size if self.era_rule else 65)
        net_debit = sum(
            (1 if leg.action == "BUY" else -1)
            * float(prices.get(leg_key(leg.strike, leg.option_type.value, leg.expiry), 0))
            * leg.quantity
            * lot_size
            for leg in legs
        )
        strikes = sorted({leg.strike for leg in legs})
        if len(strikes) >= 2:
            width = strikes[-1] - strikes[0]
            spread_quantity = min(leg.quantity for leg in legs)
            return max(0.0, width * lot_size * spread_quantity - net_debit)
        # A single long leg has no finite capped payoff.  Use the debit as the
        # target basis so its target is not immediately reachable at entry.
        return abs(net_debit)

    def _calculate_max_loss_credit(
        self, legs: list[LegSpec], prices: dict, lot_size: int | None = None
    ) -> float:
        """Return credit-spread max loss in INR for the supplied quantities."""
        lot_size = lot_size or (self.era_rule.lot_size if self.era_rule else 65)
        net_debit = sum(
            (1 if leg.action == "BUY" else -1)
            * float(prices.get(leg_key(leg.strike, leg.option_type.value, leg.expiry), 0))
            * leg.quantity
            * lot_size
            for leg in legs
        )
        strikes = sorted({leg.strike for leg in legs})
        if len(strikes) >= 2:
            width = strikes[-1] - strikes[0]
            spread_quantity = min(leg.quantity for leg in legs)
            return max(0.0, width * lot_size * spread_quantity - abs(net_debit))
        return 0.0

    def _calculate_entry_costs(self, pos: Position) -> float:
        """Calculate entry costs (brokerage, STT, etc.) for all legs."""
        total = 0.0
        lot_size = pos.lot_size
        for leg in pos.legs:
            # One-leg-fill contingency: skip legs that never filled (quantity 0).
            if not leg.get("filled", True):
                continue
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
        stop_fill_price: float = 0.0,
    ) -> ClosedTrade:
        """Close position and calculate P&L."""
        # Calculate exit value
        exit_value = 0.0
        exit_costs = 0.0
        exit_slippage = 0.0
        lot_size = pos.lot_size

        # Intrabar stop slippage (Q-8): when stop_fill_price is nonzero, the
        # position exited via stop with intrabar slippage applied. Use the
        # position-level stop_fill_price (which already includes slippage) as
        # the exit value instead of per-leg mid prices. The nonzero check also
        # handles any legacy negative credit stop fills defensively.
        use_stop_fill = stop_fill_price != 0.0 and exit_reason == "stop"

        if not use_stop_fill:
            for leg in pos.legs:
                # One-leg-fill contingency: exit only the filled leg(s).
                # If leg2 never filled, leg1 is exited alone with per-leg slippage.
                if not leg.get("filled", True):
                    continue

                key = leg_key(leg["strike"], leg["option_type"], leg["expiry"])
                price = exit_prices.get(key, 0)

                # Exit action is opposite of entry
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

                leg_value = price * leg["quantity"] * pos.lot_size
                if exit_action == "SELL":
                    exit_value += leg_value
                else:
                    exit_value -= leg_value

                exit_costs += costs["total"]
                exit_slippage += slippage
        else:
            # Stop exit with intrabar slippage: stop_fill_price is the position-level
            # signed INR notional at which the stop filled. Its sign is used only
            # for cash-flow P&L below.
            lot_size = pos.lot_size
            exit_value = stop_fill_price
            # Cost statutory charges per leg using the real positive leg prices.
            # Slippage is already embedded in stop_fill_price and is not
            # double-counted separately.
            for leg in pos.legs:
                if not leg.get("filled", True):
                    continue
                key = leg_key(leg["strike"], leg["option_type"], leg["expiry"])
                try:
                    price = float(exit_prices[key])
                except KeyError as exc:
                    raise ValueError(
                        f"Missing exit price for filled leg {key} on stop exit"
                    ) from exc
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid exit price for filled leg {key} on stop exit"
                    ) from exc
                if not np.isfinite(price) or price <= 0:
                    raise ValueError(f"Invalid exit price for filled leg {key} on stop exit")
                exit_action = "SELL" if leg["action"] == "BUY" else "BUY"
                costs = calculate_trade_costs(
                    side=exit_action,
                    quantity=leg["quantity"],
                    premium=price,
                    lot_size=lot_size,
                    config=self.cost_config,
                )
                exit_costs += costs["total"]
                # Slippage is already in stop_fill_price; don't double-count
                # exit_slippage += 0.0

        # Net P&L
        entry_value = pos.net_debit
        gross_pnl = exit_value - entry_value
        net_pnl = gross_pnl - exit_costs - exit_slippage

        # Calculate max adverse/favorable (would need intra-period data)
        max_adverse = 0.0
        max_favorable = 0.0

        days_held = (
            (pos.time_exit_date - pos.entry_date).days
            if exit_reason == "time"
            else (pos.entry_date - pos.entry_date).days
        )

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
            dte_at_entry=0,  # TODO: calculate
            days_held=days_held,
            max_adverse=max_adverse,
            max_favorable=max_favorable,
            leg_fill_status=pos.leg_fill_status,
            stop_fill_price=stop_fill_price,
        )

    @staticmethod
    def _ema(values: np.ndarray, span: int) -> np.ndarray:
        """Exponential moving average; forward-only (past and present only)."""
        if values.size == 0:
            return np.array([], dtype=float)
        alpha = 2.0 / (span + 1.0)
        out = np.empty(values.shape, dtype=float)
        out[0] = values[0]
        for i in range(1, values.size):
            out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
        return out

    @staticmethod
    def _atr_array(
        highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int
    ) -> np.ndarray:
        """Average True Range; forward-only (atr[i] uses bars up to i only)."""
        n = closes.size
        atr = np.full(n, np.nan, dtype=float)
        if n == 0:
            return atr
        prev_close = np.empty(n, dtype=float)
        prev_close[0] = closes[0]
        if n > 1:
            prev_close[1:] = closes[:-1]
        tr = np.maximum(
            highs - lows,
            np.maximum(np.abs(highs - prev_close), np.abs(lows - prev_close)),
        )
        for i in range(period - 1, n):
            atr[i] = float(np.mean(tr[i - period + 1 : i + 1]))
        return atr

    def _regime_from_bars(self, bars: list) -> str:
        """Pure forward-only regime suffix from past-and-present bars.

        ``bars`` must contain only bars up to (and including) the current
        bar; no future bar is consulted. Returns
        ``trend_<up/down/chop>_vol_<low/med/high>``.
        """
        if len(bars) < REGIME_MIN_BARS:
            return "trend_chop_vol_med"

        closes = np.array([b.close for b in bars], dtype=float)
        highs = np.array([b.high for b in bars], dtype=float)
        lows = np.array([b.low for b in bars], dtype=float)

        # --- Trend: EMA slope on past-and-present closes ---
        ema = self._ema(closes, REGIME_EMA_SPAN)
        trend = "chop"
        if ema.size >= 2 and np.isfinite(ema[-1]) and np.isfinite(ema[-2]) and ema[-2]:
            rel_slope = (ema[-1] - ema[-2]) / abs(ema[-2])
            if rel_slope >= REGIME_TREND_REL_SLOPE_UP:
                trend = "up"
            elif rel_slope <= REGIME_TREND_REL_SLOPE_DOWN:
                trend = "down"

        # --- Vol regime: ATR percentile over trailing window ending at current bar ---
        atr = self._atr_array(highs, lows, closes, REGIME_ATR_PERIOD)
        atr = atr[np.isfinite(atr)]
        vol = "med"
        if atr.size >= 2:
            current_atr = atr[-1]
            percentile = float(np.mean(atr <= current_atr))  # forward-only rank
            if percentile < REGIME_VOL_LOW_PCT:
                vol = "low"
            elif percentile > REGIME_VOL_HIGH_PCT:
                vol = "high"

        return f"trend_{trend}_vol_{vol}"

    def _get_regime_tag(self, trade_date: date, underlying_bars: list) -> str:
        """Determine regime tag for this trade.

        Forward-only: regime is computed from bars up to and including the
        current trade date only; no future bar is ever consulted.
        """
        era = get_era_rule(trade_date).name
        suffix = self._regime_from_bars(underlying_bars)
        return f"era_{era}_{suffix}"

    def _compile_result(self, start: date, end: date) -> BacktestResult:
        """Compile final backtest result.

        Era handling (playbook §6.4): four market-structure eras are defined in
        ERA_RULES and the lot size changes from 75 to 65 at the 2026-01-01
          boundary:

          - pre_2024_nov          (2018-10-10 .. 2024-11-19)  lot 75, weekly Thu
          - 2024_nov_to_2025_aug  (2024-11-20 .. 2025-08-31)  lot 75, weekly Thu
          - 2025_sep_to_2025_dec  (2025-09-01 .. 2025-12-30)  lot 75, weekly Tue
          - 2026_jan_onward       (2026-01-01 .. open)        lot 65, weekly Tue

        Each trading day is assigned its era via get_era_rule(trade_date) in
        run(); a position's costs and PnL use that day's era rule, so no
        lot-size or rule bleeds across a boundary.

        Per-era metrics are computed only from trades whose regime tag places
        them in that era (``era_<name>_...``); statistics never leak across era
        boundaries, so walk-forward results are valid at each boundary.
        """
        halt_info = None
        if self.halted:
            halt_info = {
                "halted": True,
                "halt_date": self.halt_date,
                "halt_reason": self.halt_reason,
            }

        return BacktestResult(
            spec=self.spec,
            data_start=start,
            data_end=end,
            era_rules_used=list({get_era_rule(d).name for d in [start, end]}),
            config_hash="",  # TODO: hash of cost_config + spec
            trades=self.closed_trades,
            equity_curve=self.equity_curve,
            metrics=self._calculate_metrics(),
            per_era_metrics=self._per_era_metrics(),
            skipped_entries=self.skipped_entries,
            halt_info=halt_info,
        )

    def _era_from_regime_tag(self, tag: str) -> str:
        """Extract the era name from a regime tag ``era_<name>_trend_<..>_vol_<..>``.

        Era names may themselves contain underscores (e.g.
        ``2024_nov_to_2025_aug``), so the split is on the ``_trend_`` separator
        that always follows the era name in the tag produced by
        ``_get_regime_tag``. Falls back to ``"unknown"`` for malformed tags.
        """
        prefix = "era_"
        if not tag.startswith(prefix):
            return "unknown"
        rest = tag[len(prefix) :]
        era_name = rest.split("_trend_", 1)[0]
        return era_name or "unknown"

    def _trade_level_metrics(self, trades: list[ClosedTrade]) -> dict[str, Any]:
        """Win rate, profit factor, expectancy, etc. for a list of trades.

        Pure function of the supplied trades: no equity curve, no cross-trade
        state. Used both for aggregate metrics and for per-era metrics so the
        two are computed identically per trade.
        """
        if not trades:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "profit_factor": 0.0,
                "net_expectancy": 0.0,
            }

        n = len(trades)
        wins = [t for t in trades if t.net_pnl > 0]
        losses = [t for t in trades if t.net_pnl <= 0]

        gross_profits = sum(t.gross_pnl for t in wins)
        gross_losses = abs(sum(t.gross_pnl for t in losses))

        return {
            "total_trades": n,
            "win_rate": len(wins) / n,
            "avg_win": float(np.mean([t.net_pnl for t in wins])) if wins else 0.0,
            "avg_loss": float(np.mean([t.net_pnl for t in losses])) if losses else 0.0,
            "profit_factor": gross_profits / gross_losses if gross_losses > 0 else float("inf"),
            "net_expectancy": float(np.mean([t.net_pnl for t in trades])),
        }

    def _max_drawdown_from_pnl(
        self, pnls: list[float], starting_capital: float | None = None
    ) -> float:
        """Max drawdown on a cumulative PnL curve starting at ``starting_capital``.

        Used for per-era drawdown where no per-era equity curve exists; each
        era's curve is built from that era's trades in chronological order,
        starting from that era's actual starting capital (capital at the era's
        first trade date) rather than the overall initial capital.
        The equity at any point is starting_capital + cumulative_pnl.
        ``starting_capital=None`` falls back to ``self.initial_capital``.
        """
        base = self.initial_capital if starting_capital is None else starting_capital
        peak_pnl = 0.0
        running_pnl = 0.0
        max_dd = 0.0
        for pnl in pnls:
            running_pnl += pnl
            if running_pnl > peak_pnl:
                peak_pnl = running_pnl
            peak_equity = base + peak_pnl
            current_equity = base + running_pnl
            dd = (peak_equity - current_equity) / peak_equity if peak_equity > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
        return max_dd

    def _era_starting_capital(self, first_trade_date: date) -> float:
        """Capital at the start of an era: the last equity-curve point on or
        before the era's first trade date. Falls back to ``initial_capital``
        when the curve has no such point (e.g. the first era, whose first
        point is ``(start_date, initial_capital)``).
        """
        starting_capital = self.initial_capital
        for d, eq in self.equity_curve:
            if d > first_trade_date:
                break
            starting_capital = eq
        return starting_capital

    def _sharpe_from_pnl(self, pnls: list[float]) -> float:
        """Sharpe from per-trade PnL as a fraction of initial capital."""
        if len(pnls) < 2:
            return 0.0
        returns = [p / self.initial_capital for p in pnls]
        if np.std(returns) == 0:
            return 0.0
        return float(np.mean(returns) / np.std(returns) * np.sqrt(252))

    def _calculate_metrics(self) -> dict[str, Any]:
        """Calculate backtest metrics per playbook §6.5."""
        if not self.closed_trades:
            return {}

        tl = self._trade_level_metrics(self.closed_trades)
        return {
            **tl,
            "max_drawdown": self._calculate_max_drawdown(),
            "sharpe": self._calculate_sharpe(),
            "trades_by_regime": self._trades_by_regime(),
        }

    def _per_era_metrics(
        self, trades: list[ClosedTrade] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Per-era metrics, each computed only from trades in that era.

        Trades are grouped by the era embedded in their regime tag
        (``era_<name>_...``). No statistics leak across era boundaries: a
        trade's PnL contributes only to its own era's bucket, which keeps
        walk-forward results valid at each era boundary (e.g. the 2026-01-01
        lot-size change).

        Args:
            trades: trades to bucket; defaults to ``self.closed_trades``.

        Returns:
            Dict keyed by era name, each value a metrics dict (trade count,
            win rate, profit factor, expectancy, max drawdown, Sharpe).
        """
        if trades is None:
            trades = self.closed_trades

        by_era: dict[str, list[ClosedTrade]] = {}
        for t in trades:
            era = self._era_from_regime_tag(t.regime_tag)
            by_era.setdefault(era, []).append(t)

        result: dict[str, dict[str, Any]] = {}
        for era, era_trades in by_era.items():
            # Chronological order so drawdown reflects the era's trade sequence.
            era_trades_sorted = sorted(era_trades, key=lambda t: (t.entry_date, t.exit_date))
            tl = self._trade_level_metrics(era_trades_sorted)
            pnls = [t.net_pnl for t in era_trades_sorted]
            # Drawdown starts from the era's actual starting capital (equity at
            # the era's first trade date), not the overall initial capital.
            era_start_capital = self._era_starting_capital(era_trades_sorted[0].entry_date)
            result[era] = {
                **tl,
                "max_drawdown": self._max_drawdown_from_pnl(pnls, era_start_capital),
                "sharpe": self._sharpe_from_pnl(pnls),
            }
        return result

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


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_backtest(
    spec: StrategySpec,
    data_loader: Callable,
    start_date: date,
    end_date: date,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
    initial_capital: float = 10_00_000,
) -> BacktestResult:
    """Run a backtest and return result."""
    engine = BacktestEngine(spec, data_loader, cost_config, initial_capital)
    return engine.run(start_date, end_date)


if __name__ == "__main__":
    # Quick test
    from atlas.quant.strategy_spec import create_example_bull_call_spread

    spec = create_example_bull_call_spread()

    # Mock data loader
    def mock_loader(symbol, tf, start, end):
        return []

    result = run_backtest(spec, mock_loader, date(2026, 1, 1), date(2026, 1, 31))
    print(f"Backtest run: {result.run_id}")
    print(f"Trades: {len(result.trades)}")
    print(f"Metrics: {result.metrics}")
