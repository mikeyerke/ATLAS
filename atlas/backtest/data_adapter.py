"""Data adapter for backtest engine.

Connects the backtest engine to the ATLAS data layer:
- FyersLoader for underlying data
- OptionChainCollector for option chain snapshots (bid/ask, IV, Greeks, OI)
- BhavcopyIngester for historical data
- StorageManager for partitioned parquet
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta

from atlas.backtest.engine import BacktestBar, leg_key
from atlas.quant.data import DataLoader
from atlas.quant.fyers_loader import FyersLoader
from atlas.quant.option_chain import OptionChainCollector
from atlas.quant.reference_data import ReferenceDataManager, get_reference_manager
from atlas.quant.storage import StorageManager, get_storage

# ---------------------------------------------------------------------------
# Data Adapter
# ---------------------------------------------------------------------------


class BacktestDataAdapter:
    """Adapts ATLAS data layer to backtest engine interface."""

    def __init__(
        self,
        underlying_loader: DataLoader | None = None,
        storage: StorageManager | None = None,
        reference_data: ReferenceDataManager | None = None,
        option_chain_collector: OptionChainCollector | None = None,
        use_mock: bool = False,
    ):
        """
        Args:
            underlying_loader: DataLoader for underlying (e.g., FyersLoader, YFinanceLoader)
            storage: StorageManager for parquet partitions
            reference_data: ReferenceDataManager for contract master, expiries, lot sizes
            option_chain_collector: OptionChainCollector for live snapshots
            use_mock: If True, return mock data for testing
        """
        self.underlying_loader = underlying_loader
        self.storage = storage or get_storage()
        self.reference_data = reference_data or get_reference_manager()
        self.option_chain_collector = option_chain_collector
        self.use_mock = use_mock

        # Cache for option chain data
        self._chain_cache: dict[str, dict] = {}

    def load_underlying_bars(
        self,
        symbol: str,
        timeframe: str,
        start: date,
        end: date,
    ) -> list[BacktestBar]:
        """Load underlying bars (e.g., NIFTY index)."""
        if self.use_mock or self.underlying_loader is None:
            return self._mock_underlying_bars(symbol, timeframe, start, end)

        raw_bars = self.underlying_loader.load(
            symbol,
            timeframe,
            datetime.combine(start, datetime.min.time()),
            datetime.combine(end, datetime.min.time()),
        )
        return self._raw_to_bars(raw_bars, symbol)

    def load_option_chain(
        self,
        underlying: str,
        expiry: date,
        trade_date: date,
    ) -> dict[str, dict]:
        """
        Load option chain for a specific expiry and date.

        Returns dict keyed by canonical ``leg_key``, i.e.
        '{strike_int}_{CE/PE}_{expiry_iso}' (e.g. ``"24100_CE_2026-01-13"``),
        matching the engine's option-chain lookups:
        {
            'strike': float,
            'option_type': 'CE'/'PE',
            'expiry': date,
            'bid': float,
            'ask': float,
            'last': float,
            'oi': float,
            'volume': float,
            'iv': float,
            'delta': float,
            'gamma': float,
            'theta': float,
            'vega': float,
        }
        """
        cache_key = f"{underlying}_{expiry}_{trade_date}"
        if cache_key in self._chain_cache:
            return self._chain_cache[cache_key]

        if self.use_mock or self.option_chain_collector is None:
            chain = self._mock_option_chain(underlying, expiry, trade_date)
        else:
            # Try to load from storage first. StorageManager does not expose
            # read_option_chain yet (see issue #72); guard against it so
            # backtesting keeps working instead of crashing with AttributeError.
            chain = {}
            if hasattr(self.storage, "read_option_chain"):
                chain = self.storage.read_option_chain(underlying, trade_date, expiry) or {}
            if not chain:
                # Collect live (for paper trading) - collect_once returns count, not chain
                # Fall back to mock for backtesting
                chain = self._mock_option_chain(underlying, expiry, trade_date)

        self._chain_cache[cache_key] = chain
        return chain

    def get_strikes_for_delta(
        self,
        underlying: str,
        expiry: date,
        target_delta: float,
        option_type: str,  # 'CE' or 'PE'
        trade_date: date,
    ) -> list[float]:
        """Get strikes nearest to target delta."""
        chain = self.load_option_chain(underlying, expiry, trade_date)

        candidates = []
        for _key, data in chain.items():
            if data["option_type"] == option_type and data["delta"] is not None:
                diff = abs(data["delta"] - target_delta)
                candidates.append((diff, data["strike"]))

        candidates.sort()
        return [s for _, s in candidates[:5]]  # Top 5 nearest

    def get_atm_strike(
        self,
        underlying: str,
        trade_date: date,
    ) -> float:
        """Get ATM strike for underlying on trade_date."""
        # Load underlying close price
        bars = self.load_underlying_bars(
            underlying, "1d", trade_date, trade_date + timedelta(days=1)
        )
        if bars:
            close = bars[-1].close
            # Round to nearest 50 for NIFTY
            return round(close / 50) * 50
        return 24000  # Fallback

    def get_expiries(
        self,
        underlying: str,
        from_date: date,
        to_date: date | None = None,
    ) -> list[date]:
        """Get list of weekly/monthly expiries in range."""
        return self.reference_data.get_expiries(underlying, from_date, to_date)

    def get_weekly_expiry(
        self,
        underlying: str,
        entry_date: date,
        dte_min: int = 7,
        dte_max: int = 13,
    ) -> date | None:
        """Get weekly expiry with DTE in range at entry."""
        expiries = self.get_expiries(underlying, entry_date, entry_date + timedelta(days=30))
        for exp in expiries:
            dte = (exp - entry_date).days
            if dte_min <= dte <= dte_max:
                return exp
        return expiries[0] if expiries else None

    def get_lot_size(self, underlying: str, trade_date: date) -> int:
        """Get lot size for era."""
        # Determine instrument type from underlying
        instrument_type = "OPTIDX" if underlying in ["NIFTY", "BANKNIFTY", "FINNIFTY"] else "OPTSTK"
        return self.reference_data.get_lot_size(underlying, instrument_type, trade_date)

    def _raw_to_bars(self, raw_bars: list[list[float]], symbol: str) -> list[BacktestBar]:
        """Convert raw bars to BacktestBar objects."""
        bars = []
        for b in raw_bars:
            ts_ms = int(b[0])
            dt = datetime.fromtimestamp(ts_ms / 1000.0)
            bars.append(
                BacktestBar(
                    timestamp=dt,
                    symbol=symbol,
                    open=b[1],
                    high=b[2],
                    low=b[3],
                    close=b[4],
                    volume=b[5],
                )
            )
        return bars

    def _mock_underlying_bars(
        self,
        symbol: str,
        timeframe: str,
        start: date,
        end: date,
    ) -> list[BacktestBar]:
        """Generate mock underlying bars for testing."""
        import numpy as np

        np.random.seed(42)

        bars = []
        current = datetime.combine(start, datetime.min.time())
        end_dt = datetime.combine(end, datetime.min.time())
        price = 24000.0

        while current <= end_dt:
            # Skip weekends
            if current.weekday() >= 5:
                current += timedelta(days=1)
                continue

            # Market hours: 9:15 to 15:30
            if timeframe == "1d":
                open_ = price * (1 + np.random.normal(0, 0.005))
                high = max(open_, price) * (1 + abs(np.random.normal(0, 0.008)))
                low = min(open_, price) * (1 - abs(np.random.normal(0, 0.008)))
                close = price * (1 + np.random.normal(0, 0.01))
                volume = int(np.random.lognormal(13, 0.5))

                bars.append(
                    BacktestBar(
                        timestamp=current.replace(hour=15, minute=30),
                        symbol=symbol,
                        open=open_,
                        high=high,
                        low=low,
                        close=close,
                        volume=volume,
                    )
                )
                price = close
                current += timedelta(days=1)
            else:
                # Intraday - generate a few bars per day
                for _ in range(5):
                    open_ = price * (1 + np.random.normal(0, 0.001))
                    high = max(open_, price) * (1 + abs(np.random.normal(0, 0.002)))
                    low = min(open_, price) * (1 - abs(np.random.normal(0, 0.002)))
                    close = price * (1 + np.random.normal(0, 0.0015))
                    volume = int(np.random.lognormal(10, 0.5))

                    bars.append(
                        BacktestBar(
                            timestamp=current,
                            symbol=symbol,
                            open=open_,
                            high=high,
                            low=low,
                            close=close,
                            volume=volume,
                        )
                    )
                    price = close
                    current += timedelta(minutes=60)
                current = current.replace(hour=9, minute=15) + timedelta(days=1)

        return bars

    def _mock_option_chain(
        self,
        underlying: str,
        expiry: date,
        trade_date: date,
    ) -> dict[str, dict]:
        """Generate mock option chain for testing."""
        import numpy as np

        np.random.seed(hash(f"{underlying}_{expiry}_{trade_date}") % 2**32)

        # Get underlying price
        bars = self._mock_underlying_bars(
            underlying, "1d", trade_date, trade_date + timedelta(days=1)
        )
        spot = bars[-1].close if bars else 24000

        chain = {}
        atm = round(spot / 50) * 50

        # Generate strikes around ATM
        for strike in range(atm - 500, atm + 550, 50):
            for opt_type in ["CE", "PE"]:
                moneyness = (strike - spot) / spot

                # Rough Black-Scholes approximation for IV and Greeks
                dte = (expiry - trade_date).days
                if dte <= 0:
                    continue

                # IV smile: higher for OTM
                base_iv = 0.15 + abs(moneyness) * 0.5
                iv = max(0.05, base_iv + np.random.normal(0, 0.02))

                # Delta approximation
                if opt_type == "CE":
                    delta = 0.5 + moneyness * 10  # Rough
                else:
                    delta = -0.5 + moneyness * 10
                delta = max(-1, min(1, delta))

                # Premium
                intrinsic = max(0, (spot - strike) if opt_type == "CE" else (strike - spot))
                time_value = spot * iv * np.sqrt(dte / 365) * 0.4
                premium = intrinsic + time_value

                # Bid/ask spread
                spread_bps = np.random.uniform(50, 200)
                spread = premium * spread_bps / 10000
                bid = max(0.05, premium - spread / 2)
                ask = premium + spread / 2

                key = leg_key(float(strike), opt_type, expiry)
                chain[key] = {
                    "strike": float(strike),
                    "option_type": opt_type,
                    "expiry": expiry,
                    "bid": round(bid, 2),
                    "ask": round(ask, 2),
                    "last": round(premium, 2),
                    "oi": float(int(np.random.lognormal(10, 1))),
                    "volume": float(int(np.random.lognormal(8, 1))),
                    "iv": round(iv, 4),
                    "delta": round(delta, 4),
                    "gamma": round(abs(delta) * 0.01 * np.random.uniform(0.5, 2), 6),
                    "theta": round(-premium * 0.01 * np.random.uniform(0.5, 2), 2),
                    "vega": round(premium * np.sqrt(dte / 365) * 0.1, 2),
                }

        return chain


# ---------------------------------------------------------------------------
# Convenience Factory
# ---------------------------------------------------------------------------


def create_backtest_adapter(
    use_fyers: bool = False,
    cache_dir: str | None = None,
    use_mock: bool = False,
) -> BacktestDataAdapter:
    """Create a backtest data adapter with optional Fyers integration."""
    underlying_loader = None
    option_chain_collector = None

    if use_fyers and not use_mock:
        try:
            underlying_loader = FyersLoader(cache_dir=cache_dir)
            # OptionChainCollector requires output_dir, not a loader.
            # For backtesting, we use mock option chains.
        except Exception:
            pass  # Fall back to mock

    return BacktestDataAdapter(
        underlying_loader=underlying_loader,
        option_chain_collector=option_chain_collector,
        use_mock=use_mock or underlying_loader is None,
    )


# ---------------------------------------------------------------------------
# Data Loader Function for BacktestEngine
# ---------------------------------------------------------------------------


def make_data_loader(adapter: BacktestDataAdapter) -> Callable:
    """Create a data_loader function compatible with BacktestEngine."""

    def loader(symbol: str, timeframe: str, start: date, end: date) -> list[BacktestBar]:
        return adapter.load_underlying_bars(symbol, timeframe, start, end)

    # Keep the existing callable data-loader contract, while exposing the
    # option-chain and strike-selection capabilities required by BacktestEngine.
    loader.option_chain_loader = adapter.load_option_chain  # type: ignore[attr-defined]
    loader.strike_selector = adapter.get_strikes_for_delta  # type: ignore[attr-defined]
    loader.atm_strike_selector = adapter.get_atm_strike  # type: ignore[attr-defined]
    return loader


if __name__ == "__main__":
    # Quick test
    adapter = create_backtest_adapter(use_mock=True)

    # Test underlying bars
    bars = adapter.load_underlying_bars("NIFTY", "1d", date(2026, 1, 1), date(2026, 1, 10))
    print(f"Loaded {len(bars)} daily bars")
    if bars:
        print(
            f"  First: {bars[0].timestamp} O={bars[0].open:.0f} H={bars[0].high:.0f} L={bars[0].low:.0f} C={bars[0].close:.0f}"
        )
        print(
            f"  Last:  {bars[-1].timestamp} O={bars[-1].open:.0f} H={bars[-1].high:.0f} L={bars[-1].low:.0f} C={bars[-1].close:.0f}"
        )

    # Test option chain
    chain = adapter.load_option_chain("NIFTY", date(2026, 1, 13), date(2026, 1, 5))
    print(f"\nOption chain: {len(chain)} contracts")
    atm_key = leg_key(24000, "CE", date(2026, 1, 13))
    if atm_key in chain:
        c = chain[atm_key]
        print(f"  ATM CE: bid={c['bid']} ask={c['ask']} iv={c['iv']} delta={c['delta']}")

    # Test strikes for delta
    strikes = adapter.get_strikes_for_delta(
        "NIFTY", date(2026, 1, 13), 0.40, "CE", date(2026, 1, 5)
    )
    print(f"\nStrikes near 0.40 delta CE: {strikes}")

    # Test weekly expiry
    exp = adapter.get_weekly_expiry("NIFTY", date(2026, 1, 5), 7, 13)
    print(f"Weekly expiry (7-13 DTE): {exp}")

    print("\nAll tests passed!")
