"""Upstox WebSocket Recorder for live option chain data.

Runbook Step 4-5: "One WebSocket connection in full mode. Stay well under 1,500 instruments.
Reconnect with backoff. Buffer in memory and flush every minute to Parquet (zstd),
partitioned by date and underlying. Raw files are append-only and never deleted."
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import websockets

from atlas.quant.rate_limiter import UPSTOX_WEBSOCKET, upstox_limits
from atlas.quant.symbol_mapper import SymbolMapper

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class QuoteData:
    """Normalized quote data from Upstox."""

    timestamp: int  # Milliseconds since epoch
    instrument_key: str  # Upstox instrument key
    ltp: float  # Last traded price
    bid_price: float  # Best bid price
    ask_price: float  # Best ask price
    bid_qty: int  # Bid quantity
    ask_qty: int  # Ask quantity
    volume: int  # Volume
    oi: int  # Open interest
    iv: float  # Implied volatility
    delta: float  # Delta
    gamma: float  # Gamma
    theta: float  # Theta
    vega: float  # Vega

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "instrument_key": self.instrument_key,
            "ltp": self.ltp,
            "bid_price": self.bid_price,
            "ask_price": self.ask_price,
            "bid_qty": self.bid_qty,
            "ask_qty": self.ask_qty,
            "volume": self.volume,
            "oi": self.oi,
            "iv": self.iv,
            "delta": self.delta,
            "gamma": self.gamma,
            "theta": self.theta,
            "vega": self.vega,
        }


class UpstoxAuth:
    """Handle Upstox OAuth2 authentication."""

    def __init__(self):
        self.client_id = os.getenv("UPSTOX_API_KEY")
        self.client_secret = os.getenv("UPSTOX_API_SECRET")
        self.redirect_uri = os.getenv(
            "UPSTOX_REDIRECT_URI", "http://127.0.0.1:5001/upstox/callback"
        )
        self.access_token = os.getenv("UPSTOX_ACCESS_TOKEN")
        self.refresh_token = os.getenv("UPSTOX_REFRESH_TOKEN")

        if not self.client_id or not self.client_secret:
            raise ValueError("UPSTOX_API_KEY and UPSTOX_API_SECRET must be set in .env")

    def get_auth_url(self) -> str:
        """Get OAuth2 authorization URL."""
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "state": "atlas_upstox_auth",
        }
        return f"https://api.upstox.com/v2/login/authorization/dialog?{urlencode(params)}"

    async def exchange_code(self, auth_code: str) -> dict:
        """Exchange auth code for access token."""
        import aiohttp

        url = "https://api.upstox.com/v2/login/authorization/token"
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "redirect_uri": self.redirect_uri,
            "code": auth_code,
            "grant_type": "authorization_code",
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=data) as resp:
                result = await resp.json()
                if "access_token" in result:
                    self.access_token = result["access_token"]
                    self.refresh_token = result.get("refresh_token")
                    return result  # type: ignore[no-any-return]
                raise Exception(f"Token exchange failed: {result}")

    async def refresh_access_token(self) -> bool:
        """Refresh access token using refresh token."""
        if not self.refresh_token:
            return False

        import aiohttp

        url = "https://api.upstox.com/v2/login/authorization/token"
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": self.refresh_token,
            "grant_type": "refresh_token",
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=data) as resp:
                    result = await resp.json()
                    if "access_token" in result:
                        self.access_token = result["access_token"]
                        self.refresh_token = result.get("refresh_token", self.refresh_token)
                        return True
        except Exception:
            pass
        return False


class UpstoxFeed:
    """Upstox Market Data Feed WebSocket client.

    Runbook: "One WebSocket connection in full mode. Stay well under 1,500 instruments.
    Reconnect with backoff."
    """

    def __init__(
        self,
        auth: UpstoxAuth,
        symbol_mapper: SymbolMapper,
        output_dir: str = "data/upstox_feed",
        flush_interval: int = 60,  # seconds
        max_instruments: int = 1500,
    ):
        self.auth = auth
        self.mapper = symbol_mapper
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.flush_interval = flush_interval
        self.max_instruments = max_instruments

        self.ws: websockets.WebSocketClientProtocol | None = None  # type: ignore[name-defined]
        self.running = False
        self._buffer: list[QuoteData] = []
        self._buffer_lock = asyncio.Lock()
        self._subscribed_keys: set[str] = set()

        # Reconnection
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 10
        self._base_reconnect_delay = 5  # seconds

        # Stats
        self.stats = {
            "messages_received": 0,
            "quotes_parsed": 0,
            "buffer_flushes": 0,
            "reconnects": 0,
            "errors": 0,
            "start_time": None,
        }

    async def connect(self) -> bool:
        """Connect to Upstox Market Data Feed."""
        if not self.auth.access_token:
            raise ValueError("No access token. Run OAuth flow first.")

        # Get WebSocket URL from Upstox
        ws_url = await self._get_websocket_url()
        if not ws_url:
            return False

        headers = {
            "Authorization": f"Bearer {self.auth.access_token}",
            "Api-Version": "2.0",
        }

        try:
            self.ws = await websockets.connect(
                ws_url,
                extra_headers=headers,
                ping_interval=20,
                ping_timeout=10,
                close_timeout=10,
            )
            self._reconnect_attempts = 0
            return True
        except Exception as e:
            print(f"Connection failed: {e}")
            return False

    async def _get_websocket_url(self) -> str | None:
        """Get WebSocket URL from Upstox API."""
        import aiohttp

        url = "https://api.upstox.com/v2/feed/market-data-feed/authorize"
        headers = {
            "Authorization": f"Bearer {self.auth.access_token}",
            "Api-Version": "2.0",
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers) as resp:
                    data = await resp.json()
                    if "data" in data and "authorized_redirect_uri" in data["data"]:
                        return data["data"]["authorized_redirect_uri"]  # type: ignore[no-any-return]
        except Exception as e:
            print(f"Failed to get WebSocket URL: {e}")
        return None

    async def subscribe(self, instrument_keys: list[str]) -> bool:
        """Subscribe to instrument keys (full mode with Greeks)."""
        if not self.ws:
            return False

        # Rate limit subscription calls
        await upstox_limits.take("subscribe", UPSTOX_WEBSOCKET, len(instrument_keys))

        # Upstox subscription message format
        sub_msg = {
            "guid": f"sub_{int(time.time() * 1000)}",
            "method": "sub",
            "data": {
                "mode": "full",  # Full mode includes 5-level depth + Greeks
                "instrumentKeys": instrument_keys,
            },
        }

        try:
            await self.ws.send(json.dumps(sub_msg))
            self._subscribed_keys.update(instrument_keys)
            print(f"Subscribed to {len(instrument_keys)} instruments")
            return True
        except Exception as e:
            print(f"Subscribe failed: {e}")
            return False

    async def unsubscribe(self, instrument_keys: list[str]) -> bool:
        """Unsubscribe from instrument keys."""
        if not self.ws:
            return False

        await upstox_limits.take("unsubscribe", UPSTOX_WEBSOCKET, len(instrument_keys))

        unsub_msg = {
            "guid": f"unsub_{int(time.time() * 1000)}",
            "method": "unsub",
            "data": {
                "instrumentKeys": instrument_keys,
            },
        }

        try:
            await self.ws.send(json.dumps(unsub_msg))
            self._subscribed_keys.difference_update(instrument_keys)
            return True
        except Exception as e:
            print(f"Unsubscribe failed: {e}")
            return False

    async def _handle_message(self, message: str) -> None:
        """Parse and buffer incoming quote message."""
        try:
            data = json.loads(message)

            # Upstox feed message format varies; handle common formats
            if "feeds" in data:
                for instrument_key, feed_data in data["feeds"].items():
                    quote = self._parse_feed(instrument_key, feed_data)
                    if quote:
                        await self._buffer_quote(quote)

            self.stats["messages_received"] += 1  # type: ignore[operator]

        except Exception as e:
            self.stats["errors"] += 1  # type: ignore[operator]
            print(f"Message parse error: {e}")

    def _parse_feed(self, instrument_key: str, feed: dict) -> QuoteData | None:
        """Parse Upstox feed data into QuoteData."""
        try:
            # Upstox full mode feed structure
            ltp = float(feed.get("ltpc", 0))  # Last traded price
            bid = float(feed.get("bp1", 0))  # Best bid price
            ask = float(feed.get("ap1", 0))  # Best ask price
            bid_qty = int(feed.get("bq1", 0))
            ask_qty = int(feed.get("aq1", 0))
            volume = int(feed.get("vol", 0))
            oi = int(feed.get("oi", 0))

            # Greeks (may not always be present)
            iv = float(feed.get("iv", 0))
            delta = float(feed.get("delta", 0))
            gamma = float(feed.get("gamma", 0))
            theta = float(feed.get("theta", 0))
            vega = float(feed.get("vega", 0))

            return QuoteData(
                timestamp=int(time.time() * 1000),
                instrument_key=instrument_key,
                ltp=ltp,
                bid_price=bid,
                ask_price=ask,
                bid_qty=bid_qty,
                ask_qty=ask_qty,
                volume=volume,
                oi=oi,
                iv=iv,
                delta=delta,
                gamma=gamma,
                theta=theta,
                vega=vega,
            )
        except Exception:
            return None

    async def _buffer_quote(self, quote: QuoteData) -> None:
        """Add quote to buffer."""
        async with self._buffer_lock:
            self._buffer.append(quote)
            self.stats["quotes_parsed"] += 1  # type: ignore[operator]

    async def _flush_buffer(self) -> None:
        """Flush buffer to Parquet files."""
        async with self._buffer_lock:
            if not self._buffer:
                return

            quotes = self._buffer
            self._buffer = []

        if not quotes:
            return

        # Convert to DataFrame
        df = pd.DataFrame([q.to_dict() for q in quotes])

        # Add unified symbol info
        def enrich(row):
            sym = self.mapper.get_by_upstox(row["instrument_key"])
            if sym:
                return pd.Series(
                    {
                        "underlying": sym.underlying,
                        "expiry": sym.expiry.isoformat(),
                        "strike": sym.strike,
                        "option_type": sym.option_type,
                        "lot_size": sym.lot_size,
                    }
                )
            return pd.Series(
                {"underlying": "", "expiry": "", "strike": 0, "option_type": "", "lot_size": 0}
            )

        enriched = df.apply(enrich, axis=1)
        df = pd.concat([df, enriched], axis=1)

        # Partition by date and underlying
        now = datetime.now()
        date_str = now.date().isoformat()

        for underlying, group in df.groupby("underlying"):
            if not underlying:
                continue

            underlying_dir = self.output_dir / f"date={date_str}" / f"underlying={underlying}"
            underlying_dir.mkdir(parents=True, exist_ok=True)

            file_path = underlying_dir / f"quotes_{now.strftime('%H%M%S')}.parquet"

            # Write with zstd compression
            group.to_parquet(file_path, compression="zstd", index=False)

        self.stats["buffer_flushes"] += 1  # type: ignore[operator]
        print(f"Flushed {len(quotes)} quotes to Parquet")

    async def run(self, instrument_keys: list[str]) -> None:
        """Main run loop with auto-reconnect."""
        self.running = True
        self.stats["start_time"] = datetime.now().isoformat()  # type: ignore[assignment]

        # Initial subscription
        if instrument_keys:
            # Chunk subscriptions to stay under limits
            chunk_size = 200
            for i in range(0, len(instrument_keys), chunk_size):
                chunk = instrument_keys[i : i + chunk_size]
                await self.subscribe(chunk)
                await asyncio.sleep(0.1)  # Small delay between chunks

        flush_task = asyncio.create_task(self._periodic_flush())

        while self.running:
            try:
                if not self.ws:
                    if not await self._reconnect():
                        break
                    # Re-subscribe after reconnect
                    if self._subscribed_keys:
                        await self.subscribe(list(self._subscribed_keys))

                message = await asyncio.wait_for(self.ws.recv(), timeout=30.0)  # type: ignore[union-attr]
                await self._handle_message(message)

            except TimeoutError:
                # Ping/pong handled by websockets library
                continue
            except websockets.exceptions.ConnectionClosed:
                print("Connection closed, reconnecting...")
                # Let the disconnected path above reconnect and restore subscriptions.
                self.ws = None
            except Exception as e:
                self.stats["errors"] += 1  # type: ignore[operator]
                print(f"Error in run loop: {e}")
                await asyncio.sleep(1)

        self.running = False
        flush_task.cancel()
        try:
            await flush_task
        except asyncio.CancelledError:
            pass

        # Final flush
        await self._flush_buffer()

    async def _periodic_flush(self) -> None:
        """Periodically flush buffer."""
        while self.running:
            await asyncio.sleep(self.flush_interval)
            if self.running:
                await self._flush_buffer()

    async def _reconnect(self) -> bool:
        """Reconnect with exponential backoff."""
        self._reconnect_attempts += 1
        if self._reconnect_attempts > self._max_reconnect_attempts:
            print("Max reconnect attempts reached")
            return False

        delay = self._base_reconnect_delay * (2 ** (self._reconnect_attempts - 1))
        delay = min(delay, 300)  # Cap at 5 minutes

        print(f"Reconnecting in {delay}s (attempt {self._reconnect_attempts})...")
        await asyncio.sleep(delay)

        self.stats["reconnects"] += 1  # type: ignore[operator]
        return await self.connect()

    def stop(self) -> None:
        """Stop the feed."""
        self.running = False
        if self.ws:
            asyncio.create_task(self.ws.close())

    def get_stats(self) -> dict:
        """Get feed statistics."""
        return self.stats.copy()


class UpstoxRecorder:
    """High-level recorder managing daily routine.

    Runbook daily routine:
    - 08:30: refresh instrument files and log in
    - 09:15 to 15:30: recorder runs
    - 15:45: flush, then check row counts per contract
    - 16:30: bhavcopy download and conversion
    - Night: Fyers backfill slice, then backup
    """

    def __init__(
        self,
        auth: UpstoxAuth,
        symbol_mapper: SymbolMapper,
        output_dir: str = "data/upstox_feed",
    ):
        self.auth = auth
        self.mapper = symbol_mapper
        self.feed = UpstoxFeed(auth, symbol_mapper, output_dir)
        self.running = False

    async def start_market_hours(self) -> None:
        """Start recording during market hours (09:15-15:30 IST)."""
        # Get NIFTY option chain for current expiries
        instrument_keys = await self._get_instruments_to_record()

        if not instrument_keys:
            print("No instruments to record")
            return

        print(f"Starting recorder for {len(instrument_keys)} instruments")
        await self.feed.run(instrument_keys)

    async def _get_instruments_to_record(self) -> list[str]:
        """Get instrument keys for recording.

        Runbook: "NIFTY spot, India VIX, nearest two expiries,
        ATM plus or minus 20 strikes (about 160 contracts)."
        """
        # Get current expiries for NIFTY
        expiries = self.mapper.get_options_for_underlying("NIFTY")
        if not expiries:
            return []

        # Get nearest 2 expiries
        today = date.today()
        future_expiries = [s for s in expiries if s.expiry >= today]
        future_expiries.sort(key=lambda x: x.expiry)
        target_expiries = future_expiries[:2]

        instrument_keys = []

        # Add NIFTY spot and VIX
        # (Would need to map these to Upstox instrument keys)

        # Add options for target expiries
        for expiry_sym in target_expiries:
            expiry = expiry_sym.expiry
            options = self.mapper.get_options_for_underlying("NIFTY", expiry)

            # Find ATM strike (closest to current NIFTY price)
            # For now, take all options for the expiry
            for opt in options:
                if opt.upstox_symbol:
                    instrument_keys.append(opt.upstox_symbol)

        print(f"Selected {len(instrument_keys)} instruments for recording")
        return instrument_keys[:1500]  # Cap at limit

    def stop(self) -> None:
        """Stop recording."""
        self.feed.stop()


async def demo():
    """Demo recorder setup (requires credentials)."""
    # This would be called with real credentials
    print(
        "UpstoxRecorder ready. Set UPSTOX_API_KEY, UPSTOX_API_SECRET, UPSTOX_ACCESS_TOKEN in .env"
    )


if __name__ == "__main__":
    asyncio.run(demo())
