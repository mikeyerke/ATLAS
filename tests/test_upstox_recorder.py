import asyncio
from unittest.mock import AsyncMock, Mock

from websockets.exceptions import ConnectionClosed

from atlas.quant.upstox_recorder import UpstoxFeed


def test_closed_feed_stops_and_flushes_at_retry_limit(tmp_path):
    feed = UpstoxFeed(Mock(), Mock(), output_dir=str(tmp_path))
    feed._max_reconnect_attempts = 0
    feed._flush_buffer = AsyncMock()
    socket = AsyncMock()
    # A second read must fail even if the loop never yields to the timeout.
    socket.recv.side_effect = [ConnectionClosed(None, None), asyncio.CancelledError()]
    feed.ws = socket

    asyncio.run(asyncio.wait_for(feed.run([]), timeout=1))

    socket.recv.assert_awaited_once()
    assert not feed.running
    feed._flush_buffer.assert_awaited_once()


def test_closed_feed_resubscribes_on_new_socket(tmp_path):
    feed = UpstoxFeed(Mock(), Mock(), output_dir=str(tmp_path))
    feed._subscribed_keys = {"test-key"}
    feed.subscribe = AsyncMock()
    feed.ws = AsyncMock()
    feed.ws.recv.side_effect = ConnectionClosed(None, None)
    replacement = AsyncMock()
    replacement.recv.return_value = b"tick"

    async def reconnect():
        feed.ws = replacement
        return True

    async def handle_message(message):
        feed.running = False

    feed._reconnect = reconnect
    feed._handle_message = AsyncMock(side_effect=handle_message)
    asyncio.run(asyncio.wait_for(feed.run([]), timeout=1))

    feed.subscribe.assert_awaited_once_with(["test-key"])
    feed._handle_message.assert_awaited_once_with(b"tick")
