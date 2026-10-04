"""The conftest network kill-switch must actually block real I/O.

Without this, the guard could silently regress to a no-op and a single leaky
test would quietly spend a metered provider's daily quota again.
"""

import asyncio

import httpx
import pytest


def test_async_network_io_is_blocked():
    async def go():
        async with httpx.AsyncClient() as client:
            await client.get("https://example.invalid/ping")

    with pytest.raises(AssertionError, match="real network I/O"):
        asyncio.run(go())


def test_sync_network_io_is_blocked():
    with pytest.raises(AssertionError, match="real network I/O"), httpx.Client() as client:
        client.get("https://example.invalid/ping")


def test_mock_transport_still_works():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True}))
    with httpx.Client(transport=transport) as client:
        assert client.get("https://example.invalid/ping").json() == {"ok": True}