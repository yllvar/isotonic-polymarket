import pytest
import asyncio
import json
from unittest.mock import AsyncMock, patch
from data.websocket_client import PolyWebsocketClient

class MockWebsocket:
    def __init__(self, messages):
        self.messages = messages
        self.index = 0
        
    def __aiter__(self):
        return self
        
    async def __anext__(self):
        if getattr(self, "client", None) and not self.client.running:
            raise StopAsyncIteration
        if self.index < len(self.messages):
            msg = self.messages[self.index]
            self.index += 1
            return msg
        else:
            if getattr(self, "client", None):
                self.client.running = False # terminate loop
            raise StopAsyncIteration
            
    async def send(self, msg):
        pass

@pytest.mark.asyncio
async def test_websocket_client_json_parsing():
    # Simulate the scenario that caused the bug: Polymarket sending a list of events
    # instead of a single dictionary object.
    messages = [
        # Message 1: A dictionary (Standard)
        json.dumps({
            "event_type": "book",
            "asset_id": "token1",
            "bids": [{"price": "0.5", "size": "100"}],
            "asks": []
        }),
        # Message 2: A list of dictionaries (The regression payload)
        json.dumps([
            {
                "event_type": "book",
                "asset_id": "token2",
                "bids": [],
                "asks": [{"price": "0.6", "size": "50"}]
            }
        ])
    ]
    
    # We use a mock callback to verify that data actually reached the strategy engine
    callback_mock = AsyncMock()
    client = PolyWebsocketClient(["token1", "token2"], callback=callback_mock)
    
    # Patch websockets.connect to return our mock websocket context manager
    with patch("data.websocket_client.websockets.connect") as mock_connect:
        mock_ctx = AsyncMock()
        mock_ws = MockWebsocket(messages)
        mock_ws.client = client
        
        async def connect_mock(*args, **kwargs):
            yield mock_ws
            
        mock_connect.side_effect = connect_mock
        
        await client.connect()
        
    # Verify the books were updated properly from both dict AND list payloads
    assert client.books["token1"].bids.get(0.5) == 100.0
    assert client.books["token2"].asks.get(0.6) == 50.0
    
    # Verify callback was triggered twice (pushes to strategy engine)
    assert callback_mock.call_count == 2
