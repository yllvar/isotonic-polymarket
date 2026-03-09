import asyncio
import logging
import time
import sys
import os
import random
from unittest.mock import AsyncMock, patch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import setup_logging
from data.websocket_client import PolyWebsocketClient

logger = logging.getLogger(__name__)

class ChaosWebsocket:
    """A simulated WebSocket that periodically fails, drops packets, and hangs."""
    def __init__(self, failure_probability=0.05, max_delay=0.5):
        self.message_count = 0
        self.failure_probability = failure_probability
        self.max_delay = max_delay
        self.client = None
        
    def __aiter__(self):
         return self
         
    async def __anext__(self):
        if self.client and not self.client.running:
            raise StopAsyncIteration
            
        await asyncio.sleep(random.uniform(0.01, self.max_delay))
        
        self.message_count += 1
        
        # 1. Simulate a brutal disconnect
        if random.random() < self.failure_probability:
            logger.error(f"[CHAOS] Injecting fatal ConnectionClosed at msg {self.message_count}!")
            import websockets
            raise websockets.ConnectionClosed(1006, "Abnormal chaos closure")
            
        # 2. Simulate dropped packets (Yield fake update)
        import json
        return json.dumps({
            "event_type": "price_change",
            "price_changes": [{"asset_id": "chaos_token", "price": "0.55", "size": "100", "side": "BUY"}]
        })
            
    async def send(self, msg):
        pass

import pytest

@pytest.mark.asyncio
async def test_network_degradation():
    setup_logging()
    logger.info("Starting Network Degradation Simulator...")
    
    updates = 0
    async def mock_callback(token, book):
        nonlocal updates
        updates += 1
        
    client = PolyWebsocketClient(["chaos_token"], callback=mock_callback)
    
    # We patch connect to yield our Chaos object which physically breaks
    with patch("data.websocket_client.websockets.connect") as mock_connect:
        
        async def connect_generator(*args, **kwargs):
            chaos_ws = ChaosWebsocket(failure_probability=0.1, max_delay=0.1)
            chaos_ws.client = client
            yield chaos_ws
            
        mock_connect.side_effect = connect_generator
        
        # Run it for 5 seconds
        run_task = asyncio.create_task(client.connect())
        await asyncio.sleep(5)
        client.stop()
        await run_task
        
    logger.info(f"--- NETWORK STRESS TEST COMPLETE ---")
    logger.info(f"Finished surviving and processing {updates} updates through continuous chaos.")

if __name__ == "__main__":
    asyncio.run(test_network_degradation())
