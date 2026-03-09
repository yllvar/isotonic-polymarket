import asyncio
import logging
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.config import setup_logging
from data.websocket_client import PolyWebsocketClient

logger = logging.getLogger(__name__)

async def stress_websocket(num_tokens=500):
    setup_logging()
    
    # Generate mock tokens
    mock_tokens = [f"stress_token_{i}" for i in range(num_tokens)]
    logger.info(f"Starting Extreme WebSocket Load Test with {num_tokens} tokens...")
    
    # Track update metrics
    updates_received = 0
    start_time = time.time()
    
    async def mock_callback(token, book):
        nonlocal updates_received
        updates_received += 1
        # Periodically log throughput
        if updates_received % 1000 == 0:
            elapsed = time.time() - start_time
            rate = updates_received / elapsed
            logger.info(f"Processed {updates_received} updates... Current throughput: {rate:.2f} updates/sec")

    # Instantiate client
    client = PolyWebsocketClient(mock_tokens, callback=mock_callback)
    
    # Connect and subscribe
    ws_task = asyncio.create_task(client.connect())
    
    # Let it run for 10 seconds under load
    try:
        await asyncio.sleep(10)
    finally:
        client.stop()
        await ws_task
        
    elapsed = time.time() - start_time
    logger.info(f"--- STRESS TEST COMPLETE ---")
    logger.info(f"Total Tokens Tracked: {num_tokens}")
    logger.info(f"Total Updates Processed: {updates_received}")
    if elapsed > 0:
        logger.info(f"Average Throughput: {updates_received / elapsed:.2f} updates/sec")

if __name__ == "__main__":
    asyncio.run(stress_websocket())
