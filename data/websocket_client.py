import asyncio
import json
import logging
import time
import websockets
from core.config import POLY_WS_API

logger = logging.getLogger(__name__)

class OrderBook:
    """Maintains a local L2 orderbook from Polymarket websocket ticks."""
    def __init__(self, token_id):
        self.token_id = token_id
        self.bids = {}
        self.asks = {}

    def apply_update(self, changes, side):
        book = self.bids if side == "bids" else self.asks
        for update in changes:
            price = float(update["price"])
            size = float(update["size"])
            if size == 0:
                book.pop(price, None)
            else:
                book[price] = size

    def update(self, bids, asks):
        if bids:
            self.apply_update(bids, "bids")
        if asks:
            self.apply_update(asks, "asks")

    @property
    def mid(self):
        best_bid = max(self.bids.keys()) if self.bids else 0.0
        best_ask = min(self.asks.keys()) if self.asks else 1.0
        return (best_bid + best_ask) / 2.0

    @property
    def spread(self):
        best_bid = max(self.bids.keys()) if self.bids else 0.0
        best_ask = min(self.asks.keys()) if self.asks else 1.0
        return best_ask - best_bid

class PolyWebsocketClient:
    """Connects to Polymarket CLOB websocket to stream orderbook updates."""
    def __init__(self, tokens, callback=None):
        self.tokens = tokens
        self.callback = callback
        self.books = {token: OrderBook(token) for token in tokens}
        self.ws_url = POLY_WS_API
        self.running = False
        self.last_heartbeat = time.time()

    async def connect(self):
        self.running = True
        logger.info(f"Connecting to {self.ws_url} for tokens: {self.tokens}")
        
        while self.running:
            try:
                async for websocket in websockets.connect(self.ws_url):
                    if not self.running:
                        break
                        
                    # Subscribe to markets
                    msg = {
                        "type": "market",
                        "assets_ids": self.tokens
                    }
                    await websocket.send(json.dumps(msg))
                    logger.info("Subscribed to market updates")
                    
                    async for message in websocket:
                        self.last_heartbeat = time.time()
                        if not self.running:
                            break
                            
                        data = json.loads(message)
                        # Process market updates
                        messages = data if isinstance(data, list) else [data]
                        
                        for msg_item in messages:
                            # 1. Full Book snapshot updates
                            if msg_item.get("event_type") == "book":
                                token = msg_item.get("asset_id")
                                if token in self.books:
                                    bids = msg_item.get("bids", [])
                                    asks = msg_item.get("asks", [])
                                    if bids or asks:
                                        self.books[token].update(bids, asks)
                                        if self.callback:
                                            asyncio.create_task(
                                                self.callback(token, self.books[token])
                                            )
                            
                            # 2. Incremental Price Change updates
                            pcs = msg_item.get("price_changes", [])
                            if pcs:
                                for pc in pcs:
                                    token = pc.get("asset_id")
                                    if token in self.books:
                                        side = pc.get("side", "").upper()
                                        if side == "BUY":
                                            self.books[token].update([pc], [])
                                        elif side == "SELL":
                                            self.books[token].update([], [pc])
                                            
                                        if self.callback:
                                            asyncio.create_task(
                                                self.callback(token, self.books[token])
                                            )
            except websockets.ConnectionClosed:
                if self.running:
                    logger.warning("Websocket disconnected, clearing old books and reconnecting in 1s...")
                    self.books = {token: OrderBook(token) for token in self.tokens}
                    await asyncio.sleep(1)
            except Exception as e:
                if self.running:
                    logger.error(f"Websocket error: {e}")
                    await asyncio.sleep(1)

    def stop(self):
        self.running = False
