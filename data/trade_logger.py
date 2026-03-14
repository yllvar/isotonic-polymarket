import csv
import os
import asyncio
import time

class TradeLogger:
    """Logs simulated trades continuously into a target CSV file"""
    def __init__(self, filename="logs/paper_trades.csv"):
        self.filename = filename
        
        # Ensure directory exists safely
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        
        # Write header if creating a fresh file
        if not os.path.exists(self.filename) or os.stat(self.filename).st_size == 0:
            with open(self.filename, "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "OrderID", "TokenID", "Side", "FillPrice", "Size", "FeeUSDC", "VirtualBalance"])

    async def log_trade(self, order, virtual_balance):
        """Append a newly filled limit order to the CSV (Async-safe)"""
        await self.log_event(
            order.get("token_id"),
            order.get("side"),
            order.get("fill_price"),
            order.get("actual_size", order.get("size")),
            order.get("fee_usdc", 0.0),
            virtual_balance,
            order.get("id"),
            order.get("fill_time")
        )

    async def log_event(self, token_id, side, price, size, fee, balance, order_id=None, timestamp=None):
        """Generic event logger wrapper using run_in_executor to avoid blocking the event loop."""
        if timestamp is None: timestamp = time.time()
        
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, 
            self._write_to_csv,
            timestamp, order_id or "internal", token_id, side, price, size, fee, balance
        )

    def _write_to_csv(self, *row):
        """Sync CSV write operation."""
        with open(self.filename, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
