import csv
import os
import asyncio
import time

class TradeLogger:
    """Logs simulated trades continuously into a target CSV file"""
    def __init__(self, filename=None):
        if filename is None:
            filename = os.getenv("TRADE_LOG_PATH", "logs/paper_trades.csv")
        self.filename = filename
        data_lake = os.getenv("DATA_LAKE_PATH", "")
        if data_lake and not os.path.isabs(filename):
            self.filename = os.path.join(data_lake, filename)
        else:
            self.filename = filename

        filename_dir = os.path.dirname(self.filename) or "logs"
        
        # Handle read-only filesystem (Railway)
        if filename_dir.startswith("/app") and not os.path.exists("/app"):
            filename_dir = "/tmp/logs"
            self.filename = os.path.join(filename_dir, os.path.basename(self.filename))
        
        self.realized_filename = os.path.join(filename_dir, "realized_trades.csv")

        os.makedirs(filename_dir, exist_ok=True)
        
        # Write header if creating a fresh file
        if not os.path.exists(self.filename) or os.stat(self.filename).st_size == 0:
            with open(self.filename, "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "OrderID", "TokenID", "Side", "FillPrice", "Size", "FeeUSDC", "VirtualBalance"])

        # Initialize realized trades CSV
        if not os.path.exists(self.realized_filename) or os.stat(self.realized_filename).st_size == 0:
            with open(self.realized_filename, "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["TokenID", "Side", "EntryTime", "EntryPrice", "ExitTime", "ExitPrice", "Size", "PnL", "PnL_Pct", "ExitReason", "ModelProbEntry", "Regime"])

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

    async def log_exit(self, token_id, side, entry_time, entry_price, exit_time, exit_price, size, pnl, pnl_pct, exit_reason, model_prob_entry=None, regime=None):
        """
        Log a position exit with full P&L details.
        
        Args:
            token_id: Token identifier
            side: LONG or SHORT
            entry_time: Unix timestamp of entry
            entry_price: Price at entry
            exit_time: Unix timestamp of exit
            exit_price: Price at exit
            size: Number of shares
            pnl: Profit/Loss in USDC
            pnl_pct: P&L as percentage
            exit_reason: Reason for exit (TAKE_PROFIT, STOP_LOSS, STALE_EXIT, DUST_CLEANUP, MANUAL)
            model_prob_entry: Model probability at entry (optional)
            regime: Trading regime at entry (MOVING, MEAN_REVERT, etc.) (optional)
        """
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            self._write_realized_trade,
            token_id, side, entry_time, entry_price, exit_time, exit_price, size, pnl, pnl_pct, exit_reason, model_prob_entry, regime
        )

    def _write_realized_trade(self, token_id, side, entry_time, entry_price, exit_time, exit_price, size, pnl, pnl_pct, exit_reason, model_prob_entry, regime):
        """Write realized trade to CSV."""
        with open(self.realized_filename, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                token_id,
                side,
                entry_time,
                entry_price,
                exit_time,
                exit_price,
                size,
                pnl,
                pnl_pct,
                exit_reason,
                model_prob_entry if model_prob_entry is not None else "",
                regime if regime is not None else ""
            ])
