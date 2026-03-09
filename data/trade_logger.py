import csv
import os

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

    def log_trade(self, order, virtual_balance):
        """Append a newly filled limit order to the CSV"""
        with open(self.filename, "a", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                order.get("fill_time"),
                order.get("id"),
                order.get("token_id"),
                order.get("side"),
                order.get("fill_price"),
                order.get("actual_size", order.get("size")),
                order.get("fee_usdc", 0.0),
                virtual_balance
            ])
