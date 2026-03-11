import os
import unittest
import logging
import random
import time
import pandas as pd
from execution.order_tracker import OrderTracker
from core.config import setup_logging

# Setup minimal logging for the test
logging.basicConfig(level=logging.ERROR)

class StressTestLiquidity(unittest.TestCase):
    def setUp(self):
        # We use a custom CSV for the stress test to avoid corrupting real logs
        self.filename = "logs/stress_test_trades.csv"
        if os.path.exists(self.filename):
            os.remove(self.filename)
        
        # Initialize tracker with isolated path
        self.tracker = OrderTracker(trade_log_path=self.filename)
        
        # Setup 5 pairs
        self.pairs = {}
        for i in range(5):
            y = f"YES_{i}"
            n = f"NO_{i}"
            self.tracker.set_token_pair(y, n)
            self.pairs[y] = n
            self.pairs[n] = y

    def tearDown(self):
        if os.path.exists(self.filename):
            os.remove(self.filename)

    def test_high_frequency_persistence(self):
        """
        Stresses the persistence and unminting logic over thousands of operations.
        """
        print("\nStarting Liquidity Stress Test (Persistence & Redemptions)...")
        
        total_operations = 500
        tokens = list(self.pairs.keys())
        
        start_time = time.time()
        
        for i in range(total_operations):
            token = random.choice(tokens)
            side = random.choice(["BUY", "SELL"])
            price = random.uniform(0.1, 0.9)
            size = random.uniform(10, 100)
            
            # Place Order
            res = self.tracker.add_order(token, side, price, size)
            if res and res.get("status") == "error":
                continue # Skip if out of funds
            
            # Immediately simulate matching depth to force fills
            book_mock = type('obj', (object,), {
                'asks': {price: size + 1},
                'bids': {price: size + 1}
            })
            self.tracker.process_tick(token, book_mock)
            
            # Every 50 operations, simulate a crash/restart
            if i % 50 == 0:
                prev_mtm = self.tracker.virtual_balance + sum(self.tracker.positions.values()) * 0.5
                prev_bal = self.tracker.virtual_balance
                prev_pos = self.tracker.positions.copy()
                
                # RESTART
                self.tracker = OrderTracker(trade_log_path=self.filename)
                for y, n in self.pairs.items():
                    self.tracker.set_token_pair(y, n)
                
                # Check if state survived
                new_mtm = self.tracker.virtual_balance + sum(self.tracker.positions.values()) * 0.5
                
                if abs(prev_mtm - new_mtm) > 0.1:
                    print(f"\n[FAIL] Operation {i}")
                    print(f"Prev Bal: {prev_bal:.2f}, New Bal: {self.tracker.virtual_balance:.2f}")
                    print(f"Prev Pos: {prev_pos}")
                    print(f"New Pos: {self.tracker.positions}")
                
                self.assertAlmostEqual(prev_mtm, new_mtm, places=2)

        duration = time.time() - start_time
        print(f"Test completed: {total_operations} operations in {duration:.2f}s.")
        print(f"Final Balance: ${self.tracker.virtual_balance:.2f}")
        print(f"Active Positions: {len(self.tracker.positions)}")
        
        # Verify CSV integrity
        df = pd.read_csv(self.filename)
        self.assertGreater(len(df), total_operations // 2) # At least half should have filled
        print("CSV Integrity verified.")

if __name__ == "__main__":
    unittest.main()
