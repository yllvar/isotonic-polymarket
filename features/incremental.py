import numpy as np
from collections import deque

class IncrementalFeatures:
    """
    Computes technical features incrementally (O(1) to O(K) complexity per update)
    without using heavy pandas rolling windows. This guarantees sub-millisecond
    latency per tick, eliminating jitter on the event loop.
    """
    def __init__(self, token_id):
        self.token_id = token_id
        # Max lookback for mid is 30 for mean_revert.
        # Max lookback for spread is 50 for spread_z.
        # Max lookback for differences is 14 for RSI.
        # Max lookback for convergence (5 periods = ~5min) for event features.
        self.mids = deque(maxlen=30)
        self.spreads = deque(maxlen=50)
        self.diffs = deque(maxlen=14)
        self.convergence_deque = deque(maxlen=5)
        self.last_mid = 0.0
        self.last_spread = 0.0
        self.price_streak = 0
        self.last_unique_price = None
        
    def update(self, mid, spread):
        """
        Updates internal state with a new observation and returns the feature dict if ready.
        Otherwise returns None.
        """
        if len(self.mids) > 0:
            self.diffs.append(mid - self.mids[-1])
            
        self.mids.append(mid)
        self.spreads.append(spread)
        self.last_mid = mid
        
        if self.last_unique_price is not None and abs(mid - self.last_unique_price) < 0.001:
            self.price_streak += 1
        else:
            self.price_streak = 0
            self.last_unique_price = mid
            
        if len(self.mids) >= 2:
            prev_mid = self.mids[-2]
            convergence = (mid - 0.5) - (prev_mid - 0.5)
            self.convergence_deque.append(convergence)
        
        # We need enough data to calculate all features.
        # Minimum needed: 50 spreads, 30 mids, 14 diffs.
        if len(self.spreads) < 50 or len(self.mids) < 30 or len(self.diffs) < 14:
            return None
            
        # momentum_5 calculates pct_change(5) = (current / mid[-6]) - 1
        momentum_5 = (mid / self.mids[-6]) - 1.0 if self.mids[-6] != 0 else 0.0
        
        # momentum_20 calculates pct_change(20) = (current / mid[-21]) - 1
        momentum_20 = (mid / self.mids[-21]) - 1.0 if self.mids[-21] != 0 else 0.0
        
        # vol_10 = std over last 10
        vol_10 = np.std(list(self.mids)[-10:], ddof=1)
        
        # spread_z
        spread_50 = list(self.spreads)
        spread_std = np.std(spread_50, ddof=1)
        spread_z = (spread - np.mean(spread_50)) / spread_std if spread_std != 0 else 0.0
        
        # mean_revert over last 30
        mean_revert = mid - np.mean(list(self.mids))
        
        # z_score: standardized deviation from mean
        mid_std = np.std(list(self.mids), ddof=1)
        z_score = mean_revert / mid_std if mid_std != 0 else 0.0
        
        # rsi over 14 periods
        diffs_14 = list(self.diffs)
        avg_gain = sum(d for d in diffs_14 if d > 0) / 14.0
        avg_loss = sum(-d for d in diffs_14 if d < 0) / 14.0
        
        if avg_loss == 0:
            rsi = 100.0 if avg_gain > 0 else 50.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
            
        price_uncertainty = abs(mid - 0.5)
        
        convergence_rate = np.mean(list(self.convergence_deque)) if len(self.convergence_deque) >= 3 else 0.0
        
        spread_change = spread - self.last_spread if self.last_spread > 0 else 0.0
        self.last_spread = spread
        
        convergence_magnitude = abs(np.mean(list(self.convergence_deque))) if len(self.convergence_deque) >= 3 else 0.0
        
        return {
            "mid": mid,
            "spread": spread,
            "momentum_5": momentum_5,
            "momentum_20": momentum_20,
            "vol_10": vol_10,
            "spread_z": spread_z,
            "mean_revert": mean_revert,
            "z_score": z_score,
            "rsi": rsi,
            "price_uncertainty": price_uncertainty,
            "convergence_rate": convergence_rate,
            "spread_change": spread_change,
            "convergence_magnitude": convergence_magnitude,
            "price_streak": self.price_streak
        }
