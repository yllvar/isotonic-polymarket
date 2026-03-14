import numpy as np
from collections import deque

class EnhancedIncrementalFeatures:
    """
    Computes technical features incrementally (O(1) to O(K) complexity per update)
    including volume-based features for better predictive power.
    This guarantees sub-millisecond latency per tick, eliminating jitter on the event loop.
    """
    def __init__(self, token_id):
        self.token_id = token_id
        # Max lookback for mid is 30 for mean_revert.
        # Max lookback for spread is 50 for spread_z.
        # Max lookback for differences is 14 for RSI.
        # Max lookback for volume features is 50.
        self.mids = deque(maxlen=30)
        self.spreads = deque(maxlen=50)
        self.diffs = deque(maxlen=14)
        self.volumes_usdc = deque(maxlen=50)
        self.volumes_shares = deque(maxlen=50)
        self.last_mid = 0.0
        self.last_volume_usdc = 0.0
        self.last_volume_shares = 0.0
        
    def update(self, mid, spread, volume_usdc=0.0, volume_shares=0.0):
        """
        Updates internal state with a new observation and returns the feature dict if ready.
        Otherwise returns None.
        """
        if len(self.mids) > 0:
            self.diffs.append(mid - self.mids[-1])
        
        self.mids.append(mid)
        self.spreads.append(spread)
        self.volumes_usdc.append(volume_usdc)
        self.volumes_shares.append(volume_shares)
        self.last_mid = mid
        self.last_volume_usdc = volume_usdc
        self.last_volume_shares = volume_shares
        
        # We need enough data to calculate all features.
        # Minimum needed: 50 spreads, 30 mids, 14 diffs, 50 volume points.
        if len(self.spreads) < 50 or len(self.mids) < 30 or len(self.diffs) < 14 or len(self.volumes_usdc) < 50:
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
        
        # rsi over 14 periods
        diffs_14 = list(self.diffs)
        avg_gain = sum(d for d in diffs_14 if d > 0) / 14.0
        avg_loss = sum(-d for d in diffs_14 if d < 0) / 14.0
        
        if avg_loss == 0:
            rsi = 100.0 if avg_gain > 0 else 50.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
        
        # Volume-based features
        # volume_ratio_30: average volume ratio (USD/shares) over last 30 periods
        if len(self.volumes_usdc) >= 30 and len(self.volumes_shares) >= 30:
            recent_vol_usdc = list(self.volumes_usdc)[-30:]
            recent_vol_shares = list(self.volumes_shares)[-30:]
            # Avoid division by zero
            volume_ratios = [usdc/(shares+1e-10) for usdc, shares in zip(recent_vol_usdc, recent_vol_shares)]
            volume_ratio_30 = np.mean(volume_ratios) if volume_ratios else 0.0
        else:
            volume_ratio_30 = 0.0
            
        # volume_momentum_5: pct_change of total volume over last 5 periods
        if len(self.volumes_usdc) >= 6:
            volume_momentum_5 = (self.volumes_usdc[-1] / self.volumes_usdc[-6]) - 1.0 if self.volumes_usdc[-6] != 0 else 0.0
        else:
            volume_momentum_5 = 0.0
            
        # volume_volatility_10: volatility of volume over last 10 periods
        if len(self.volumes_usdc) >= 10:
            volume_volatility_10 = np.std(list(self.volumes_usdc)[-10:], ddof=1)
        else:
            volume_volatility_10 = 0.0
            
        # volume_imbalance_30: ratio of current volume to average volume over last 30 periods
        if len(self.volumes_usdc) >= 30:
            avg_volume_30 = np.mean(list(self.volumes_usdc)[-30:])
            volume_imbalance_30 = self.last_volume_usdc / (avg_volume_30 + 1e-10) if avg_volume_30 > 0 else 1.0
        else:
            volume_imbalance_30 = 1.0
            
        # dollar_volume_momentum_5: pct_change of dollar volume over last 5 periods
        if len(self.volumes_usdc) >= 6:
            dollar_volume_momentum_5 = (self.volumes_usdc[-1] / self.volumes_usdc[-6]) - 1.0 if self.volumes_usdc[-6] != 0 else 0.0
        else:
            dollar_volume_momentum_5 = 0.0
            
        return {
            "mid": mid,
            "spread": spread,
            "momentum_5": momentum_5,
            "momentum_20": momentum_20,
            "vol_10": vol_10,
            "spread_z": spread_z,
            "mean_revert": mean_revert,
            "rsi": rsi,
            # Volume-based features
            "volume_ratio_30": volume_ratio_30,
            "volume_momentum_5": volume_momentum_5,
            "volume_volatility_10": volume_volatility_10,
            "volume_imbalance_30": volume_imbalance_30,
            "dollar_volume_momentum_5": dollar_volume_momentum_5
        }

# Backward compatibility alias
IncrementalFeatures = EnhancedIncrementalFeatures