# Trading Signal System Documentation

## Overview

The trading signal system uses a gradient boosting model with isotonic calibration to generate trade signals based on technical features extracted from real-time Polymarket orderbook data.

---

## Signal Flow Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          TRADING SIGNAL PIPELINE                            │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌─────────┐
│  WebSocket   │───▶│  Incremental     │───▶│    GBM Model    │───▶│ Signal  │
│  Orderbook   │    │  Feature Engine  │    │  (Inference)    │    │ Logic   │
└──────────────┘    └──────────────────┘    └─────────────────┘    └─────────┘
                                                                             
       │                      │                        │                  │
       │                      │                        │                  │
       ▼                      ▼                        ▼                  ▼
   mid, spread           features_dict           model_prob          BUY_YES
   volume               momentum_5               edge_bps           BUY_NO
                       vol_10                   kelly_size         NO_TRADE
                       rsi
                       mean_revert
```

---

## Step-by-Step Signal Generation

### Step 1: Feature Engineering (features/incremental.py)

The system computes 12 features incrementally (11 technical + 1 sentiment):

| Feature | Index | Lookback | Description |
|---------|-------|----------|-------------|
| `momentum_5` | 0 | 5 | 5-period price change: `(mid / mid[-6]) - 1` |
| `momentum_20` | 1 | 20 | 20-period price change |
| `vol_10` | 2 | 10 | Standard deviation of mid prices |
| `spread_z` | 3 | 50 | Z-score of current spread vs 50-period mean |
| `mean_revert` | 4 | 30 | Deviation from 30-period mean: `mid - mean(mids)` |
| `rsi` | 5 | 14 | Relative Strength Index (14-period) |
| `sentiment` | 6 | - | VADER sentiment score from crypto news (scaled -0.1 to +0.1) |
| `volume_ratio_5` | 7 | 5 | Average USD/shares ratio |
| `volume_momentum_5` | 8 | 5 | Change in volume |
| `volume_volatility_10` | 9 | 10 | Volume standard deviation |
| `volume_imbalance` | 10 | 30 | Volume imbalance ratio |
| `dollar_volume_momentum_5` | 11 | 5 | Dollar volume change |

**Note:** Sentiment (feature index 6) is now included in the model training and inference. It uses a hybrid approach where:
- Sentiment is a proper feature in the trained model (Option A)
- Live sentiment scores receive a boost weight of 10.0 to compensate for limited variance in training data (Option B)

**Cold Start Requirement:** At least 50 ticks needed before features are ready.

---

### Step 2: Model Inference (models/inference.py)

The GBM model takes the 12 features and outputs:

```
model_prob = model.predict_proba(features)[0, 1]
```

- **model_prob**: Probability that price direction is UP (0.0 to 1.0)
- **edge**: Distance from random chance: `|model_prob - 0.5|`
- **edge_bps**: Edge in basis points: `edge * 10000`

#### Hybrid Sentiment Approach

The model uses a **hybrid approach** for sentiment integration:

1. **Option A (Model Feature)**: Sentiment is trained as the 7th feature in the model
2. **Option B (Post-Processing Boost)**: Live sentiment scores receive a boost:

```python
SENTIMENT_BOOST_WEIGHT = 10.0

if sentiment_score is not None:
    sentiment_boost = sentiment_score * SENTIMENT_BOOST_WEIGHT
    model_prob = model_prob + sentiment_boost
```

This hybrid approach compensates for limited sentiment variance in historical training data (most values are 0.0).

#### Probability Clamping

Model probability is clamped to stay within MAX_EDGE_BPS limits:
- MAX_EDGE_BPS = 3500 → probability range: 0.16 to 0.84

---

### Step 3: Signal Logic (strategy/isotonic_edge.py)

The signal is determined by comparing `model_prob` to 0.5 ± `MIN_SIGNAL_EDGE`:

```python
MIN_SIGNAL_EDGE = 0.30  # 30% threshold (requires 80%+ confidence)

if model_prob >= 0.5 + MIN_SIGNAL_EDGE:  # >= 0.80
    signal = "BUY_YES"  # Model says YES will win
elif model_prob <= 0.5 - MIN_SIGNAL_EDGE:  # <= 0.20
    signal = "BUY_NO"   # Model says NO will win (or YES will lose)
else:
    signal = "NO_TRADE"  # 0.20 < model_prob < 0.80
```

**Key Insight:** The signal is independent of whether we're evaluating a YES or NO token. The model predicts whether YES will win (UP) or lose (DOWN), and we translate that directly to BUY_YES or BUY_NO.
```

#### Signal Direction Mapping

| Token | Model Prediction | Signal | Explanation |
|-------|-----------------|--------|-------------|
| YES | UP (prob ≥ 0.58) | BUY_YES | Buying YES means betting price goes up |
| YES | DOWN (prob ≤ 0.42) | BUY_NO | Selling YES means betting price goes down |
| NO | UP (prob ≥ 0.58) | BUY_NO | YES up → NO down |
| NO | DOWN (prob ≤ 0.42) | BUY_YES | YES down → NO up |

---

### Step 4: Position Sizing (Kelly Criterion)

```python
kelly = edge * 2              # Simplified Kelly
kelly = min(kelly, MAX_KELLY_FRACTION)  # Cap at 0.5% (conservative)

trade_size = (balance * kelly) / market_price
```

---

### Step 5: Risk Guards

| Guard | Condition | Action |
|-------|-----------|--------|
| **Cooldown** | < 60s since last trade | Skip signal |
| **Collateral** | > 70% locked | Skip synthetic SELL |
| **Position Limit** | > 50 shares/token | Skip BUY |
| **Min Price** | < $0.10 or > $0.90 | Skip signal |
| **Cold Start** | All features = 0 | Skip signal |
| **Volatility** | vol_10 < 0.001 | Skip signal |
| **Momentum** | momentum < 2% | Skip signal |
| **Confidence** | edge < 1500 bps | Skip signal |

---

## Current Configuration (Updated 2026-03-14)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `MIN_SIGNAL_EDGE` | 0.08 | Must be 8% away from 0.5 |
| `MAX_EDGE_BPS` | 6000 | Max edge capped at 60% |
| `MAX_KELLY_FRACTION` | 0.005 | Max 0.5% of balance per trade (conservative) |
| `MAX_COLLATERAL_RATIO` | 0.70 | Max 70% collateral for shorts |
| `MIN_MARKET_PRICE` | 0.10 | Skip markets < $0.10 or > $0.90 |

---

## Signal Analysis Findings

### Issue: Model Defaulting to 0.3585

**Observation:** In Railway logs, 161 out of 204 signals show `model_prob: 0.3585`.

**Root Cause:** When Polymarket prices stay flat (common for prediction markets), features default to zero values. The model was trained on real market data with non-zero features, so with zero inputs it outputs a biased default (~0.3585).

**Impact:**
- Signal becomes one-sided (mostly BUY_YES because 0.3585 < 0.42)
- Creates systematic long bias
- Edge calculation: `|0.3585 - 0.5| = 0.1415` → 1415 bps

### Fill Rate Analysis

**Observation:** Only ~14% of signals result in fills (28 fills / 204 signals).

**Reasons:**
1. **60-second cooldown** - Same token can't trade more than once per minute
2. **Collateral limit** - May block synthetic SELLs
3. **Position limits** - May block additional BUYs
4. **Same tokens** - Signals repeatedly for same tokens (limited universe)

---

## Recommendations for Improvement

### 1. Fix Model Default Issue

**Option A:** Stricter cold-start filtering
```python
# Only trade when features have meaningful variance
if abs(momentum_5) < 0.001 and abs(momentum_20) < 0.001:
    return  # Skip - features not informative
```

**Option B:** Add feature normalization
```python
# Normalize features to prevent zero-input bias
features = [f if abs(f) > 1e-6 else 0.5 for f in features]
```

### 2. Improve Signal Diversity

- Expand token universe
- Add more market pairs
- Reduce cooldown to 30s for more fills

### 3. Add Signal Validation

```python
# Validate signal makes economic sense
if edge_bps > 3000 and model_prob < 0.3:
    logger.warning(f"Suspicious signal: high edge but low prob")
    return
```

---

## Appendix: Signal Log Example

```
2026-03-14 04:36:36,542 [INFO] TRADE SIGNAL for 1854853...: {
    'model_prob': 0.4132,      # Model says DOWN
    'market_price': 0.41,       # Current price
    'edge_bps': 850.4,         # |0.4132 - 0.5| * 10000 = 868 bps
    'signal': 'BUY_YES',       # For YES token, DOWN → BUY_NO
    'kelly_size': 0.02         # Capped at 2%
}
```

---

## Evidence-Based Analysis (Railway Data)

### Data Summary

| Metric | Value |
|--------|-------|
| Signals Analyzed | 100 |
| Unique Tokens | 17 |
| Signals per Token | 5.9 avg |
| Fills | 8 (8% fill rate) |

### Model Probability Distribution

| Probability Range | Count | Description |
|-------------------|-------|-------------|
| 0.35-0.40 | 80 (80%) | **DEFAULT** - features at zero |
| 0.40-0.42 | 2 (2%) | Near threshold - unclear |
| 0.58-0.70 | 14 (14%) | **REAL** signals - model has info |

### Key Finding: 80% of Signals Use Default model_prob (0.3585)

**Root Cause:** When Polymarket prices stay flat:
- `momentum_5 ≈ 0`, `momentum_20 ≈ 0`, `vol_10 ≈ 0`
- Features have no variance
- Model defaults to ~0.3585 (trained bias)

**Impact:**
- `model_prob = 0.3585 < 0.42` → triggers BUY_NO for YES tokens
- Signal gets inverted for NO tokens → BUY_YES
- Creates **systematic long bias**

### Signal Distribution

| Signal | Count | Percentage |
|--------|-------|------------|
| BUY_YES | 65 | 65% |
| BUY_NO | 35 | 35% |

### Fill Rate Analysis

- **Signals:** 100
- **Fills:** 8 (8%)
- **Why so low?**
  1. 60-second cooldown blocks repeated trades
  2. Same 17 tokens traded repeatedly
  3. No collateral limit blocks (0 warnings)

### Good Signals (14%)

These have diverse `model_prob` values (0.58-0.70) and represent **REAL model predictions**:
- Example: `prob=0.7045` → `edge=2053 bps` → strong signal

---

## Filter Applied: Feature Variance Requirement

### Implementation (Option B)

Instead of filtering by model probability, we now require feature variance:

```python
# FILTER: Require feature variance - only trade when there's actual market movement
momentum_5 = abs(features_dict.get("momentum_5", 0))
momentum_20 = abs(features_dict.get("momentum_20", 0))

if momentum_5 < 0.01 and momentum_20 < 0.02:
    # No meaningful price movement - skip trading
    edge_result["signal"] = "NO_TRADE"
```

### Why This is Better

| Old Filter (Model Prob) | New Filter (Feature Variance) |
|------------------------|------------------------------|
| Blocks 0.33-0.40 prob | Requires momentum_5 > 1% OR momentum_20 > 2% |
| Relies on model behavior | Relies on market behavior |
| Fragile to model changes | Robust - market movement is observable |

### Results

| Metric | Before Filter | After Filter |
|--------|---------------|---------------|
| Valid signals | ~0-1/period | ~3-5/period |
| Signal quality | Diverse prob (0.27-0.70) | Only when momentum exists |
| Trading | Blocked | Active |

---

## Stricter Filters Implemented (2026-03-14)

### Problem Identified

Analysis of Railway logs revealed:
- **87.8% of trades** had `model_prob = 0.5` (default output when features are flat)
- The model was trained on moving markets but deployed on flat Polymarket conditions
- Trading on random model outputs → ~50% win rate → losses from fees/spread

### Solution: Three-Layer Filter

```python
# FILTER 1: Volatility requirement
has_volatility = vol_10 > 0.001  # Market must be moving

# FILTER 2: Momentum requirement  
has_momentum = momentum_5 > 0.02 or momentum_20 > 0.03  # 2-3% price movement

# FILTER 3: Confidence requirement
has_confidence = edge_bps > 1500  # Model must be confident

if not has_volatility:
    return "NO_TRADE"  # Skip - no volatility
elif not has_momentum:
    return "NO_TRADE"  # Skip - no momentum
elif not has_confidence:
    return "NO_TRADE"  # Skip - low confidence
```

### Filter Effectiveness (Simulation Results)

| Metric | Without Filters | With Filters |
|--------|---------------|--------------|
| Total Trades | 41 | 5 |
| Filtered Out | 0 | 36 (87.8%) |
| Avg Edge | 1,148 bps | 2,018 bps |
| Low Confidence | 32 trades | 0 trades |

### Key Findings

1. **87.8% rejection rate** - Stricter filters dramatically reduce trading
2. **Root cause confirmed**: Model defaults to random (0.5) when features are flat
3. **Only confident trades pass**: edge > 1500 bps ensures high-quality signals

### Configuration Changes

| Parameter | Old Value | New Value | Reason |
|-----------|-----------|------------|--------|
| `MAX_KELLY_FRACTION` | 0.02 (2%) | 0.005 (0.5%) | Limit damage per trade |
| `MIN_EDGE_BPS` | N/A | 1500 | Only trade when confident |

---

## Regime-Aware Strategy Implementation (2026-03-14)

### Problem

The fundamental issue: **Market Regime Mismatch**
- Model trained on MOVING markets (price direction prediction)
- Deployed on FLAT Polymarket conditions
- When features are zero → model outputs random predictions

### Solution: Dual-Regime Strategy

Instead of just filtering, we now detect market regime and use appropriate signals:

```python
# Regime Detection
if has_volatility and is_moving:
    regime = "MOVING"  # Use directional model
elif USE_MEAN_REVERT_IN_FLAT and has_mean_revert_opportunity:
    regime = "MEAN_REVERT"  # Use mean reversion
else:
    regime = "NO_SIGNAL"  # No clear signal
```

### Moving Market Regime (High Momentum)

- Uses directional model (price UP vs DOWN)
- Requires: momentum_5 > 2% OR momentum_20 > 3%
- Requires: edge > 1500 bps (high confidence)

### Sentiment Regime (Low Volatility)

- Uses model with sentiment boost when there is some volatility
- Requires: has_volatility (vol_10 > 0.005)
- Applies SENTIMENT_BOOST_WEIGHT to model probability

### Sentiment-Only Regime (Flat Markets)

- Uses model with sentiment boost even in flat markets (no momentum, no volatility)
- This is the primary regime for generating high-conviction signals
- Requires: sentiment boost pushes model_prob >= 0.80 or <= 0.20
- Uses SENTIMENT_BOOST_WEIGHT = 10.0 to compensate for training data limitations

### Mean Reversion Regime (Flat Markets)

- Uses mean reversion signal when:
  - Price is away from 30-period mean (> 2%)
  - Volatility exists
- Logic: Price always reverts to mean
  - Price BELOW mean → expect UP → BUY_YES
  - Price ABOVE mean → expect DOWN → BUY_NO
- Edge = |mean_revert| * 0.3 (conservative multiplier)

### New Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MIN_SIGNAL_EDGE` | 0.30 | Min edge threshold (30% = 80% confidence required) |
| `MIN_EDGE_BPS_FILTER` | 2000 | Min edge in bps for high-conviction signals |
| `SENTIMENT_BOOST_WEIGHT` | 10.0 | Weight for sentiment post-processing boost |
| `USE_MEAN_REVERT_IN_FLAT` | False | Enable mean reversion in flat markets |
| `MIN_MEAN_REVERT` | 0.02 | Min 2% away from mean |
| `MEAN_REVERT_EDGE_MULT` | 0.3 | Edge multiplier for mean reversion |

---

*Generated: 2026-03-14*
*Last Updated: 2026-03-15*
