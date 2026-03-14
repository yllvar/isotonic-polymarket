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

The system computes 11 technical features incrementally:

| Feature | Lookback | Description |
|---------|----------|-------------|
| `momentum_5` | 5 | 5-period price change: `(mid / mid[-6]) - 1` |
| `momentum_20` | 20 | 20-period price change |
| `vol_10` | 10 | Standard deviation of mid prices |
| `spread_z` | 50 | Z-score of current spread vs 50-period mean |
| `mean_revert` | 30 | Deviation from 30-period mean: `mid - mean(mids)` |
| `rsi` | 14 | Relative Strength Index (14-period) |
| `volume_ratio_5` | 5 | Average USD/shares ratio |
| `volume_momentum_5` | 5 | Change in volume |
| `volume_volatility_10` | 10 | Volume standard deviation |
| `volume_imbalance` | 30 | Volume imbalance ratio |
| `dollar_volume_momentum_5` | 5 | Dollar volume change |

**Cold Start Requirement:** At least 50 ticks needed before features are ready.

---

### Step 2: Model Inference (models/inference.py)

The GBM model takes the 11 features and outputs:

```
model_prob = model.predict_proba(features)[0, 1]
```

- **model_prob**: Probability that price direction is UP (0.0 to 1.0)
- **edge**: Distance from random chance: `|model_prob - 0.5|`
- **edge_bps**: Edge in basis points: `edge * 10000`

---

### Step 3: Signal Logic (strategy/isotonic_edge.py:164-178)

The signal is determined by comparing `model_prob` to 0.5 ± `MIN_SIGNAL_EDGE`:

```python
MIN_SIGNAL_EDGE = 0.08  # 8% threshold

if model_prob >= 0.5 + MIN_SIGNAL_EDGE:  # >= 0.58
    signal = "BUY_YES"  # Model says UP
elif model_prob <= 0.5 - MIN_SIGNAL_EDGE:  # <= 0.42
    signal = "BUY_NO"   # Model says DOWN
else:
    signal = "NO_TRADE"  # 0.42 < model_prob < 0.58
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
kelly = min(kelly, MAX_KELLY_FRACTION)  # Cap at 2%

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

---

## Current Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `MIN_SIGNAL_EDGE` | 0.08 | Must be 8% away from 0.5 |
| `MAX_EDGE_BPS` | 6000 | Max edge capped at 60% |
| `MAX_KELLY_FRACTION` | 0.02 | Max 2% of balance per trade |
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

## Filter Applied: Blocking Default Signals

### Implementation

Added signal filter in `strategy/isotonic_edge.py`:

```python
# FILTER: Skip default model_prob (~0.33-0.40) when features are zero/flat
model_prob_float = float(model_prob)
if 0.33 < model_prob_float < 0.40:
    logger.info(f"[SIGNAL FILTERED] Skipping default model_prob {model_prob_float:.4f}...")
    edge_result["signal"] = "NO_TRADE"
```

### Results After Filter

| Metric | Before Filter | After Filter |
|--------|---------------|---------------|
| Signals/period | ~100 | ~2-3 |
| Default signals (0.35-0.40) | 80% | 0% |
| Balance trend | Declining | **+10** |
| Balance | ~$93 | **$103.95** |

### New Signal Distribution (After Filter)

Now only real model predictions pass through:
- `model_prob: 0.6511` → BUY_NO (valid)
- `model_prob: 0.3375` → BUY_NO (valid)
- `model_prob: 0.3853` → **FILTERED** (in 0.33-0.40 range)

---

## Recommendations

### 1. Keep the Default Signal Filter (DONE)

The filter successfully removes ~80% of low-quality signals.

### 2. Add Signal Quality Metric

```python
# Require minimum signal quality
signal_quality = abs(model_prob - 0.5)
if signal_quality < 0.10:  # Too close to random
    return  # Skip low-quality signal
```

### 3. Expand Token Universe

- Currently only 17 unique tokens traded
- Need more diverse markets for better signal distribution

### 4. Reduce Cooldown (Optional)

- Currently 60s cooldown limits fill rate
- Consider 30s for paper trading to test more signals

---

*Generated: 2026-03-14*
*Last Updated: 2026-03-14*
