# AGENTS.md - Guidelines for Agentic Coding in Isotonic Polymarket Bot

## Repository Overview
This is a production-grade Python algorithmic trading bot for Polymarket prediction markets. It uses:
- Polymarket CLOB API and WebSockets for real-time orderbook data
- NLP sentiment analysis (FinBERT/VADER) from crypto news feeds
- Gradient Boosting model trained on directional targets for edge detection
- Walk-forward paper trading simulator
- Historical subgraph data extraction for model training

## Development Commands

### Environment Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Create .env file (copy from template or create new)
# Required variables: WALLET_ADDRESS, PRIVATE_KEY (for live trading)
# Optional: MODEL_PATH, PAPER_TRADE, LOG_LEVEL, etc.
```

### Testing
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_config.py

# Run specific test function
pytest tests/test_config.py::test_wallet_address_is_evm_compatible

# Run tests with verbose output
pytest -v

# Run tests with coverage (if coverage.py installed)
pytest --cov=.

# Run a single test from a file (using line number)
pytest tests/test_main.py::test_select_dynamic_markets_success -v

# Run strategy-specific tests
pytest tests/test_strategy.py -v

# Run execution-related tests
pytest tests/test_execution.py -v
```

### Linting & Code Quality
```bash
# Check for syntax errors
python -m py_compile *.py core/*.py execution/*.py features/*.py models/*.py strategy/*.py scripts/*.py tests/*.py

# Basic formatting check with autopep8 (if installed)
autopep8 --diff --recursive .

# Check for common issues with pylint (if installed)
pylint core/ execution/ features/ models/ strategy/ tests/
```

### Running the Bot
```bash
# Paper trading (default)
python main.py

# Live trading (requires proper .env configuration)
# Set PAPER_TRADE=False in .env
python main.py

# Model training pipeline
python extract_subgraph_history.py  # Extract historical data
python train_model.py               # Train calibration model
python main.py                      # Run bot with new model

# Bench testing (backtesting with historical data)
python run_bench.py [days]          # Run bench test for specified days (default: 1)
python optimize_bench.py            # Run parameter sweep optimization

# Data visualization
python visualize_data.py            # Generate analysis graphs

# Analyze trading performance
python analyze_paper_trades.py      # Analyze paper trading results
python analyze_bench_trades.py      # Analyze bench trading results

### Robustness & Audit Utilities
The `scripts/` directory contains tools for operational resilience:
- `python scripts/export_episodes.py`: Export structured training data from SQLite.
- `python scripts/compare_pnl.py`: Compare Paper vs. Bench PnL for divergence analysis.
- `python scripts/sync_clob.py`: (Internal) Foundation for live state reconciliation.
```

### Code Style Guidelines

#### Import Organization
1. Standard library imports first (alphabetical)
2. Third-party imports second (alphabetical)
3. Local application imports third (alphabetical)
4. Blank line between each section
5. Use absolute imports from project root when possible

Example:
```python
# Standard library
import asyncio
import json
import logging
import os
from typing import Dict, List, Optional

# Third-party
import joblib
import numpy as np
import pandas as pd
import pytest
import requests
import websockets
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Local imports
from core.config import POLY_REST_API, POLY_WS_API
from core.utils import calculate_kelly_fraction
from execution.order_tracker import OrderTracker
from execution.order_manager import OrderManager
# ...
tracker = OrderTracker()
order_manager = OrderManager(client, tracker=tracker)
# State modifications must be awaited
await tracker.add_order(token_id, "BUY", 0.5, 10.0)
await order_manager.process_tick(token_id, book)
```

#### Type Hints
- Use type hints for all function parameters and return values
- Use `Optional[T]` for values that can be None
- Use `List[T]` for homogeneous lists
- Use `Dict[K, V]` for dictionaries
- Import typing constructs from `typing` module

Example:
```python
from typing import Dict, List, Optional, Tuple

def calculate_edge_probability(
    market_data: Dict[str, float],
    model_weights: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """Calculate edge probability and confidence."""
    # implementation
    return probability, confidence
```

#### Naming Conventions
- Classes: `PascalCase` (e.g., `IsotonicEdgeStrategy`)
- Functions and variables: `snake_case` (e.g., `calculate_kelly_fraction`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_KELLY_FRACTION`)
- Private methods/variables: `_snake_case` (single leading underscore)
- File names: `snake_case.py` (e.g., `train_model.py`)
- Test files: `test_*.py` or `*_test.py`

#### Error Handling
- Use specific exception types rather than bare `except:`
- Log exceptions with appropriate context before re-raising
- For trading operations, distinguish between recoverable and fatal errors
- Use `try/except/else/finally` blocks appropriately
- In async functions, handle cancellation properly

Example:
```python
try:
    await websocket.connect()
except websockets.exceptions.ConnectionClosedError:
    logger.warning("WebSocket connection closed, attempting reconnect...")
    await asyncio.sleep(5)
    raise  # Re-raise after logging
except Exception as e:
    logger.error(f"Unexpected websocket error: {e}")
    raise RuntimeError(f"Failed to establish websocket connection: {e}") from e
```

#### Documentation
- All public classes and functions must have docstrings
- Docstrings should follow Google or NumPy style
- Include parameter types, return types, and exceptions raised
- Complex algorithms should have inline comments explaining the logic
- Keep comments up-to-date when modifying code

Example:
```python
def calculate_kelly_fraction(
    win_probability: float,
    payoff_ratio: float,
    fraction: float = 1.0
) -> float:
    """
    Calculate Kelly criterion fraction for optimal bet sizing.
    
    Args:
        win_probability: Probability of winning (0-1)
        payoff_ratio: Ratio of average win to average loss
        fraction: Fraction of Kelly to use (default: 1.0 for full Kelly)
        
    Returns:
        Kelly fraction as percentage (0-1)
        
    Raises:
        ValueError: If win_probability is not between 0 and 1
    """
    if not 0 <= win_probability <= 1:
        raise ValueError("win_probability must be between 0 and 1")
        
    kelly = (win_probability * payoff_ratio - (1 - win_probability)) / payoff_ratio
    return max(0, kelly * fraction)
```

#### Async/Await Patterns
- Use `async def` for coroutines
- Properly await all async calls
- Use `asyncio.gather()` for concurrent operations
- Handle cancellation with try/except blocks
- Never block the event loop with synchronous code in async functions

Example:
```python
async def fetch_multiple_endpoints(urls: List[str]) -> List[Dict]:
    """Fetch data from multiple endpoints concurrently."""
    tasks = [fetch_single_endpoint(url) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle exceptions in results
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Failed to fetch {urls[i]}: {result}")
            processed_results.append({})  # Return empty dict on failure
        else:
            processed_results.append(result)
            
    return processed_results
```

#### Configuration Management
- Use environment variables for configuration via `python-dotenv`
- Access configuration through `core.config` module
- Provide sensible defaults in code
- Document all configuration options
- Never commit secrets to version control

##### Key Configuration Options

| Variable | Current | Description |
|----------|---------|-------------|
| `MAX_KELLY_FRACTION` | 0.02 (2%) | Kelly criterion fraction - high conviction |
| `MAX_SPREAD` | 0.20 (20%) | Skip markets with spread > 20% |
| `MAX_GAP_FROM_MID` | 0.10 (10%) | Skip if gap from mid to edge > 10% |
| `PAPER_SLIPPAGE_TOLERANCE` | 0.05 (5%) | Max slippage for paper fills |
| `MAX_COLLATERAL_RATIO` | 0.70 | Max collateral for shorts (70% - aggressive) |
| `MIN_MARKET_PRICE` | 0.10 | Skip markets below $0.10 |
| `MIN_SIGNAL_EDGE` | 0.30 | Min edge threshold (30% = 80% confidence required) |
| `MIN_EDGE_BPS_FILTER` | 2000 | Min edge in bps for high-conviction signals |
| `MAX_EDGE_BPS` | 3500 | Max edge in bps (35%) - safety cap |
| `MAX_POSITION_SHARES` | 50 | Max shares per token |
| `MIN_POSITION_VALUE` | 2.0 | Min position value before cleanup |
| `MIN_LIQUIDITY` | 50000 | Min market liquidity ($50k) |
| `MIN_DAYS_TO_SETTLEMENT` | 7 | Min days until market settles |
| `VIRTUAL_BALANCE` | $1000 | Paper trading starting balance |
| `USE_MEAN_REVERT_IN_FLAT` | False | Enable mean reversion in flat markets |
| `SENTIMENT_BOOST_WEIGHT` | 10.0 | Weight for sentiment post-processing boost |

#### Trading-Specific Guidelines
- All monetary values should use `float` for precision (USDC has 6 decimals)
- Position sizes must respect MAX_POSITION_SHARES and MAX_COLLATERAL_RATIO
- Implement proper slippage and fee modeling
- Use paper trading mode by default for safety
- Log all trading decisions with sufficient detail for audit
- Validate all market data before use

## Testing Guidelines

### Unit Tests
- Test individual functions in isolation
- Mock external dependencies (APIs, databases, websockets)
- Use pytest fixtures for common test setup
- Test edge cases and error conditions
- Aim for >80% code coverage on core logic

### Integration Tests
- Test interactions between components
- Use temporary directories/files for file-based tests
- Mock external services but test real integration points
- Test end-to-end workflows where feasible

### Test Structure
- Arrange-Act-Assert pattern
- Descriptive test names that explain what is being tested
- One assertion per test when possible (but practical multiple related assertions OK)
- Use parametrize for testing multiple input combinations

Example:
```python
def test_kelly_fraction_calculation():
    """Test Kelly fraction calculation with various inputs."""
    # Test case 1: Positive edge
    assert calculate_kelly_fraction(0.6, 2.0) == 0.4
    
    # Test case 2: No edge
    assert calculate_kelly_fraction(0.5, 2.0) == 0.0
    
    # Test case 3: Negative edge (should return 0)
    assert calculate_kelly_fraction(0.4, 2.0) == 0.0
```

## Security Considerations
- Never log private keys or sensitive credentials
- Validate all external inputs
- Use environment variables for secrets
- Implement proper error handling to avoid information leakage
- Regularly update dependencies
- Consider using hardware wallets for live trading

## Performance Considerations
- Use asynchronous I/O for network operations
- Cache frequently accessed data when appropriate
- Use efficient data structures (sets for lookups, etc.)
- Avoid blocking operations in async contexts
- Profile performance bottlenecks periodically

## Deployment Notes
- The bot defaults to paper trading mode (`PAPER_TRADE=True`)
- For live trading, set `PAPER_TRADE=False` and configure wallet credentials
- Monitor logs regularly for unexpected behavior
- Consider setting up automated restarts for production deployment
- Keep model files backed up and versioned

## Key Implementation Insights (From Analysis)
1. **Signal Logic**: In `models/inference.py`, ensure edge comparisons use `>=` and `<=` for signal generation to avoid missing borderline cases
2. **Parameter Tuning**: The `MIN_SIGNAL_EDGE` parameter in `core.config` significantly affects trade frequency and quality - optimize using `optimize_bench.py`
3. **Risk Management**: The `risk_guard_loop` in `strategy/isotonic_edge.py` provides essential protections including take profit, stop loss, and stale signal detection
4. **Execution Quality**: Trades have a 60-second cooldown per token to prevent excessive trading (`last_order_time` mechanism)
5. **Model Hot-reloading**: The strategy supports automatic model retraining via callback from `OrderManager`
6. **Sentiment Analysis**: Uses FinBERT (ProsusAI/finbert) with VADER fallback for financial sentiment analysis from crypto news feeds
7. **Feature Order**: Critical to maintain consistent feature ordering between training (`train_model.py`) and inference (`models/inference.py`)

## Slippage and Liquidity Problem (Root Cause Analysis)

### The Problem
During production testing, trades were being rejected with "insufficient liquidity" errors. Analysis revealed:

1. **Orderbook Mismatch**: Model used `mid` price but actual orderbook had:
   - BUY: best_ask far above mid (e.g., 0.297 vs mid 0.172 = 73% gap!)
   - SELL: best_bid far below mid (e.g., 0.23 vs mid 0.285 = 19% gap)

2. **Trade Success Rates**: BUY: 70%, SELL: 50%, Overall: 64%

3. **Root Cause**: Many Polymarket tokens have extremely illiquid orderbooks with liquidity only at extremes (0.01 or 0.99)

### The Solution (Option E - Liquidity Filtering)
Implemented two filters in `strategy/isotonic_edge.py`:

```python
MAX_SPREAD = 0.20  # 20% spread threshold
MAX_GAP_FROM_MID = 0.10  # 10% gap from mid to edge

# Skip if spread > 20%
if spread > MAX_SPREAD:
    skip market

# Skip if gap from mid to best bid/ask > 10%
if bid_gap > MAX_GAP_FROM_MID or ask_gap > MAX_GAP_FROM_MID:
    skip market
```

### Slippage Modeling
Also implemented realistic slippage calculation in `execution/order_tracker.py`:
- Walk the orderbook from best price inward
- Calculate actual fill price based on available liquidity
- Apply `PAPER_SLIPPAGE_TOLERANCE` (5%) to reject unrealistic fills

### Configuration
| Parameter | Value | Purpose |
|-----------|-------|---------|
| `MAX_SPREAD` | 20% | Skip markets where spread > 20% |
| `MAX_GAP_FROM_MID` | 10% | Skip if gap from mid to edge > 10% |
| `PAPER_SLIPPAGE_TOLERANCE` | 5% | Max acceptable slippage |

## Recent Improvements Made
- **CRITICAL FIX**: Removed DummyModel entirely - bot fails fast if model is missing or invalid
- **CRITICAL FIX**: Implemented realistic slippage modeling with full orderbook walk
- **CRITICAL FIX**: Added liquidity filters (spread > 20%, gap from mid > 10%) to skip illiquid markets
- **CRITICAL FIX**: Increased virtual balance from $100 to $1000 for better trade execution
- Fixed signal generation logic to properly handle edge cases at threshold boundaries
- Improved sentiment queue error handling in strategy execution
- Enhanced risk management parameters (take profit at 20%, stop loss at -15%)
- Added detailed logging for trade execution blocking reasons
- Fixed test compatibility issues with mock objects and queue implementations
- **CRITICAL FIX**: Fixed model training with class balancing (ROC-AUC improved from 0.52 to 0.93)
- **CRITICAL FIX**: Fixed feature order mismatch between training and inference
- Added volume-based features (volume_ratio_30, volume_momentum_5, volume_volatility_5, volume_imbalance_30, dollar_volume_momentum_5)
- Optimized lookback periods through testing: (5,5,10,50,5) performed best for combined optimization
- Replaced VADER with FinBERT (ProsusAI/finbert) for better financial sentiment analysis
- Installed sentencepiece dependency for FinBERT tokenizer compatibility
- **CRITICAL FIX**: Fixed training/evaluation misalignment (slippage target → directional target)
- **CRITICAL FIX**: Changed edge calculation from pred-mid to |pred-0.5| for directional model
- **CRITICAL FIX**: Changed signal logic from edge threshold to prediction threshold (vs 0.5)
- **RESULT**: Correlation improved from -0.02 to +0.18, win rate from 50% to 58-63%

## Key Implementation Insights (From Analysis)
1. **Signal Logic**: In `models/inference.py`, ensure edge comparisons use `>=` and `<=` for signal generation to avoid missing borderline cases
2. **Parameter Tuning**: The `MIN_SIGNAL_EDGE` parameter in `core.config` significantly affects trade frequency and quality - optimized to 0.30 for high-conviction trading
3. **Risk Management**: The `risk_guard_loop` in `strategy/isotonic_edge.py` provides essential protections including take profit, stop loss, and stale signal detection
4. **Execution Quality**: Trades have a 60-second cooldown per token to prevent excessive trading (`last_order_time` mechanism)
5. **Model Hot-reloading**: The strategy supports automatic model retraining via callback from `OrderManager`
6. **Sentiment Analysis**: Uses FinBERT (ProsusAI/finbert) with VADER fallback for financial sentiment analysis from crypto news feeds
7. **Feature Order**: Critical to maintain consistent feature ordering between training (`train_model.py`) and inference (`models/inference.py`)
8. **Model Training Target**: Must align with evaluation - use directional target (future_mid > current_mid), not slippage
9. **Edge Calculation**: For directional model, edge = |pred - 0.5| (distance from random), not pred - market_price
10. **Signal Logic**: Use pred >= 0.5 + threshold for BUY_YES, pred <= 0.5 - threshold for BUY_NO
11. **No DummyModel**: Bot fails fast if model is missing or invalid - no fallback to random model
12. **Slippage Modeling**: Paper trading now uses realistic orderbook walk to calculate actual fill prices
13. **Liquidity Filters**: Skip illiquid markets (spread > 20%, gap from mid to best bid/ask > 10%) to avoid rejected trades
14. **Virtual Balance**: $1000 balance with 2% kelly ensures trades execute across all price points ($0.25-$0.95)
15. **Sentiment Integration**: Hybrid approach - sentiment as model feature (Option A) + boost weight (Option B) to compensate for limited variance in training data
16. **SENTIMENT_ONLY Regime**: New regime allows signals in flat markets when sentiment boost pushes probability beyond 80%/20% threshold
17. **Signal Independence**: Signal (BUY_YES/BUY_NO) is independent of token type (YES/NO) - it's based on model prediction of YES winning or losing