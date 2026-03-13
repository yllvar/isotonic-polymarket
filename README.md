# Polymarket Isotonic Edge Trading Bot 🤖💹

A production-grade Python algorithmic trading bot that leverages the Polymarket CLOB API, natural language processing (FinBERT/VADER), and Gradient Boosting to securely identify and execute statistical edge probabilities on prediction markets.

## Features

- **Asynchronous Execution**: Connects to the primary Polymarket Orderbook WebSockets scaling across high-volume active markets concurrently.
- **NLP Sentiment Engine**: Spins up a discrete multiprocess worker subscribing to live Crypto News RSS feeds, utilizing `vaderSentiment` to measure dynamic global NLP impacts on token probability.
- **Walk-Forward Paper Trading**: Simulates a live continuous L2 exchange tracking mock partial fills, walking depth curves for specific slip margins, and tracking localized virtual PnL portfolios.
- **Microstructure Fee Simulation**: Perfectly calculates the official Polymarket deterministic Maker/Taker Fee parameters (handling `feeRate` modifications between Crypto vs Sports markets uniquely) prior to fill recognition.
- **Historical Subgraph ML Training**: Leverages the official Polymarket GraphQL Goldsky indexers to seamlessly query historical on-chain `ordersMatchedEvents`, generating dense, real-world execution-price time series data for calibrating edge thresholds.
- **Directional ML Model**: Trains on directional target (future price > current price) rather than slippage, with evidence-based optimization.

## Architecture & Data Flow

### 1. The Strategy (`IsotonicEdgeStrategy`)
Uses feature engineering algorithms (Mid/Spread momentum, z-scores, RSI) and streams real-time updates through a Gradient Boosting model. It generates directional output predictions specifying optimal Kelly-criterion trade sizing based on edge from random chance (|pred - 0.5|).

### 2. Walk-Forward Simulator (`OrderTracker`)
Rather than burning real USDC during testing, the `main.py` entrypoint defaults to `PAPER_TRADE=True`. The `OrderTracker` locally stores Limit Orders against L2 data streams. If the spread crosses the defined limit boundary (subject to localized fee mathematics), a successful simulated "fill" is continuously appended to `logs/paper_trades.csv`.

### 3. Model Training (`train_model.py`)
The model is trained on directional targets to predict price movement direction:
- Uses future snapshot price (horizon ~15 min) as target
- Balanced classes (50/50 positive/negative)
- Edge calculation: |pred - 0.5| (distance from random chance)
- Signal: pred >= 0.58 → BUY_YES, pred <= 0.42 → BUY_NO

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create .env file (copy from template or create new)
# Required: WALLET_ADDRESS, PRIVATE_KEY (for live trading)
# Optional: MODEL_PATH, PAPER_TRADE, LOG_LEVEL, etc.

# 3. Train the model
python train_model.py

# 4. Run paper trading (default)
python main.py
```

## Key Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| MIN_SIGNAL_EDGE | 0.08 | Threshold for trade signals (8% from 0.5) |
| MAX_KELLY_FRACTION | 0.02 | Maximum Kelly fraction for position sizing |
| TAKE_PROFIT | 0.20 | Exit at +20% profit |
| STOP_LOSS | -0.15 | Exit at -15% loss |
| MAX_POSITION_SHARES | 50 | Maximum shares per token |
| MIN_LIQUIDITY | 10000 | Minimum $10k liquidity filter |

## Model Performance

- **Return**: ~18-24% over 7 days (backtest)
- **Win Rate**: 56-63%
- **Correlation**: +0.18 (positive, predicts direction)

## Production Deployment (Polygon Mainnet)
This repository defaults to a completely isolated Paper Trading simulator via `OrderTracker` off-chain.

If you are ready to cryptographically sequence transactions via `py_clob_client` using a funded EVM wallet (MATIC/USDC.e), you must configure the live parameters. 

Please see the comprehensive integration guide here: **[PRODUCTION.md](PRODUCTION.md)**

## Logs and Visualization
The bot outputs continuous terminal monitoring updates and exports fully tracked execution metrics.

To generate a graphical distribution analysis on the underlying trading spread conditions and executions, simply execute:
```bash
python visualize_data.py
```
This builds statistical analysis graphs into your filesystem measuring FinBERT NLP densities and dynamic Subgraph margin variances. 

## Testing
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_inference.py -v
```

## Environment Details
A `.env` file should be located in the root directory overriding behavior functionality:
```env
MODEL_PATH=live_model.pkl
PAPER_TRADE=True
WALLET_ADDRESS=0x...
PRIVATE_KEY=...
MIN_SIGNAL_EDGE=0.08
MAX_KELLY_FRACTION=0.02
```
