# Polymarket Isotonic Edge Trading Bot 🤖💹

A production-grade Python algorithmic trading bot that leverages the Polymarket CLOB API, natural language processing (FinBERT/VADER), and Isotonic Regression calibrated Gradient Boosting (`CalibratedClassifierCV`) to securely identify and execute statistical edge probabilities on prediction markets.

## Features

- **Asynchronous Execution**: Connects to the primary Polymarket Orderbook WebSockets scaling across high-volume active markets concurrently.
- **NLP Sentiment Engine**: Spins up a discrete multiprocess worker subscribing to live Crypto News RSS feeds, utilizing `vaderSentiment` to measure dynamic global NLP impacts on token probability.
- **Walk-Forward Paper Trading**: Simulates a live continuous L2 exchange tracking mock partial fills, walking depth curves for specific slip margins, and tracking localized virtual PnL portfolios.
- **Microstructure Fee Simulation**: Perfectly calculates the official Polymarket deterministic Maker/Taker Fee parameters (handling `feeRate` modifications between Crypto vs Sports markets uniquely) prior to fill recognition.
- **Historical Subgraph ML Training**: Leverages the official Polymarket GraphQL Goldsky indexers to seamlessly query historical on-chain `ordersMatchedEvents`, generating dense, real-world execution-price time series data for calibrating edge thresholds.

## Architecture & Data Flow

### 1. The Strategy (`IsotonicEdgeStrategy`)
Uses feature engineering algorithms (Mid/Spread momentum, z-scores, RSI) and streams real-time updates through an Isotonic-calibrated ensemble model. It generates directional output predictions specifying optimal Kelly-criterion trade sizing based on execution probability.

### 2. Walk-Forward Simulator (`OrderTracker`)
Rather than burning real USDC during testing, the `main.py` entrypoint defaults to `PAPER_TRADE=True`. The `OrderTracker` locally stores Limit Orders against L2 data streams. If the spread crosses the defined limit boundary (subject to localized fee mathematics), a successful simulated "fill" is continuously appended to `logs/paper_trades.csv`.

### 3. Model Calibration (`train_model.py`)
Predicting binary prediction markets isn't about identifying absolute direction—it requires highly calibrated threshold probabilities (e.g. `Our Prob: 0.65` vs `Market Prob: 0.55` -> +10% Edge).
- To train this realistically, execute `python extract_subgraph_history.py` which paginates through on-chain events via GraphQL to extract 10,000 exact historical match prices.
- Next, execute `python train_model.py` to lock onto the resultant CSV file (`logs/subgraph_history.csv`) and output the live calibrated ML weights to `live_model.pkl`.

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract 10,000 records of real Polymarket historical on-chain execution prices
python extract_subgraph_history.py

# 3. Train the Calibration parameters onto live_model.pkl
python train_model.py

# 4. Initiate the live real-time trading WebSocket event loop (Walk-Forward Paper Execution)
python main.py
```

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

## Environment Details
A `.env` file should be located in the root directory overriding behavior functionality:
```env
MODEL_PATH=live_model.pkl
PAPER_TRADE=True
WALLET_ADDRESS=0x...
PRIVATE_KEY=...
```
