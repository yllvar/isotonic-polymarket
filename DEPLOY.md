# Production Deployment Checklist: Isotonic Edge

This document outlines the requirements and steps to transition from **Paper Trading** to **Live Execution** on Polymarket (Polygon Mainnet).

## 🛠 Prerequisites

### 1. Account & Wallet Configuration
- [ ] **Dedicated Wallet**: Create a fresh Polygon wallet. Do not use your primary personal wallet.
- [ ] **MATIC for Gas**: Deposit at least 1-5 MATIC into the wallet to cover transaction fees for order placement and position merging.
- [ ] **USDC.e Balance**: Polymarket uses Brides USDC (USDC.e). For the Pilot Phase, deposit **$100 USDC.e**.
- [ ] **Proxy Wallet Approval**: Ensure your wallet has authorized the Polymarket CTF/CLOB contracts. (Usually handled via the Polymarket UI first).

### 2. API Credentials
Obtain your API keys from the [Polymarket Settings](https://polymarket.com/settings/api-keys):
- `POLY_API_KEY`: The API Key.
- `POLY_API_SECRET`: The API Secret.
- `POLY_API_PASSPHRASE`: The Passphrase.
- `WALLET_ADDRESS`: Your 0x... address.
- `PRIVATE_KEY`: Your wallet's private key (store this securely!).

---

## 🚀 Deployment Steps

### Step 1: Update Environment Variables
Modify your `.env` file to enable live trading mode.

```bash
# Core Mode
PAPER_TRADE=False

# API Settings
POLY_API_KEY=your_api_key
POLY_API_SECRET=your_api_secret
POLY_API_PASSPHRASE=your_passphrase
WALLET_ADDRESS=your_address
PRIVATE_KEY=your_private_key

# Strategy Parameters
MIN_SIGNAL_EDGE=500  # 5% hurdle rate for live (conservative)
MAX_KELLY_FRACTION=0.02 # 2% max bet size (reduced for safety)
```

### Step 2: Verify Connectivity
Run the connectivity diagnostic script to ensure you can reach the CLOB and sign transactions.
```bash
python3 tests/test_live_logic.py
```

### Step 3: Launch with Process Monitoring
Use a process manager (like `pm2` or `nohup`) to ensure the bot continues running if your terminal closes.
```bash
# Recommended: PM2
pm2 start main.py --name "isotonic-live" --interpreter venv/bin/python3
```

---

## 🛡 Risk Management & Monitoring

### Pilot Phase ($100 Test)
- **Check Every 1 Hour**: Review `logs/simulation.log` for execution errors.
- **Audit Daily**: Run `python3 audit_inventory.py` to compare your on-chain balance with the bot's internal ledger.
- **Latency Monitoring**: If `ORDER_REJECTED` errors appear frequently due to "Price Moved," consider moving to the Rust Upgrade.

### Emergency Kill-Switch
If you need to stop trading immediately:
1. `pkill -f main.py` or `pm2 stop isotonic-live`
2. Manually cancel all open orders via the Polymarket Web UI.

---

## ⏩ Future Optimization: Rust Upgrade
If Phase 1 confirms high-quality signals but identifies execution bottlenecks:
- [ ] **Rust Signing Sidecar**: Implement the `polymarket-sdk` in Rust to handle Order Signing and Broadcast.
- [ ] **Low-Latency Feature Engine**: Port `features/incremental.py` to Rust using `ndarray` or `polars`.

---
> [!IMPORTANT]
> **Live trading involves significant risk.** Ensure your stop-loss and take-profit logic in `isotonic_edge.py` is tested thoroughly before increasing capital beyond the $100 pilot limit.
