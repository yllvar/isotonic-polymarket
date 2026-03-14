import os
import logging
from dotenv import load_dotenv

load_dotenv()

POLY_REST_API = "https://clob.polymarket.com"
POLY_WS_API = "wss://ws-subscriptions-clob.polymarket.com/ws/market"

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
PAPER_TRADE = os.getenv("PAPER_TRADE", "True").lower() in ("true", "1", "yes", "t")
WALLET_ADDRESS = os.getenv("WALLET_ADDRESS", "")
PRIVATE_KEY = os.getenv("PRIVATE_KEY", "")
MODEL_PATH = os.getenv("MODEL_PATH", "")
MAX_KELLY_FRACTION = float(os.getenv("MAX_KELLY_FRACTION", "0.005"))  # 0.5% Kelly - conservative to limit damage
MIN_SIGNAL_EDGE = float(os.getenv("MIN_SIGNAL_EDGE", "0.15")) # 15% / 1500 bps from 0.5 (stricter)
MAX_COLLATERAL_RATIO = float(os.getenv("MAX_COLLATERAL_RATIO", "0.70")) # 70% cap - aggressive
MIN_MARKET_PRICE = float(os.getenv("MIN_MARKET_PRICE", "0.10")) # Skip markets < 10 cents
MAX_EDGE_BPS = float(os.getenv("MAX_EDGE_BPS", "5000"))  # 50% = 5000 bps hard cap on edge signals
MAX_POSITION_SHARES = float(os.getenv("MAX_POSITION_SHARES", "50"))  # Max shares per token
MIN_POSITION_VALUE = float(os.getenv("MIN_POSITION_VALUE", "2.0"))     # Clean positions worth < $2.00
MIN_LIQUIDITY = float(os.getenv("MIN_LIQUIDITY", "10000"))            # Minimum $10k liquidity
MIN_DAYS_TO_SETTLEMENT = int(os.getenv("MIN_DAYS_TO_SETTLEMENT", "7")) # Min days until settlement

# Stricter Risk Filters (Three-Layer Protection)
MIN_VOLATILITY = float(os.getenv("MIN_VOLATILITY", "0.001"))
MIN_MOMENTUM_5 = float(os.getenv("MIN_MOMENTUM_5", "0.02"))
MIN_MOMENTUM_20 = float(os.getenv("MIN_MOMENTUM_20", "0.03"))
MIN_EDGE_BPS_FILTER = float(os.getenv("MIN_EDGE_BPS_FILTER", "1500")) # 1500 bps

# Slippage Model (Paper Trading)
PAPER_SLIPPAGE_TOLERANCE = float(os.getenv("PAPER_SLIPPAGE_TOLERANCE", "0.05"))  # Allow fills up to 5% worse than limit

# Mean Reversion Parameters (for flat market regime)
MIN_MEAN_REVERT = float(os.getenv("MIN_MEAN_REVERT", "0.02"))  # 2% away from mean
MEAN_REVERT_EDGE_MULT = float(os.getenv("MEAN_REVERT_EDGE_MULT", "0.3"))  # Edge multiplier
USE_MEAN_REVERT_IN_FLAT = os.getenv("USE_MEAN_REVERT_IN_FLAT", "True").lower() in ("true", "1", "yes", "t")
POLY_API_KEY = os.getenv("POLY_API_KEY", "")
POLY_API_SECRET = os.getenv("POLY_API_SECRET", "")
POLY_API_PASSPHRASE = os.getenv("POLY_API_PASSPHRASE", "")

def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
