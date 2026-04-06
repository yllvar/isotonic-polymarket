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
# High-Conviction Directional Trading ($100 Capital)
# Strategy: Fewer trades, higher confidence, larger positions
MIN_SIGNAL_EDGE = float(os.getenv("MIN_SIGNAL_EDGE", "0.30"))  # 30% threshold (model_prob >= 0.80 triggers BUY_YES)
MAX_KELLY_FRACTION = float(os.getenv("MAX_KELLY_FRACTION", "0.02"))  # 2% per trade (~$2 with $100 capital)
MAX_COLLATERAL_RATIO = float(os.getenv("MAX_COLLATERAL_RATIO", "0.70")) # 70% cap - aggressive
MIN_MARKET_PRICE = float(os.getenv("MIN_MARKET_PRICE", "0.15")) # Skip markets < 15 cents (higher bar)
MAX_EDGE_BPS = float(os.getenv("MAX_EDGE_BPS", "3500"))  # 35% = 3500 bps hard cap
MAX_POSITION_SHARES = float(os.getenv("MAX_POSITION_SHARES", "25"))  # Max shares per token (smaller for $100)
MIN_POSITION_VALUE = float(os.getenv("MIN_POSITION_VALUE", "1.0"))     # Clean positions worth < $1.00
MIN_LIQUIDITY = float(os.getenv("MIN_LIQUIDITY", "50000"))            # Minimum $50k liquidity (higher bar)
MIN_DAYS_TO_SETTLEMENT = int(os.getenv("MIN_DAYS_TO_SETTLEMENT", "14")) # Min 14 days until settlement

# Stricter Risk Filters for High-Conviction Trading
MIN_VOLATILITY = float(os.getenv("MIN_VOLATILITY", "0.005"))
MIN_MOMENTUM_5 = float(os.getenv("MIN_MOMENTUM_5", "0.05"))
MIN_MOMENTUM_20 = float(os.getenv("MIN_MOMENTUM_20", "0.08"))
MIN_EDGE_BPS_FILTER = float(os.getenv("MIN_EDGE_BPS_FILTER", "2000")) # 2000 bps (stricter)

# Slippage Model (Paper Trading)
PAPER_SLIPPAGE_TOLERANCE = float(os.getenv("PAPER_SLIPPAGE_TOLERANCE", "0.03"))  # Stricter: 3% max slippage

# Mean Reversion Parameters (for flat market regime)
MIN_MEAN_REVERT = float(os.getenv("MIN_MEAN_REVERT", "0.02"))  # 2% away from mean
MEAN_REVERT_EDGE_MULT = float(os.getenv("MEAN_REVERT_EDGE_MULT", "0.3"))  # Edge multiplier

# Mean Reversion Z-Score Strategy Parameters
Z_SCORE_THRESHOLD = float(os.getenv("Z_SCORE_THRESHOLD", "2.0"))  # Trade only at |z| > 2
MAX_SPREAD = float(os.getenv("MAX_SPREAD", "0.15"))  # 15% spread threshold
MAX_GAP_FROM_MID = float(os.getenv("MAX_GAP_FROM_MID", "0.10"))  # 10% gap from mid to edge
Z_SCORE_EDGE_MULT = float(os.getenv("Z_SCORE_EDGE_MULT", "500"))  # bps per z-score unit
USE_MEAN_REVERT_IN_FLAT = os.getenv("USE_MEAN_REVERT_IN_FLAT", "True").lower() in ("true", "1", "yes", "t")
POLY_API_KEY = os.getenv("POLY_API_KEY", "")
POLY_API_SECRET = os.getenv("POLY_API_SECRET", "")
POLY_API_PASSPHRASE = os.getenv("POLY_API_PASSPHRASE", "")

# Infura Polygon RPC for on-chain whale tracking
INFURA_POLYGON_RPC = os.getenv("INFURA_POLYGON_RPC", "https://polygon-mainnet.infura.io/v3/")
INFURA_API_KEY = os.getenv("INFURA_API_KEY", "")

def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
