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
MAX_KELLY_FRACTION = float(os.getenv("MAX_KELLY_FRACTION", "0.02"))  # 2% Kelly
MIN_SIGNAL_EDGE = float(os.getenv("MIN_SIGNAL_EDGE", "0.08")) # 8% / 800 bps from 0.5 (optimized)
MAX_COLLATERAL_RATIO = float(os.getenv("MAX_COLLATERAL_RATIO", "0.70")) # 70% cap - aggressive
MIN_MARKET_PRICE = float(os.getenv("MIN_MARKET_PRICE", "0.10")) # Skip markets < 10 cents
MAX_EDGE_BPS = float(os.getenv("MAX_EDGE_BPS", "5000"))  # 50% = 5000 bps hard cap on edge signals
MAX_POSITION_SHARES = float(os.getenv("MAX_POSITION_SHARES", "50"))  # Max shares per token
MIN_POSITION_VALUE = float(os.getenv("MIN_POSITION_VALUE", "2.0"))     # Clean positions worth < $2.00
MIN_LIQUIDITY = float(os.getenv("MIN_LIQUIDITY", "10000"))            # Minimum $10k liquidity
MIN_DAYS_TO_SETTLEMENT = int(os.getenv("MIN_DAYS_TO_SETTLEMENT", "7")) # Min days until settlement
POLY_API_KEY = os.getenv("POLY_API_KEY", "")
POLY_API_SECRET = os.getenv("POLY_API_SECRET", "")
POLY_API_PASSPHRASE = os.getenv("POLY_API_PASSPHRASE", "")

def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
