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
MAX_KELLY_FRACTION = float(os.getenv("MAX_KELLY_FRACTION", "0.05"))
MIN_SIGNAL_EDGE = float(os.getenv("MIN_SIGNAL_EDGE", "0.10")) # 10% / 1000 bps
MAX_COLLATERAL_RATIO = float(os.getenv("MAX_COLLATERAL_RATIO", "0.40")) # 40% cap
MAX_EDGE_BPS = float(os.getenv("MAX_EDGE_BPS", "3000"))  # 30% = 3000 bps hard cap on edge signals
MAX_POSITION_SHARES = float(os.getenv("MAX_POSITION_SHARES", "50"))  # Max shares per token
POLY_API_KEY = os.getenv("POLY_API_KEY", "")
POLY_API_SECRET = os.getenv("POLY_API_SECRET", "")
POLY_API_PASSPHRASE = os.getenv("POLY_API_PASSPHRASE", "")

def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
