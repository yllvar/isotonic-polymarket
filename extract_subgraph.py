import requests
import json
import logging
from datetime import datetime

# Setup basic logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# The Orderbook Subgraph endpoint
GRAPHQL_URL = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/0.0.1/gn"

def fetch_historical_trades():
    """
    Submits a GraphQL query to Goldsky to fetch recent order match events.
    """
    # Querying ordersMatchedEvents to get historical trade prices and sizes
    query = """
    query {
      ordersMatchedEvents(first: 5, orderBy: timestamp, orderDirection: desc) {
        id
        timestamp
        makerAssetID
        takerAssetID
        makerAmountFilled
        takerAmountFilled
      }
    }
    """
    
    logger.info("Querying Polymarket Orderbook Subgraph for historical trades...")
    try:
        response = requests.post(
            GRAPHQL_URL,
            json={"query": query},
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()
        
        data = response.json()
        if "errors" in data:
            logger.error(f"GraphQL Error: {data['errors']}")
            return
            
        events = data.get("data", {}).get("ordersMatchedEvents", [])
        logger.info(f"Successfully retrieved {len(events)} historical trade events.")
        
        for event in events:
            ts = datetime.fromtimestamp(int(event['timestamp']))
            logger.info(f"Trade at {ts}: MakerAmtFilled={event['makerAmountFilled']}, TakerAmtFilled={event['takerAmountFilled']} (Assets: Maker {event['makerAssetID'][:8]}..., Taker {event['takerAssetID'][:8]}...)")
            
    except Exception as e:
        logger.error(f"Failed to fetch data from subgraph: {e}")

if __name__ == "__main__":
    fetch_historical_trades()
