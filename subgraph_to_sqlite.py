import requests
import json
import logging
import time
from data.database import get_connection, init_db

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GRAPHQL_URL = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/0.0.1/gn"

def harvest_historical_executions(target_records=5000):
    """
    Pulls recent exact matches from Polymarket's Polygon Smart Contracts (via Goldsky)
    and dumps them directly into the SQLite temporal execution table.
    """
    # Ensure tables exist
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    
    records_saved = 0
    skip = 0
    chunk_size = 1000
    
    logger.info("Connecting to Goldsky Orderbook Subgraph...")
    
    while records_saved < target_records:
        query = f"""
        query {{
          ordersMatchedEvents(first: {chunk_size}, skip: {skip}, orderBy: timestamp, orderDirection: desc) {{
            id
            timestamp
            makerAssetID
            takerAssetID
            makerAmountFilled
            takerAmountFilled
          }}
        }}
        """
        
        try:
            response = requests.post(
                GRAPHQL_URL,
                json={"query": query},
                headers={"Content-Type": "application/json"},
                timeout=15
            )
            response.raise_for_status()
            
            data = response.json()
            events = data.get("data", {}).get("ordersMatchedEvents", [])
            
            if not events:
                logger.info("Subgraph pagination exhausted.")
                break
                
            batch_count = 0
            for event in events:
                event_id = event['id']
                maker_asset = event['makerAssetID']
                taker_asset = event['takerAssetID']
                
                # Filter for purely USDC quoted markets
                if maker_asset != "0" and taker_asset != "0": continue
                if maker_asset == "0" and taker_asset == "0": continue
                
                is_maker_usdc = (maker_asset == "0")
                
                try:
                    maker_amt = float(event['makerAmountFilled'])
                    taker_amt = float(event['takerAmountFilled'])
                    
                    if maker_amt <= 0 or taker_amt <= 0: continue
                    
                    if is_maker_usdc:
                        usdc_amt = maker_amt
                        share_amt = taker_amt
                        token_id = taker_asset
                    else:
                        usdc_amt = taker_amt
                        share_amt = maker_amt
                        token_id = maker_asset
                        
                    # Calculate implied execution exact match price
                    execution_price = usdc_amt / share_amt
                    timestamp = float(event['timestamp']) # GraphQL returns unix seconds string
                    
                    # Sanity boundary checks
                    if 0.001 <= execution_price <= 0.999:
                        # Insert safely ignoring duplicates
                        cursor.execute('''
                            INSERT OR IGNORE INTO subgraph_executions 
                            (id, timestamp, token_id, execution_price, size_usdc, size_shares)
                            VALUES (?, ?, ?, ?, ?, ?)
                        ''', (event_id, timestamp, token_id, execution_price, usdc_amt, share_amt))
                        
                        if cursor.rowcount > 0:
                            batch_count += 1
                            records_saved += 1
                            
                except Exception:
                    pass
                
                if records_saved >= target_records:
                    break
                    
            conn.commit()
            logger.info(f"Appended {batch_count} fresh subgraph labels to SQLite (Total: {records_saved})")
            
            skip += chunk_size
            time.sleep(1) # Be nice to goldsky
            
        except Exception as e:
            logger.error(f"Failed extracting subgraph chunk: {e}")
            break
            
    conn.close()
    logger.info(f"Finished Subgraph execution harvest. Total new labels stored: {records_saved}")

if __name__ == "__main__":
    harvest_historical_executions(5000)
