import requests
import json
import logging
import time
from data.database import get_connection, init_db

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GRAPHQL_URL = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/0.0.1/gn"

def harvest_historical_executions(target_records=5000, token_ids=None):
    """
    Pulls recent exact matches from Polymarket's Polygon Smart Contracts (via Goldsky)
    and dumps them directly into the SQLite temporal execution table.
    
    If token_ids is provided, it attempts to prioritize or filter for those assets.
    """

    # Ensure tables exist
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    
    # If no token_ids, we fall back to global scan
    tokens_to_scan = token_ids if token_ids else [None]
    records_saved = 0
    
    logger.info(f"Connecting to Goldsky Orderbook Subgraph (Target: {target_records} records)...")
    
    for t_id in tokens_to_scan:
        if records_saved >= target_records: break
        
        skip = 0
        chunk_size = 1000
        token_records = 0
        limit_per_token = target_records // len(tokens_to_scan) if token_ids else target_records

        logger.info(f"Harvesting for token: {t_id if t_id else 'GLOBAL'} (Limit: {limit_per_token})")
        
        while token_records < limit_per_token:
            where_clause = ""
            if t_id:
                # Optimized single-token filter
                where_clause = f'where: {{ takerAssetID: "{t_id}" }}'

            query = f"""
            query {{
              ordersMatchedEvents(first: {chunk_size}, skip: {skip}, orderBy: timestamp, orderDirection: desc, {where_clause}) {{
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
                    break
                    
                batch_count = 0
                for event in events:
                    event_id = event['id']
                    maker_asset = event['makerAssetID']
                    taker_asset = event['takerAssetID']
                    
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
                            actual_token_id = taker_asset
                        else:
                            usdc_amt = taker_amt
                            share_amt = maker_amt
                            actual_token_id = maker_asset
                            
                        execution_price = usdc_amt / share_amt
                        timestamp = float(event['timestamp'])
                        
                        if 0.001 <= execution_price <= 0.999:
                            cursor.execute('''
                                INSERT OR IGNORE INTO subgraph_executions 
                                (id, timestamp, token_id, execution_price, size_usdc, size_shares)
                                VALUES (?, ?, ?, ?, ?, ?)
                            ''', (event_id, timestamp, actual_token_id, execution_price, usdc_amt, share_amt))
                            
                            if cursor.rowcount > 0:
                                batch_count += 1
                                records_saved += 1
                                token_records += 1
                                
                    except Exception:
                        pass
                    
                    if records_saved >= target_records or token_records >= limit_per_token:
                        break
                        
                conn.commit()
                if batch_count > 0:
                    logger.info(f"Appended {batch_count} records for {t_id if t_id else 'GLOBAL'}. Total: {records_saved}")
                
                if len(events) < chunk_size: break
                skip += chunk_size
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Failed extracting subgraph chunk for {t_id}: {e}")
                break

            
    conn.close()
    logger.info(f"Finished Subgraph execution harvest. Total new labels stored: {records_saved}")

def harvest_settlements(limit=100):
    """
    Fetches closed markets from Gamma API to record their final settlement prices.
    """
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    
    logger.info(f"Fetching {limit} closed markets from Gamma API for settlements...")
    try:
        res = requests.get(f"https://gamma-api.polymarket.com/markets?closed=true&limit={limit}", timeout=15)
        res.raise_for_status()
        markets = res.json()
        
        saved = 0
        for m in markets:
            cond_id = m.get("conditionId")
            if not cond_id: continue
            
            closed_time_str = m.get("closedTime")
            if not closed_time_str: continue
            
            try:
                # Handle various ISO formats
                from dateutil import parser
                dt = parser.parse(closed_time_str)
                timestamp = dt.timestamp()
                
                # In binary markets, outcomePrices are [YES_PRICE, NO_PRICE]
                prices_str = m.get("outcomePrices", "[]")
                prices = json.loads(prices_str)
                
                # We record the settlement per condition
                # If YES won, outcome_price=1.0. If NO won, outcome_price=0.0.
                # Actually, the 'settlements' table we created stores outcome_price.
                # In our OrderTracker, we payout YES if outcome_price=1.0.
                
                if len(prices) >= 2:
                    yes_win_price = float(prices[0])
                    # We normalize to 1.0 or 0.0 for deterministic benching
                    final_outcome = 1.0 if yes_win_price > 0.5 else 0.0
                    
                    cursor.execute('''
                        INSERT OR IGNORE INTO settlements (condition_id, timestamp, outcome_price)
                        VALUES (?, ?, ?)
                    ''', (cond_id, timestamp, final_outcome))
                    
                    if cursor.rowcount > 0:
                        saved += 1
            except Exception as e:
                logger.warning(f"Failed to parse settlement for {cond_id}: {e}")
                
        conn.commit()
        logger.info(f"Stored {saved} new settlement outcomes.")
    except Exception as e:
        logger.error(f"Failed to harvest settlements: {e}")
    finally:
        conn.close()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "settlements":
        harvest_settlements(200)
    else:
        harvest_historical_executions(5000)
