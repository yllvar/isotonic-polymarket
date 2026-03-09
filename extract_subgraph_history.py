import requests
import json
import logging
import csv
import time
import os
from datetime import datetime
import pandas as pd
import numpy as np

# Setup basic logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

GRAPHQL_URL = "https://api.goldsky.com/api/public/project_cl6mb8i9h0003e201j6li0diw/subgraphs/orderbook-subgraph/0.0.1/gn"

def fetch_historical_subgraph_data(target_records=10000, max_skips=50):
    """
    Paginate through the Polymarket Subgraph to extract robust historical 
    trade prices (calculated from exact USDC matches).
    """
    records = []
    skip = 0
    chunk_size = 1000
    
    # We query by timestamp descending to get the most recent data
    
    while len(records) < target_records and skip <= (max_skips * chunk_size):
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
        
        logger.info(f"Fetching chunk {skip} to {skip + chunk_size}...")
        try:
            response = requests.post(GRAPHQL_URL, json={"query": query}, headers={"Content-Type": "application/json"})
            response.raise_for_status()
            
            data = response.json()
            if "errors" in data:
                logger.error(f"GraphQL Error: {data['errors']}")
                break
                
            events = data.get("data", {}).get("ordersMatchedEvents", [])
            if not events:
                logger.info("No more events found.")
                break
                
            for event in events:
                # One of the assets will be USDC (Asset ID '0')
                # The other will be the conditional token (Yes/No share)
                maker_asset = event['makerAssetID']
                taker_asset = event['takerAssetID']
                
                # Default edge cases
                if maker_asset != "0" and taker_asset != "0":
                    continue # Not traded against USDC
                if maker_asset == "0" and taker_asset == "0":
                    continue
                    
                is_maker_usdc = (maker_asset == "0")
                
                try:
                    maker_amt = float(event['makerAmountFilled'])
                    taker_amt = float(event['takerAmountFilled'])
                    
                    if maker_amt <= 0 or taker_amt <= 0:
                        continue
                        
                    if is_maker_usdc:
                        usdc_amt = maker_amt
                        share_amt = taker_amt
                        token_id = taker_asset
                    else:
                        usdc_amt = taker_amt
                        share_amt = maker_amt
                        token_id = maker_asset
                        
                    # Calculate implied price execution (both tokens have 6 decimals, so absolute division is fine)
                    price = usdc_amt / share_amt
                    
                    # Sanity check for valid probabilities
                    if 0.001 <= price <= 0.999:
                        records.append({
                            "timestamp": int(event['timestamp']),
                            "token_id": token_id,
                            "mid": price # Using exact filled price as proxy for 'mid' price
                        })
                except Exception as e:
                    pass
                
                if len(records) >= target_records:
                    break
                    
            skip += chunk_size
            time.sleep(0.5) # Rate limit protection
            
        except Exception as e:
            logger.error(f"Failed during pagination: {e}")
            break

    logger.info(f"Successfully processed {len(records)} valid historical price executions.")
    return records

def build_training_dataset(records, output_file="logs/subgraph_history.csv"):
    if not records:
        logger.warning("No records to save.")
        return
        
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df = pd.DataFrame(records)
    
    # Sort chronologically
    df.sort_values(by=["token_id", "timestamp"], inplace=True)
    
    # We need to simulate the 'spread' and 'sentiment' columns for the existing ML feature pipeline.
    # We'll assign a dynamic proxy spread (e.g. 2-5%) and add some randomized semantic noise for sentiment
    # until we hook up a historical NLP news archive.
    
    np.random.seed(42)
    # Estimate a realistic spread based on price
    df['spread'] = np.clip(df['mid'] * 0.05, 0.005, 0.05)
    df['sentiment'] = np.random.normal(0, 0.1, len(df))
    
    # Reorder columns to match live collector expectations
    df = df[['timestamp', 'token_id', 'mid', 'spread', 'sentiment']]
    
    df.to_csv(output_file, index=False)
    logger.info(f"Saved dense training dataset to {output_file}")
    
    # Quick Summary Statistics
    logger.info("\n--- Subgraph Data Summary ---")
    logger.info(f"Total Rows: {len(df)}")
    logger.info(f"Unique Tokens: {df['token_id'].nunique()}")
    logger.info(f"Average Price Executed: {df['mid'].mean():.4f}")
    
if __name__ == "__main__":
    records = fetch_historical_subgraph_data(target_records=10000)
    build_training_dataset(records)
