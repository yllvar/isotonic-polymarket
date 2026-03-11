import logging
from main import select_dynamic_markets
from subgraph_to_sqlite import harvest_historical_executions
from core.config import setup_logging

def run_targeted_backfill(target_per_token=5000):
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # 1. Get the current active tokens (Dynamic 10)
    markets_meta = select_dynamic_markets()
    if not markets_meta:
        logger.error("No active markets found to backfill.")
        return
        
    token_ids = [m["token_id"] for m in markets_meta]
    logger.info(f"Starting targeted backfill for tokens: {token_ids}")
    
    # 2. Trigger backfill for these specific tokens
    # We set a large target_records but it will stop when pagination is exhausted 
    # or it hits the limit for these specific IDs.
    harvest_historical_executions(target_records=target_per_token * len(token_ids), token_ids=token_ids)
    
    logger.info("Targeted backfill completed.")

if __name__ == "__main__":
    # Perform a deep backfill of 10k records per active token
    run_targeted_backfill(target_per_token=10000)
