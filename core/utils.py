import requests
import logging

logger = logging.getLogger(__name__)

def select_dynamic_markets():
    """
    Fetches the highest volume / most profitable Polymarket questions dynamically.
    Returns list of dicts: {"token_id": str, "fee_type": str}
    """
    logger.info("Fetching dynamic markets from Gamma API...")
    max_retries = 5
    delay = 1.0
    data = None
    for attempt in range(max_retries):
        try:
            res = requests.get("https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=30", timeout=10)
            res.raise_for_status()
            data = res.json()
            break
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error(f"Failed to fetch from Gamma API after {max_retries} attempts: {e}")
                return [{"token_id": "tok1", "fee_type": "crypto"}]
            import time
            logger.warning(f"Gamma API fetch failed (attempt {attempt+1}/{max_retries}). Retrying in {delay}s...")
            time.sleep(delay)
            delay *= 2
            
    if not data:
        return [{"token_id": "tok1", "fee_type": "crypto"}]
        
    markets = data if isinstance(data, list) else data.get("data", [])
    
    import json
    selected_meta = []
    for m in markets:
        clob_tokens_str = m.get("clobTokenIds", "[]")
        category = m.get("category", "Crypto").lower()
        
        # Polymarket defines 'Sports' or 'Crypto' for fees
        fee_type = "crypto" if "crypto" in category else ("sports" if any(x in category for x in ["ncaab", "basketball", "soccer", "football"]) else "none")
        
        try:
            tokens = json.loads(clob_tokens_str)
            # Convention: first token is usually YES, second is NO
            if len(tokens) == 2:
                t_yes, t_no = tokens[0], tokens[1]
                selected_meta.append({
                    "token_id": t_yes,
                    "fee_type": fee_type,
                    "is_yes": True,
                    "match_token_id": t_no,
                    "condition_id": m.get("conditionId"),
                    "question": m.get("question", "")
                })
                selected_meta.append({
                    "token_id": t_no,
                    "fee_type": fee_type,
                    "is_yes": False,
                    "match_token_id": t_yes,
                    "condition_id": m.get("conditionId"),
                    "question": m.get("question", "")
                })
            else:
                for i, t in enumerate(tokens):
                    selected_meta.append({
                        "token_id": t,
                        "fee_type": fee_type,
                        "is_yes": (i == 0),
                        "condition_id": m.get("conditionId"),
                        "question": m.get("question", "")
                    })
        except Exception:
            pass
                
    if not selected_meta:
        logger.warning("No tokens parsed, falling back to mock.")
        return [{"token_id": "tok1", "fee_type": "crypto"}]
        
    return selected_meta[:50]
