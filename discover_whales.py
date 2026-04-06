"""
Whale Wallet Discovery Script

Discovers whale wallets using three methods:
1. Polymarket Subgraph - find large traders via GraphQL
2. Local Database - analyze polymarket.db for historical whale activity  
3. Polygonscan API - find large wallet addresses on Polygon

Usage:
    python discover_whales.py
"""

import asyncio
import logging
import os
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import requests

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s'
)
logger = logging.getLogger("discover_whales")

POLYGON_CHAIN_ID = 137
INFURA_POLYGON_RPC = os.getenv(
    "INFURA_POLYGON_RPC",
    "https://polygon-mainnet.infura.io/v3/823a7aa01b464a208f37a8e3001ade1e"
)
POLYGONSCAN_API_KEY = os.getenv("POLYGONSCAN_API_KEY", "")


@dataclass
class WhaleWallet:
    address: str
    total_volume: float
    trade_count: int
    source: str
    last_active: float = 0


class PolymarketSubgraph:
    """Query Polymarket subgraph for large traders."""

    SUBGRAPH_URL = "https://api.thegraph.com/subgraphs/name/prod-matic-02/matic-markets"

    @classmethod
    async def find_large_traders(cls, min_volume: float = 10000) -> List[WhaleWallet]:
        """Find large traders via Polymarket subgraph."""
        logger.info("=" * 60)
        logger.info("METHOD 1: Polymarket Subgraph")
        logger.info("=" * 60)

        whales = []

        query = """
        {
            fpmmTrades(first: 1000, orderBy: timestamp, orderDirection: desc) {
                id
                account
                amount
                timestamp
                collateralAmount
                fpmm {
                    id
                    question
                }
            }
        }
        """

        try:
            resp = requests.post(
                cls.SUBGRAPH_URL,
                json={"query": query},
                timeout=30
            )

            if resp.status_code == 200:
                data = resp.json()
                trades = data.get("data", {}).get("fpmmTrades", [])

                wallet_volumes = defaultdict(lambda: {"volume": 0, "count": 0, "last_time": 0})

                for trade in trades:
                    wallet = trade.get("account", "")
                    amount = float(trade.get("collateralAmount", 0) or 0)

                    if wallet and amount > 0:
                        wallet_volumes[wallet]["volume"] += amount
                        wallet_volumes[wallet]["count"] += 1
                        wallet_volumes[wallet]["last_time"] = max(
                            wallet_volumes[wallet]["last_time"],
                            float(trade.get("timestamp", 0))
                        )

                for wallet, stats in sorted(
                    wallet_volumes.items(),
                    key=lambda x: -x[1]["volume"]
                ):
                    if stats["volume"] >= min_volume:
                        whales.append(WhaleWallet(
                            address=wallet,
                            total_volume=stats["volume"],
                            trade_count=stats["count"],
                            source="subgraph",
                            last_active=stats["last_time"]
                        ))

                logger.info(f"Found {len(whales)} large traders from subgraph")
                for w in whales[:10]:
                    logger.info(f"  {w.address[:20]}... | ${w.total_volume/1e6:.2f}M | {w.trade_count} trades")

            else:
                logger.warning(f"Subgraph returned status {resp.status_code}")

        except Exception as e:
            logger.error(f"Subgraph error: {e}")

        return whales


class LocalDatabaseAnalyzer:
    """Analyze local polymarket.db for whale activity."""

    @classmethod
    def find_whales(cls, db_path: str = "data_lake/polymarket.db", min_volume: float = 50000) -> List[WhaleWallet]:
        """Find whale wallets in local database."""
        logger.info("")
        logger.info("=" * 60)
        logger.info("METHOD 2: Local Database (polymarket.db)")
        logger.info("=" * 60)

        whales = []

        if not os.path.exists(db_path):
            logger.warning(f"Database not found: {db_path}")
            return whales

        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [r[0] for r in cursor.fetchall()]
            logger.info(f"Tables in database: {tables}")

            if "subgraph_executions" in tables:
                cursor.execute("""
                    SELECT COUNT(*) FROM subgraph_executions
                """)
                count = cursor.fetchone()[0]
                logger.info(f"subgraph_executions has {count:,} rows")

                cursor.execute("""
                    SELECT token_id, SUM(size_usdc), COUNT(*), MAX(timestamp)
                    FROM subgraph_executions
                    GROUP BY token_id
                    ORDER BY SUM(size_usdc) DESC
                    LIMIT 20
                """)
                top_tokens = cursor.fetchall()
                logger.info(f"\nTop 20 tokens by volume:")
                for row in top_tokens:
                    logger.info(f"  {row[0][:30]}... | ${row[1]/1e6:.2f}M | {row[2]} trades")

                # Get top 10 largest individual trades
                cursor.execute("""
                    SELECT token_id, size_usdc, size_shares, timestamp
                    FROM subgraph_executions
                    ORDER BY size_usdc DESC
                    LIMIT 20
                """)
                large_trades = cursor.fetchall()
                logger.info(f"\nTop 20 largest individual trades:")
                for row in large_trades:
                    logger.info(f"  ${row[1]/1e6:.2f}M | {row[2]:.0f} shares | {row[0][:20]}...")

            conn.close()

        except Exception as e:
            logger.error(f"Database error: {e}")

        return whales


class PolygonscanAnalyzer:
    """Use Polygonscan API to find large wallets."""

    POLYGONSCAN_BASE = "https://api.polygonscan.com/api"

    @classmethod
    def get_top_holders(cls, contract_address: str, max_results: int = 20) -> List[WhaleWallet]:
        """Get top token holders from Polygonscan."""
        logger.info("")
        logger.info("=" * 60)
        logger.info(f"METHOD 3: Polygonscan API - Top Holders")
        logger.info(f"Contract: {contract_address[:30]}...")
        logger.info("=" * 60)

        whales = []

        if not POLYGONSCAN_API_KEY:
            logger.info("POLYGONSCAN_API_KEY not set")
            logger.info("Get free API key at: https://polygonscan.com/apis")
            return whales

        try:
            resp = requests.get(
                cls.POLYGONSCAN_BASE,
                params={
                    "module": "token",
                    "action": "tokenholderlist",
                    "contractaddress": contract_address,
                    "page": 1,
                    "offset": max_results,
                    "apikey": POLYGONSCAN_API_KEY
                },
                timeout=10
            )

            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "1":
                    holders = data.get("result", [])
                    for h in holders:
                        whales.append(WhaleWallet(
                            address=h.get("TokenHolderAddress", ""),
                            total_volume=float(h.get("TokenHolderQuantity", 0)),
                            trade_count=1,
                            source="polygonscan"
                        ))
                    logger.info(f"Found {len(whales)} token holders")
                    for w in whales[:10]:
                        logger.info(f"  {w.address[:20]}... | {w.total_volume:.2f} tokens")
                else:
                    logger.warning(f"Polygonscan error: {data.get('message', 'Unknown')}")

        except Exception as e:
            logger.error(f"Polygonscan error: {e}")

        return whales

    @classmethod
    def get_top_transactions(cls, address: str, max_results: int = 100) -> List[WhaleWallet]:
        """Get top transactions for an address."""
        logger.info("")
        logger.info("=" * 60)
        logger.info(f"METHOD 3b: Polygonscan - Top TXs for {address[:20]}...")
        logger.info("=" * 60)

        whales = []

        if not POLYGONSCAN_API_KEY:
            logger.info("POLYGONSCAN_API_KEY not set")
            return whales

        try:
            resp = requests.get(
                cls.POLYGONSCAN_BASE,
                params={
                    "module": "account",
                    "action": "txlist",
                    "address": address,
                    "startblock": 0,
                    "endblock": 99999999,
                    "sort": "desc",
                    "page": 1,
                    "offset": max_results,
                    "apikey": POLYGONSCAN_API_KEY
                },
                timeout=10
            )

            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "1":
                    txs = data.get("result", [])
                    total_vol = sum(int(tx.get("value", 0)) for tx in txs[:20])
                    whales.append(WhaleWallet(
                        address=address,
                        total_volume=total_vol,
                        trade_count=len(txs),
                        source="polygonscan_tx"
                    ))
                    logger.info(f"Found {len(txs)} transactions, total: ${total_vol/1e6:.2f}M")

        except Exception as e:
            logger.error(f"Polygonscan error: {e}")

        return whales


async def discover_whales_main():
    """Main whale discovery process."""
    logger.info("WHALE WALLET DISCOVERY")
    logger.info("=" * 60)

    all_whales = []

    # Method 1: Try subgraph
    try:
        whales_subgraph = await PolymarketSubgraph.find_large_traders(min_volume=10000)
        all_whales.extend(whales_subgraph)
    except Exception as e:
        logger.error(f"Subgraph method failed: {e}")

    # Method 2: Local database
    try:
        whales_db = LocalDatabaseAnalyzer.find_whales()
        all_whales.extend(whales_db)
    except Exception as e:
        logger.error(f"Database method failed: {e}")

    # Method 3: Polygonscan (if API key available)
    if POLYGONSCAN_API_KEY:
        # Try to get top USDC holders
        USDC_CONTRACT = "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
        whales_usdc = PolygonscanAnalyzer.get_top_holders(USDC_CONTRACT, max_results=50)
        all_whales.extend(whales_usdc)
    else:
        logger.info("\n" + "=" * 60)
        logger.info("POLYGONSCAN_API_KEY not set")
        logger.info("To enable Polygonscan whale discovery:")
        logger.info("1. Get free API key at https://polygonscan.com/apis")
        logger.info("2. Set: export POLYGONSCAN_API_KEY=your_key")
        logger.info("=" * 60)

    # Deduplicate
    unique_wallets = {}
    for w in all_whales:
        key = w.address.lower()
        if key not in unique_wallets or w.total_volume > unique_wallets[key].total_volume:
            unique_wallets[key] = w

    final_whales = sorted(
        unique_wallets.values(),
        key=lambda x: -x.total_volume
    )[:20]

    # Output results
    logger.info("\n" + "=" * 60)
    logger.info("TOP 20 WHALE WALLETS DISCOVERED")
    logger.info("=" * 60)

    for i, w in enumerate(final_whales, 1):
        logger.info(f"{i:2}. {w.address}")
        logger.info(f"     Volume: ${w.total_volume/1e6:.2f}M | Trades: {w.trade_count} | Source: {w.source}")

    if final_whales:
        whale_addresses = ",".join([w.address for w in final_whales[:10]])
        logger.info("\n" + "=" * 60)
        logger.info("ENV VAR FOR RAILWAY:")
        logger.info("=" * 60)
        logger.info(f"WHALE_WALLETS={whale_addresses}")

        with open(".whale_wallets.txt", "w") as f:
            f.write(whale_addresses)
        logger.info(f"\nSaved to .whale_wallets.txt")

        logger.info("\n" + "=" * 60)
        logger.info("NEXT STEPS:")
        logger.info("=" * 60)
        logger.info("1. Review whale addresses above")
        logger.info("2. Set: railway variables set WHALE_WALLETS=<addresses>")
        logger.info("3. Redeploy: railway redeploy")

    return final_whales


if __name__ == "__main__":
    asyncio.run(discover_whales_main())