"""
Research Paper Trading Bot

Tests multiple strategies to find what actually works:
1. Event-driven - upcoming scheduled events
2. Sentiment-based - news headline sentiment  
3. ML Model - high confidence predictions only
4. Price spike - our original approach (for comparison)

All trades are paper traded. Results logged for research.
"""

import asyncio
import json
import logging
import os
import signal
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import requests

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("research")

from py_clob_client.client import ClobClient
from core.config import WALLET_ADDRESS, PRIVATE_KEY, PAPER_TRADE
from models.inference import PolymarketModel


@dataclass
class TradeSignal:
    strategy: str
    token_id: str
    question: str
    direction: str
    entry_price: float
    confidence: float
    reason: str
    timestamp: float
    shares: float = 0
    entry_time: float = 0
    exit_price: float = 0
    exit_time: float = 0
    pnl_pct: float = 0
    status: str = "OPEN"  # OPEN, CLOSED, EXPIRED


@dataclass
class StrategyResult:
    strategy: str
    signals_generated: int = 0
    trades_executed: int = 0
    wins: int = 0
    losses: int = 0
    total_pnl: float = 0
    avg_win: float = 0
    avg_loss: float = 0
    largest_win: float = 0
    largest_loss: float = 0


class ResearchDatabase:
    """Log all signals and trades for analysis."""
    
    def __init__(self, db_path: str = "data/research.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.setup_tables()
    
    def setup_tables(self):
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy TEXT,
                token_id TEXT,
                question TEXT,
                direction TEXT,
                entry_price REAL,
                confidence REAL,
                reason TEXT,
                timestamp REAL,
                shares REAL,
                entry_time REAL,
                exit_price REAL,
                exit_time REAL,
                pnl_pct REAL,
                status TEXT
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_stats (
                date TEXT PRIMARY KEY,
                signals_generated INTEGER,
                trades_executed INTEGER,
                wins INTEGER,
                losses INTEGER,
                pnl REAL
            )
        """)
        self.conn.commit()
    
    def log_signal(self, signal: TradeSignal):
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO signals 
            (strategy, token_id, question, direction, entry_price, confidence, reason, timestamp, shares, entry_time, exit_price, exit_time, pnl_pct, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            signal.strategy, signal.token_id, signal.question, signal.direction,
            signal.entry_price, signal.confidence, signal.reason, signal.timestamp,
            signal.shares, signal.entry_time, signal.exit_price, signal.exit_time,
            signal.pnl_pct, signal.status
        ))
        self.conn.commit()
    
    def update_signal(self, signal: TradeSignal):
        cursor = self.conn.cursor()
        cursor.execute("""
            UPDATE signals SET 
            exit_price = ?, exit_time = ?, pnl_pct = ?, status = ?
            WHERE token_id = ? AND status = 'OPEN' AND entry_time = ?
        """, (signal.exit_price, signal.exit_time, signal.pnl_pct, signal.status,
              signal.token_id, signal.entry_time))
        self.conn.commit()
    
    def get_strategy_results(self) -> Dict[str, StrategyResult]:
        cursor = self.conn.cursor()
        results = {}
        
        for strategy in ['event', 'sentiment', 'ml', 'spike']:
            cursor.execute("""
                SELECT status, pnl_pct FROM signals 
                WHERE strategy = ? AND status != 'OPEN'
            """, (strategy,))
            
            rows = cursor.fetchall()
            result = StrategyResult(strategy=strategy)
            
            for status, pnl in rows:
                result.trades_executed += 1
                if status == 'WIN':
                    result.wins += 1
                    result.total_pnl += pnl
                    if pnl > result.largest_win:
                        result.largest_win = pnl
                elif status == 'LOSS':
                    result.losses += 1
                    result.total_pnl += pnl
                    if pnl < result.largest_loss:
                        result.largest_loss = pnl
            
            if result.wins > 0:
                result.avg_win = result.total_pnl / result.wins if result.wins > 0 else 0
            if result.losses > 0:
                result.avg_loss = result.total_pnl / result.losses if result.losses < 0 else 0
            
            results[strategy] = result
        
        return results
    
    def close(self):
        self.conn.close()


class EventDrivenStrategy:
    """Trade before known scheduled events."""
    
    def __init__(self, client: ClobClient):
        self.client = client
    
    async def find_upcoming_events(self, days_ahead: int = 7) -> List[Dict]:
        """Find markets with upcoming end dates."""
        try:
            markets = self.client.get_markets()
            data = markets.get('data', [])
            
            upcoming = []
            now = time.time()
            future_cutoff = now + (days_ahead * 86400)
            
            for m in data:
                end_date = m.get('end_date_iso', '')
                if end_date:
                    try:
                        end_ts = datetime.fromisoformat(end_date.replace('Z', '+00:00')).timestamp()
                        if now < end_ts < future_cutoff:
                            tokens = m.get('tokens', [])
                            if tokens:
                                upcoming.append({
                                    'token_id': tokens[0].get('token_id'),
                                    'question': m.get('question', '')[:100],
                                    'end_date': end_date,
                                    'hours_until': (end_ts - now) / 3600
                                })
                    except Exception:
                        continue
            
            upcoming.sort(key=lambda x: x['hours_until'])
            return upcoming[:10]
            
        except Exception as e:
            logger.error(f"Error finding upcoming events: {e}")
            return []
    
    async def generate_signals(self) -> List[TradeSignal]:
        """Generate signals for upcoming events."""
        signals = []
        
        upcoming = await self.find_upcoming_events(days_ahead=7)
        
        for event in upcoming:
            hours = event['hours_until']
            
            # High conviction: Event in 24-72 hours
            if 24 <= hours <= 72:
                try:
                    result = self.client.get_last_trade_price(event['token_id'])
                    if result:
                        price = float(result.get('price', 0))
                        if 0.1 < price < 0.9:
                            # Higher confidence as event approaches
                            if hours < 48:
                                confidence = 0.75
                            else:
                                confidence = 0.65
                            
                            signal = TradeSignal(
                                strategy='event',
                                token_id=event['token_id'],
                                question=event['question'],
                                direction='BUY',
                                entry_price=price,
                                confidence=confidence,
                                reason=f"Event in {hours:.0f}h - {event['end_date']}",
                                timestamp=time.time()
                            )
                            signals.append(signal)
                            
                except Exception as e:
                    logger.error(f"Error generating event signal: {e}")
        
        return signals


class SentimentStrategy:
    """Trade based on news sentiment analysis."""
    
    def __init__(self):
        self.sentiment_analyzer = None
        self.last_analysis_time = 0
        self.cached_signals = []
    
    async def analyze_sentiment(self, query: str) -> float:
        """Simple sentiment analysis using VADER or FinBERT fallback."""
        if self.sentiment_analyzer is None:
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                self.sentiment_analyzer = SentimentIntensityAnalyzer()
            except ImportError:
                logger.warning("Sentiment analyzer not available")
                return 0
        
        try:
            scores = self.sentiment_analyzer.polarity_scores(query)
            return scores['compound']  # -1 to 1
        except Exception:
            return 0
    
    async def find_sentiment_signals(self, token_questions: List[Dict]) -> List[TradeSignal]:
        """Generate signals based on sentiment matching token questions."""
        signals = []
        
        for token in token_questions[:5]:
            question = token['question']
            
            # Extract key topic from question
            sentiment_score = await self.analyze_sentiment(question)
            
            # Only act on strong sentiment
            if abs(sentiment_score) > 0.5:
                direction = 'BUY' if sentiment_score > 0 else 'SELL'
                confidence = min(abs(sentiment_score), 0.9)
                
                signal = TradeSignal(
                    strategy='sentiment',
                    token_id=token['token_id'],
                    question=question,
                    direction=direction,
                    entry_price=token.get('price', 0.5),
                    confidence=confidence,
                    reason=f"Sentiment: {sentiment_score:.2f}",
                    timestamp=time.time()
                )
                signals.append(signal)
        
        return signals


class MLStrategy:
    """Trade based on ML model predictions with high confidence only."""
    
    def __init__(self, model: PolymarketModel):
        self.model = model
        self.min_confidence = 0.75  # Only trade when >75% confident
    
    async def generate_signals(self, token_ids: List[str], prices: Dict[str, float]) -> List[TradeSignal]:
        """Generate signals from ML model predictions."""
        signals = []
        
        if self.model is None:
            return signals
        
        for token_id in token_ids[:10]:
            price = prices.get(token_id, 0)
            if price <= 0:
                continue
            
            try:
                features = self.model.get_default_features(price)
                pred, confidence = self.model.predict(features)
                
                if confidence >= self.min_confidence:
                    direction = 'BUY' if pred > 0.5 else 'SELL'
                    
                    signal = TradeSignal(
                        strategy='ml',
                        token_id=token_id,
                        question=f"ML pred: {pred:.2f}",
                        direction=direction,
                        entry_price=price,
                        confidence=confidence,
                        reason=f"ML confidence: {confidence:.2f}",
                        timestamp=time.time()
                    )
                    signals.append(signal)
                    
            except Exception as e:
                logger.error(f"Error generating ML signal: {e}")
        
        return signals


class SpikeStrategy:
    """Our original price spike approach - for comparison."""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold  # 0.5% instead of 0.3%
        self.last_prices: Dict[str, float] = {}
    
    def generate_signals(self, token_id: str, question: str, current_price: float, 
                        old_price: float) -> Optional[TradeSignal]:
        """Generate signal if price spiked."""
        if old_price <= 0 or current_price <= 0:
            return None
        
        change_pct = abs(current_price - old_price) / old_price * 100
        
        if change_pct >= self.threshold:
            direction = 'BUY' if current_price > old_price else 'SELL'
            
            return TradeSignal(
                strategy='spike',
                token_id=token_id,
                question=question,
                direction=direction,
                entry_price=current_price,
                confidence=min(change_pct / 2, 0.8),
                reason=f"Price spike: {change_pct:.1f}%",
                timestamp=time.time()
            )
        
        return None


class PaperTrader:
    """Realistic paper trading with proper slippage modeling."""
    
    def __init__(self, initial_balance: float = 10000):
        self.balance = initial_balance
        self.initial_balance = initial_balance
        self.positions: Dict[str, Dict] = {}
    
    def execute_signal(self, signal: TradeSignal) -> bool:
        """Execute a paper trade with realistic fill modeling."""
        if signal.token_id in self.positions:
            return False
        
        # Calculate position size (2% Kelly)
        position_value = self.balance * 0.02
        shares = position_value / signal.entry_price
        
        if shares < 1:
            logger.info(f"Position too small: ${position_value:.2f}")
            return False
        
        # Simulate slippage (1% for paper trading)
        slippage = 0.01
        if signal.direction == 'BUY':
            fill_price = signal.entry_price * (1 + slippage)
        else:
            fill_price = signal.entry_price * (1 - slippage)
        
        cost = shares * fill_price
        if cost > self.balance:
            logger.info(f"Insufficient balance: ${cost:.2f} > ${self.balance:.2f}")
            return False
        
        self.balance -= cost
        self.positions[signal.token_id] = {
            'shares': shares,
            'entry_price': fill_price,
            'direction': signal.direction,
            'entry_time': time.time(),
            'question': signal.question
        }
        
        signal.shares = shares
        signal.entry_price = fill_price
        signal.entry_time = time.time()
        
        logger.info(f"Paper trade EXECUTED: {signal.direction} {shares:.2f} @ ${fill_price:.4f}")
        return True
    
    def check_exits(self, token_id: str, current_price: float) -> Optional[TradeSignal]:
        """Check if any positions should be exited."""
        if token_id not in self.positions:
            return None
        
        pos = self.positions[token_id]
        
        if pos['direction'] == 'BUY':
            pnl_pct = (current_price - pos['entry_price']) / pos['entry_price']
        else:
            pnl_pct = (pos['entry_price'] - current_price) / pos['entry_price']
        
        should_exit = False
        exit_reason = ""
        
        # Take profit at 10%
        if pnl_pct >= 0.10:
            should_exit = True
            exit_reason = "TAKE_PROFIT"
        # Stop loss at 5%
        elif pnl_pct <= -0.05:
            should_exit = True
            exit_reason = "STOP_LOSS"
        # Time exit after 1 hour
        elif time.time() - pos['entry_time'] > 3600:
            should_exit = True
            exit_reason = "TIME_EXIT"
        
        if should_exit:
            slippage = 0.01
            if pos['direction'] == 'BUY':
                exit_price = current_price * (1 - slippage)
            else:
                exit_price = current_price * (1 + slippage)
            
            proceeds = pos['shares'] * exit_price
            self.balance += proceeds
            
            signal = TradeSignal(
                strategy='',
                token_id=token_id,
                question=pos['question'],
                direction='SELL' if pos['direction'] == 'BUY' else 'BUY',
                entry_price=pos['entry_price'],
                confidence=0,
                reason=exit_reason,
                timestamp=time.time(),
                shares=pos['shares'],
                entry_time=pos['entry_time'],
                exit_price=exit_price,
                exit_time=time.time(),
                pnl_pct=pnl_pct,
                status='WIN' if pnl_pct > 0 else 'LOSS'
            )
            
            del self.positions[token_id]
            logger.info(f"Paper trade CLOSED: {exit_reason} | PnL: {pnl_pct*100:+.1f}%")
            return signal
        
        return None
    
    def get_status(self) -> Dict:
        return {
            'balance': self.balance,
            'positions': len(self.positions),
            'total_pnl': self.balance - self.initial_balance,
            'pnl_pct': (self.balance - self.initial_balance) / self.initial_balance * 100
        }


async def main():
    global running
    running = True
    
    signal.signal(signal.SIGINT, lambda s, f: signal_handler())
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler())
    
    logger.info("=" * 60)
    logger.info("RESEARCH PAPER TRADING BOT")
    logger.info("Testing 4 strategies: event, sentiment, ml, spike")
    logger.info("=" * 60)
    
    # Initialize
    client = ClobClient("https://clob.polymarket.com/", chain_id=137, key=PRIVATE_KEY)
    client.set_api_creds(client.create_or_derive_api_creds())
    logger.info("CLOB client ready")
    
    # Load ML model if available
    ml_model = None
    try:
        import joblib
        from core.config import MODEL_PATH
        model = joblib.load(MODEL_PATH)
        ml_model = PolymarketModel(model)
        logger.info("ML model loaded")
    except Exception as e:
        logger.info(f"ML model not available: {e}")
    
    # Initialize strategies
    db = ResearchDatabase()
    paper_trader = PaperTrader(initial_balance=10000)
    
    event_strategy = EventDrivenStrategy(client)
    sentiment_strategy = SentimentStrategy()
    ml_strategy = MLStrategy(ml_model) if ml_model else None
    spike_strategy = SpikeStrategy(threshold=0.5)
    
    # Get initial tokens
        markets = client.get_markets()
        tokens = []
        for m in markets.get('data', [])[:20]:
            tokens_data = m.get('tokens', [])
            if tokens_data:
                token_id = tokens_data[0].get('token_id')
                if token_id:  # Skip empty token_ids
                    tokens.append({
                        'token_id': token_id,
                        'question': m.get('question', '')[:100],
                        'condition_id': m.get('condition_id')
                    })
    
    logger.info(f"Monitoring {len(tokens)} tokens")
    
    last_prices = {}
    poll_count = 0
    
    # Main loop
    while running:
        try:
            poll_count += 1
            
            # Generate signals from each strategy every 5 minutes
            if poll_count % 30 == 0:
                logger.info("")
                logger.info("-" * 40)
                logger.info("GENERATING SIGNALS FROM ALL STRATEGIES")
                logger.info("-" * 40)
                
                # Event-driven signals
                event_signals = await event_strategy.generate_signals()
                for s in event_signals:
                    db.log_signal(s)
                    logger.info(f"EVENT signal: {s.question[:40]} | conf={s.confidence:.2f}")
                
                # Sentiment signals
                sentiment_signals = await sentiment_strategy.find_sentiment_signals(tokens)
                for s in sentiment_signals:
                    db.log_signal(s)
                    logger.info(f"SENTIMENT signal: {s.question[:40]} | conf={s.confidence:.2f}")
                
                # ML signals
                prices = {t['token_id']: 0.5 for t in tokens}  # Placeholder
                ml_signals = await ml_strategy.generate_signals(
                    [t['token_id'] for t in tokens], prices
                )
                for s in ml_signals:
                    db.log_signal(s)
                    logger.info(f"ML signal: {s.question[:40]} | conf={s.confidence:.2f}")
            
            # Process price updates
            for token in tokens:
                token_id = token['token_id']
                try:
                    result = client.get_last_trade_price(token_id)
                    if result:
                        price = float(result.get('price', 0))
                        if price > 0:
                            old_price = last_prices.get(token_id)
                            last_prices[token_id] = price
                            
                            # Check spike strategy
                            if old_price and old_price > 0:
                                spike_signal = spike_strategy.generate_signals(
                                    token_id, token['question'], price, old_price
                                )
                                if spike_signal:
                                    db.log_signal(spike_signal)
                                    logger.info(f"SPIKE signal: {token['question'][:40]}")
                            
                            # Check exits for any positions
                            exit_signal = paper_trader.check_exits(token_id, price)
                            if exit_signal:
                                db.update_signal(exit_signal)
                
                except Exception as e:
                    logger.error(f"Error processing {token_id[:20]}: {e}")
            
            # Status log every minute
            if poll_count % 6 == 0:
                status = paper_trader.get_status()
                results = db.get_strategy_results()
                
                logger.info("")
                logger.info("=" * 40)
                logger.info("STATUS REPORT")
                logger.info("=" * 40)
                logger.info(f"Balance: ${status['balance']:.2f}")
                logger.info(f"Positions: {status['positions']}")
                logger.info(f"Total PnL: ${status['total_pnl']:.2f} ({status['pnl_pct']:+.2f}%)")
                logger.info("")
                logger.info("STRATEGY RESULTS:")
                for strat, res in results.items():
                    win_rate = res.wins / res.trades_executed * 100 if res.trades_executed > 0 else 0
                    logger.info(f"  {strat.upper()}: {res.trades_executed} trades | {res.wins}W/{res.losses}L | {win_rate:.0f}% WR | PnL: {res.total_pnl*100:+.1f}%")
                logger.info("=" * 40)
            
            await asyncio.sleep(10)
            
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
            await asyncio.sleep(10)
    
    # Final report
    logger.info("")
    logger.info("=" * 60)
    logger.info("FINAL RESEARCH REPORT")
    logger.info("=" * 60)
    
    status = paper_trader.get_status()
    logger.info(f"Final Balance: ${status['balance']:.2f}")
    logger.info(f"Total PnL: ${status['total_pnl']:.2f} ({status['pnl_pct']:+.2f}%)")
    
    results = db.get_strategy_results()
    logger.info("")
    logger.info("STRATEGY BREAKDOWN:")
    for strat, res in sorted(results.items(), key=lambda x: -x[1].total_pnl):
        win_rate = res.wins / res.trades_executed * 100 if res.trades_executed > 0 else 0
        logger.info(f"  {strat.upper()}: {res.trades_executed} trades | {res.wins}W/{res.losses}L | {win_rate:.0f}% WR")
        logger.info(f"    Total PnL: {res.total_pnl*100:+.2f}% | Avg Win: {res.avg_win*100:+.2f}% | Avg Loss: {res.avg_loss*100:+.2f}%")
        logger.info(f"    Largest Win: {res.largest_win*100:+.2f}% | Largest Loss: {res.largest_loss*100:+.2f}%")
    
    db.close()
    logger.info("")
    logger.info("Research bot stopped")


def signal_handler():
    global running
    running = False


if __name__ == "__main__":
    asyncio.run(main())
