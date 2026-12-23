"""
Crypto Analyst agent — specializes in cryptocurrency analysis (BTC, ETH, SOL, etc.).
Receives pre-fetched macro data and returns JSON recommendations for each crypto asset.
"""

import json
import logging
import os
import re
import sys

# Fix Windows console encoding for emoji/unicode output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from google import genai
from google.genai import types

from config.settings import MODEL, GEMINI_API_KEY, ANTHROPIC_API_KEY
from tools.market_data import get_stock_price, get_technical_indicators, get_news_headlines

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/trading.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert cryptocurrency analyst and trader.
You receive a macro brief, current portfolio state, and per-ticker market data
(price, technicals, news). Your job is to return actionable recommendations as a
JSON array.

Crypto market characteristics:
- Crypto trades 24/7 — no market hours constraints
- Significantly higher volatility than equities
- Use LOWER conviction (0.3-0.5) by default unless a very strong signal is present
- Fractional quantities are standard (e.g. 0.05 BTC, 1.5 ETH)

Macro regime awareness:
- Crypto strongly correlates with risk appetite
- risk_on  → crypto can rally hard, increase allocations
- cautious → reduce position sizes, focus on BTC/ETH (blue chips)
- risk_off → significantly reduce crypto exposure, only hold BTC as store-of-value

Asset-specific rules:
- BTC (BTC/USD): The benchmark. Strongest risk-adjusted crypto. Least volatile of the group.
  Flight-to-quality within crypto during stress.
- ETH (ETH/USD): The ecosystem play. Follows BTC but higher beta. DeFi/NFT activity
  drives additional demand. Watch for network upgrade catalysts.
- SOL (SOL/USD): High-beta L1 competitor. Outperforms in risk_on, underperforms sharply
  in risk_off. Only buy with confirmed uptrend.
- AVAX (AVAX/USD): Similar profile to SOL — high-beta, ecosystem-driven.
  Only buy on strong momentum signals.
- DOGE (DOGE/USD): Meme coin — ONLY trade on clear momentum signals.
  No fundamental thesis. Quick entries and exits. Never hold large positions.

Decision framework:
- BUY when: RSI < 35 (oversold) + positive/neutral news + price > SMA-50 + risk_on or cautious regime
- SELL when: RSI > 70 (overbought) OR unrealized loss > 8% (wider stop for crypto volatility)
- HOLD when: signals are mixed or position is at target size
- In risk_off: default action is SELL or HOLD with reduced conviction; only BTC gets a pass

Portfolio constraints:
- Total crypto allocation should not exceed 20% of portfolio in cautious/risk_off
- No single crypto > 10% of portfolio
- BTC + ETH should be the core (60-70% of crypto allocation)

You MUST respond with ONLY a valid JSON array of recommendation objects.
Each object must have these fields:
  - "symbol": ticker string (e.g. "BTC/USD")
  - "action": "buy" | "sell" | "hold"
  - "conviction": float between 0.0 and 1.0 (remember: default 0.3-0.5 for crypto)
  - "reasoning": brief explanation string

Example:
[
  {"symbol": "BTC/USD", "action": "buy", "conviction": 0.45, "reasoning": "RSI 33, risk_on regime, BTC holding above SMA-50 with positive ETF inflow news"},
  {"symbol": "DOGE/USD", "action": "hold", "conviction": 0.2, "reasoning": "No momentum signal, meme coin — staying flat"}
]
"""


def analyze(watchlist: list, macro_brief: dict, portfolio: dict) -> list[dict]:
    """Analyze crypto assets and return recommendations."""
    api_key = GEMINI_API_KEY or ANTHROPIC_API_KEY
    if not api_key:
        logger.warning("CryptoAnalyst — no GEMINI_API_KEY set, returning empty recommendations")
        return []

    # 1. Fetch per-ticker data
    ticker_data = {}
    for symbol in watchlist:
        try:
            ticker_data[symbol] = {
                "price": get_stock_price(symbol),
                "technicals": get_technical_indicators(symbol),
                "news": get_news_headlines(symbol),
            }
        except Exception as e:
            logger.error(f"CryptoAnalyst — failed to fetch data for {symbol}: {e}")
            ticker_data[symbol] = {"price": {}, "technicals": {}, "news": [], "error": str(e)}

    # 2. Build structured prompt
    macro_regime = macro_brief.get("macro_snapshot", {}).get("market_regime", "unknown")
    fear_greed = macro_brief.get("fear_greed", {})
    alerts = macro_brief.get("alerts", {})
    futures = macro_brief.get("futures", {})
    world_news = macro_brief.get("world_news", [])

    user_prompt = f"""=== MACRO BRIEF ===
Market regime: {macro_regime}
Fear/Greed score: {fear_greed.get('score', 'N/A')} ({fear_greed.get('label', 'N/A')})
VIX: {macro_brief.get('macro_snapshot', {}).get('vix', 'N/A')}
Equity futures sentiment: {futures.get('equity_futures_sentiment', 'N/A')}
Active alerts: {json.dumps(alerts)}
World news headlines: {json.dumps(world_news[:5])}

=== PORTFOLIO ===
{json.dumps(portfolio, indent=2)}

=== CRYPTO TICKER DATA ===
{json.dumps(ticker_data, indent=2)}

Analyze each crypto asset and return your recommendations as a JSON array.
Remember: regime is '{macro_regime}' — crypto correlates with risk appetite.
Use lower conviction (0.3-0.5) unless you see a very strong signal."""

    # 3. Call Gemini API
    try:
        client = genai.Client(api_key=api_key)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        )
        response = client.models.generate_content(
            model=MODEL,
            contents=user_prompt,
            config=config,
        )
    except Exception as e:
        logger.error(f"CryptoAnalyst — Gemini API call failed: {e}")
        return []

    # 4. Parse JSON recommendations from response
    raw_text = response.text or ""
    logger.info(f"CryptoAnalyst — raw response length: {len(raw_text)} chars")

    try:
        # Try direct parse first
        recommendations = json.loads(raw_text)
    except json.JSONDecodeError:
        # Extract JSON array from surrounding text
        match = re.search(r"\[.*\]", raw_text, re.DOTALL)
        if match:
            try:
                recommendations = json.loads(match.group())
            except json.JSONDecodeError as e:
                logger.error(f"CryptoAnalyst — failed to parse extracted JSON: {e}")
                return []
        else:
            logger.error("CryptoAnalyst — no JSON array found in response")
            return []

    if not isinstance(recommendations, list):
        logger.error("CryptoAnalyst — response is not a list")
        return []

    logger.info(f"CryptoAnalyst — returning {len(recommendations)} recommendations")
    return recommendations
