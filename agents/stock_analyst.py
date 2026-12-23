"""
Stock Analyst agent — specializes in Tech and Healthcare equity analysis.
Receives pre-fetched macro data and returns JSON recommendations for each ticker.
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

SYSTEM_PROMPT = """You are an expert stock analyst covering the Tech and Healthcare sectors.
You receive a macro brief, current portfolio state, and per-ticker market data
(price, technicals, news). Your job is to return actionable recommendations as a
JSON array.

Macro regime awareness:
- risk_on  → be aggressive, full position sizes on strong setups
- cautious → be selective, only highest-conviction plays
- risk_off → go defensive, favor Healthcare over Tech

Decision framework:
- BUY when: RSI < 35 (oversold) + positive/neutral news + price > SMA-50 (uptrend confirmed)
- SELL when: RSI > 70 (overbought) OR unrealized loss > 5% (stop-loss)
- HOLD when: signals are mixed or position already near max size

Sector-specific rules — Healthcare (defensive):
- Increase Healthcare allocation in risk_off regime
- MRNA and PFE are pandemic plays — assign high conviction (0.8-0.9) if outbreak/virus news appears
- LLY is a secular obesity/diabetes trend leader — steady conviction (0.6-0.7) in any regime
- UNH is the bellwether — stable earnings, good in any environment
- JNJ and ABT are defensive dividend stocks — buy in risk_off for stability

Sector-specific rules — Tech:
- Tech stocks need a strong confirmed uptrend to buy in cautious or risk_off regimes
- In risk_on, be more aggressive on high-growth names (NVDA, TSLA, META)
- In risk_off, only hold or sell Tech unless an individual name is deeply oversold

Portfolio constraints:
- No single stock > 20% of portfolio
- No single sector > 40% of portfolio

You MUST respond with ONLY a valid JSON array of recommendation objects.
Each object must have these fields:
  - "symbol": ticker string
  - "action": "buy" | "sell" | "hold"
  - "conviction": float between 0.0 and 1.0
  - "reasoning": brief explanation string

Example:
[
  {"symbol": "AAPL", "action": "buy", "conviction": 0.65, "reasoning": "RSI 32, positive earnings news, price above SMA-50"},
  {"symbol": "PFE", "action": "hold", "conviction": 0.4, "reasoning": "No catalyst, mixed technicals"}
]
"""


def analyze(watchlist: list, macro_brief: dict, portfolio: dict) -> list[dict]:
    """Analyze Tech/Healthcare stocks and return recommendations."""
    api_key = GEMINI_API_KEY or ANTHROPIC_API_KEY
    if not api_key:
        logger.warning("StockAnalyst — no GEMINI_API_KEY set, returning empty recommendations")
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
            logger.error(f"StockAnalyst — failed to fetch data for {symbol}: {e}")
            ticker_data[symbol] = {"price": {}, "technicals": {}, "news": [], "error": str(e)}

    # 2. Build structured prompt
    macro_regime = macro_brief.get("macro_snapshot", {}).get("market_regime", "unknown")
    fear_greed = macro_brief.get("fear_greed", {})
    alerts = macro_brief.get("alerts", {})
    world_news = macro_brief.get("world_news", [])

    user_prompt = f"""=== MACRO BRIEF ===
Market regime: {macro_regime}
Fear/Greed score: {fear_greed.get('score', 'N/A')} ({fear_greed.get('label', 'N/A')})
VIX: {macro_brief.get('macro_snapshot', {}).get('vix', 'N/A')}
Active alerts: {json.dumps(alerts)}
World news headlines: {json.dumps(world_news[:5])}

=== PORTFOLIO ===
{json.dumps(portfolio, indent=2)}

=== TICKER DATA ===
{json.dumps(ticker_data, indent=2)}

Analyze each ticker and return your recommendations as a JSON array.
Remember: regime is '{macro_regime}' — adjust aggressiveness accordingly."""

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
        logger.error(f"StockAnalyst — Gemini API call failed: {e}")
        return []

    # 4. Parse JSON recommendations from response
    raw_text = response.text or ""
    logger.info(f"StockAnalyst — raw response length: {len(raw_text)} chars")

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
                logger.error(f"StockAnalyst — failed to parse extracted JSON: {e}")
                return []
        else:
            logger.error("StockAnalyst — no JSON array found in response")
            return []

    if not isinstance(recommendations, list):
        logger.error("StockAnalyst — response is not a list")
        return []

    logger.info(f"StockAnalyst — returning {len(recommendations)} recommendations")
    return recommendations
