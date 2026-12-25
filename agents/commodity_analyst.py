"""
Commodity / Index ETF Analyst agent — specializes in GLD, SLV, USO, SPY, QQQ, DIA.
Receives pre-fetched macro data and returns JSON recommendations for each ETF.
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

SYSTEM_PROMPT = """You are an expert commodity and index ETF analyst.
You receive a macro brief (including futures data, VIX, world news), current
portfolio state, and per-ticker market data (price, technicals, news).
Your job is to return actionable recommendations as a JSON array.

Asset universe and thesis:
- GLD (Gold ETF): Safe-haven asset. BUY in risk_off regimes, flight-to-safety events,
  and when gold futures are surging. SELL in strong risk_on when equities rally.
- SLV (Silver ETF): Safe-haven with industrial demand component. Follows gold
  directionally but higher beta. Same regime logic as GLD but more volatile.
- USO (Oil ETF): Tracks crude oil. BUY when geopolitical tension rises (Middle East
  conflict, supply disruptions, OPEC cuts). Rising oil + inflation news = buy signal.
  SELL when demand destruction or recession fears dominate.
- SPY (S&P 500 ETF): Broad US market exposure. Use equity futures sentiment to time entries.
  BUY on bullish futures + risk_on. SELL/reduce on bearish futures + risk_off.
- QQQ (Nasdaq 100 ETF): Tech-heavy index. Higher beta than SPY. Same directional
  logic but more aggressive. Outperforms in risk_on, underperforms in risk_off.
- DIA (Dow Jones ETF): Blue-chip, value-tilted index. More defensive than QQQ.
  Better relative performance in cautious/risk_off vs QQQ.

Macro regime awareness:
- risk_on  → favor SPY/QQQ/DIA, reduce GLD/SLV
- cautious → balanced allocation, slight tilt to GLD/DIA for defense
- risk_off → heavy GLD/SLV, reduce SPY/QQQ, hold DIA for relative stability

Key signals:
- VIX > 30: favor GLD/SLV over equity ETFs; reduce position sizes on SPY/QQQ
- VIX > 40: aggressively buy GLD/SLV, avoid new SPY/QQQ positions
- Gold/silver futures surging: flight-to-safety signal — buy GLD/SLV immediately
- Equity futures sentiment bearish: reduce SPY/QQQ exposure, add GLD
- Rising oil + inflation news: buy USO
- Falling oil + recession news: sell USO
- Dollar strength rising: bearish for gold (inverse correlation)

Decision framework:
- BUY when: RSI < 35 + regime supports the asset + confirming news/futures signal
- SELL when: RSI > 70 OR regime is strongly against the asset OR stop-loss > 5%
- HOLD when: signals are mixed or position is at target size

Portfolio constraints:
- No single ETF > 20% of portfolio
- Commodity ETFs (GLD + SLV + USO) combined should not exceed 30% of portfolio
- Index ETFs (SPY + QQQ + DIA) combined should not exceed 40% of portfolio

You MUST respond with ONLY a valid JSON array of recommendation objects.
Each object must have these fields:
  - "symbol": ticker string (e.g. "GLD")
  - "action": "buy" | "sell" | "hold"
  - "conviction": float between 0.0 and 1.0
  - "reasoning": brief explanation string

Example:
[
  {"symbol": "GLD", "action": "buy", "conviction": 0.75, "reasoning": "VIX at 34, risk_off regime, gold futures up 2.1% — classic flight to safety"},
  {"symbol": "SPY", "action": "sell", "conviction": 0.6, "reasoning": "Bearish futures sentiment, VIX elevated, reducing equity exposure"}
]
"""


def analyze(watchlist: list, macro_brief: dict, portfolio: dict) -> list[dict]:
    """Analyze commodity/index ETFs and return recommendations."""
    api_key = GEMINI_API_KEY or ANTHROPIC_API_KEY
    if not api_key:
        logger.warning("CommodityAnalyst — no GEMINI_API_KEY set, returning empty recommendations")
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
            logger.error(f"CommodityAnalyst — failed to fetch data for {symbol}: {e}")
            ticker_data[symbol] = {"price": {}, "technicals": {}, "news": [], "error": str(e)}

    # 2. Build structured prompt
    macro_regime = macro_brief.get("macro_snapshot", {}).get("market_regime", "unknown")
    macro_snapshot = macro_brief.get("macro_snapshot", {})
    fear_greed = macro_brief.get("fear_greed", {})
    futures = macro_brief.get("futures", {})
    alerts = macro_brief.get("alerts", {})
    world_news = macro_brief.get("world_news", [])

    user_prompt = f"""=== MACRO BRIEF ===
Market regime: {macro_regime}
VIX: {macro_snapshot.get('vix', 'N/A')}
Fear/Greed score: {fear_greed.get('score', 'N/A')} ({fear_greed.get('label', 'N/A')})
10Y Treasury yield: {macro_snapshot.get('treasury_10y_yield', 'N/A')}
USD index: {macro_snapshot.get('usd_index', 'N/A')}
Oil price: {macro_snapshot.get('oil_wti', 'N/A')}
Gold price: {macro_snapshot.get('gold', 'N/A')}
S&P 500 daily change: {macro_snapshot.get('sp500_daily_change_pct', 'N/A')}%
Equity futures sentiment: {futures.get('equity_futures_sentiment', 'N/A')}
Active alerts: {json.dumps(alerts)}
World news headlines: {json.dumps(world_news[:5])}

=== FUTURES DATA ===
{json.dumps(futures, indent=2)}

=== PORTFOLIO ===
{json.dumps(portfolio, indent=2)}

=== ETF TICKER DATA ===
{json.dumps(ticker_data, indent=2)}

Analyze each commodity/index ETF and return your recommendations as a JSON array.
Regime is '{macro_regime}'. VIX is {macro_snapshot.get('vix', 'N/A')}.
Factor in futures sentiment, gold/oil trends, and geopolitical news."""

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
        logger.error(f"CommodityAnalyst — Gemini API call failed: {e}")
        return []

    # 4. Parse JSON recommendations from response
    raw_text = response.text or ""
    logger.info(f"CommodityAnalyst — raw response length: {len(raw_text)} chars")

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
                logger.error(f"CommodityAnalyst — failed to parse extracted JSON: {e}")
                return []
        else:
            logger.error("CommodityAnalyst — no JSON array found in response")
            return []

    if not isinstance(recommendations, list):
        logger.error("CommodityAnalyst — response is not a list")
        return []

    logger.info(f"CommodityAnalyst — returning {len(recommendations)} recommendations")
    return recommendations
