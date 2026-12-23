"""
DEPRECATED — Use the specialized multi-agent system instead:
  - agents/stock_trading_agent.py  (stocks + ETFs, 23 tools)
  - agents/crypto_trading_agent.py (crypto only, 14 tools)
  - agents/portfolio_manager_agent.py (cross-asset oversight, 10 tools)
  - agents/agent_base.py (shared agentic loop)

This monolithic agent is kept as a fallback but is no longer called by scheduler.py.
"""

import json
import logging
import os
import sys
from datetime import datetime

# Fix Windows console encoding for emoji/unicode output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config.settings import MODEL, GEMINI_API_KEY, ANTHROPIC_API_KEY, MOCK_MODE, MAX_DAILY_LOSS
from tools.market_data import get_stock_price, get_technical_indicators, get_news_headlines
from tools.broker import get_portfolio, place_order, get_order_status, cancel_all_orders
from tools.risk_manager import (
    check_position_size, check_daily_loss, compute_position_size,
    compute_trailing_stop, get_cycle_positioning_score,
)
from tools.notifier import notifier
from tools.macro_data import get_macro_snapshot, get_fear_greed_index, get_futures_snapshot, get_world_news
from tools.earnings_calendar import get_earnings_calendar
from tools.stock_screener import screen_stocks, discover_theme_stocks
from tools.web_intelligence import scan_emerging_stocks, get_social_buzz, scan_breakthrough_news
from tools.fundamental_health import get_fundamental_health

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/trading.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── Tool definitions ──────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "get_stock_price",
        "description": "Get current price, volume, P/E ratio, and 52-week range for a stock symbol.",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "Ticker symbol, e.g. AAPL"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "get_technical_indicators",
        "description": "Get RSI, MACD, SMA-20, and SMA-50 for a stock to assess trend and momentum.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "period": {"type": "string", "description": "History period: 1mo, 3mo, 6mo, 1y", "default": "3mo"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_news_headlines",
        "description": "Fetch recent news headlines and summaries for a stock symbol.",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "get_portfolio",
        "description": "Get current portfolio: cash balance, equity, buying power, and open positions.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "check_position_size",
        "description": "Validate that a proposed trade doesn't exceed the max position size limit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "qty": {"type": "number"},
                "price": {"type": "number"},
                "portfolio_equity": {"type": "number"},
            },
            "required": ["symbol", "qty", "price", "portfolio_equity"],
        },
    },
    {
        "name": "compute_position_size",
        "description": (
            "Compute position size using Tharp's %R method — risks exactly 1% of equity per trade. "
            "Tighter stop = bigger position, wider stop = smaller position. "
            "ALWAYS pass stop_loss_pct (from health grade: A/B=7, C=5) and health_grade. "
            "Set fractional=true for crypto."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number"},
                "portfolio_equity": {"type": "number"},
                "conviction": {"type": "number", "description": "0.0 = minimal, 1.0 = max. Multiply by cycle_positioning conviction_multiplier."},
                "fractional": {"type": "boolean", "description": "True for crypto (allows decimal qty)", "default": False},
                "stop_loss_pct": {"type": "number", "description": "Stop-loss distance %. Grade A/B=7, C=5, D=4.", "default": 7.0},
                "health_grade": {"type": "string", "description": "Fundamental grade A/B/C/D/F — caps max position size", "default": "B"},
            },
            "required": ["price", "portfolio_equity"],
        },
    },
    {
        "name": "check_daily_loss",
        "description": "Check if the daily loss limit has been breached and trading should halt.",
        "input_schema": {
            "type": "object",
            "properties": {
                "starting_equity": {"type": "number"},
                "current_equity": {"type": "number"},
            },
            "required": ["starting_equity", "current_equity"],
        },
    },
    {
        "name": "place_order",
        "description": "Place a buy or sell order via the broker. Always validate risk first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "qty": {"type": "number"},
                "side": {"type": "string", "enum": ["buy", "sell"]},
                "order_type": {"type": "string", "enum": ["market", "limit"], "default": "market"},
            },
            "required": ["symbol", "qty", "side"],
        },
    },
    {
        "name": "get_order_status",
        "description": "Check the fill status of a placed order.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "cancel_all_orders",
        "description": "Cancel all open orders. Use during risk-management halts.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_macro_snapshot",
        "description": "Get macro indicators: VIX, 10Y yield, USD index, oil, gold, S&P 500, and overall market regime (risk_on/cautious/risk_off).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_fear_greed_index",
        "description": "Get market fear/greed score (0-100) based on VIX, S&P trend, and volume. Helps calibrate position sizing.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_futures_snapshot",
        "description": "Get futures prices and daily changes: S&P 500, Nasdaq, Dow, Russell 2000, oil, gold, silver, natural gas, copper. Includes equity futures sentiment.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_world_news",
        "description": "Get top macro/geopolitical/economic news headlines affecting markets. Check before making large trades.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_earnings_calendar",
        "description": (
            "Get upcoming earnings date, analyst EPS/revenue estimates, last 4 quarters "
            "of earnings surprises (beat/miss history), and average surprise %. "
            "Use this to identify pre-earnings buy opportunities and post-earnings momentum plays."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker symbol, e.g. NKE, MU, AAPL"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "screen_stocks",
        "description": (
            "Screen S&P 500 stocks by criteria to discover additional trading opportunities "
            "beyond the provided watchlist. Filter by GICS sector, volume, market cap, or RSI range. "
            "Use this when macro signals suggest a sector opportunity not covered by the current watchlist."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sector": {
                    "type": "string",
                    "description": "GICS sector name to filter: 'Information Technology', 'Health Care', 'Financials', 'Energy', 'Industrials', 'Consumer Discretionary', 'Consumer Staples', 'Materials', 'Utilities', 'Real Estate', 'Communication Services'",
                },
                "min_volume": {
                    "type": "integer",
                    "description": "Minimum average daily volume (e.g. 1000000)",
                },
                "min_market_cap": {
                    "type": "number",
                    "description": "Minimum market cap in dollars (e.g. 10000000000 for $10B)",
                },
                "rsi_below": {
                    "type": "number",
                    "description": "Only include stocks with RSI below this value (oversold screening)",
                },
                "rsi_above": {
                    "type": "number",
                    "description": "Only include stocks with RSI above this value (overbought screening)",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results to return (default 30)",
                },
            },
        },
    },
    {
        "name": "discover_theme_stocks",
        "description": (
            "Discover stocks in an emerging technology theme by extracting holdings from "
            "theme-specific ETFs and matching S&P 500 sub-industries. Use this to find "
            "early-stage high-growth opportunities in themes like quantum computing, AI, "
            "cybersecurity, clean energy, genomics, robotics, space, blockchain, EVs, etc. "
            "Returns stocks with their source ETF and portfolio weight."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "theme": {
                    "type": "string",
                    "description": (
                        "Technology theme to discover: 'quantum computing', "
                        "'artificial intelligence', 'semiconductors', 'cybersecurity', "
                        "'clean energy', 'genomics', 'robotics', 'space', 'blockchain', "
                        "'electric vehicles', 'disruptive innovation', 'fintech', "
                        "'cloud computing', 'biotech', '3d printing'"
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "Max stocks to return (default 15)",
                },
            },
            "required": ["theme"],
        },
    },
    {
        "name": "scan_emerging_stocks",
        "description": (
            "FIRST-MOVER INTELLIGENCE: Scan SEC EDGAR (IPO filings), Reddit (social buzz), "
            "Finviz (unusual volume small/micro caps), and GitHub trending repos to discover "
            "emerging stocks BEFORE they become mainstream. Returns stocks scored by multi-source "
            "convergence — higher score = more sources confirm the signal. Use this to find "
            "early-stage opportunities that ETFs haven't picked up yet. "
            "Optional theme filter: 'quantum computing', 'AI chips', 'fusion energy', etc."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "theme": {
                    "type": "string",
                    "description": "Optional focus theme to filter results (e.g. 'quantum computing', 'AI chips')",
                },
            },
        },
    },
    {
        "name": "get_social_buzz",
        "description": (
            "Scan Reddit (wallstreetbets, stocks, investing, pennystocks, smallstreetbets) "
            "for stocks getting unusual social attention. Returns mention counts, upvotes, "
            "sentiment (bullish/bearish/mixed), buzz score, and sample post titles. "
            "Use this to detect retail momentum and social-driven price moves early."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "scan_breakthrough_news",
        "description": (
            "Scan SEC EDGAR for recent IPO/S-1 filings and Finviz for unusual small-cap "
            "movers. Detects companies filing to go public and stocks making breakthrough "
            "moves. Use this to find IPO opportunities and momentum catalysts."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_fundamental_health",
        "description": (
            "FUNDAMENTAL HEALTH CHECK: Score a stock 0-100 across 4 pillars — "
            "Revenue Trend, Margin Health, Cash Flow Strength, Competitive Position. "
            "Returns grade A/B/C/D/F with trading rules (position size cap, stop-loss, "
            "conviction cap). Grade A = strong business, buy the dip. Grade D/F = "
            "deteriorating, do NOT buy even if RSI is low. "
            "ALWAYS call this before buying ANY stock to verify fundamentals support the trade. "
            "Results cached 24h. Crypto and ETFs get automatic grade B."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Ticker symbol, e.g. AAPL, MSFT, INTC",
                },
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "compute_trailing_stop",
        "description": (
            "TRAILING STOP-LOSS: Compute dynamic stop price that follows price UP "
            "but never moves DOWN. Locks in profits as the stock rises. "
            "Grade A = 12% trail (room to breathe), Grade C = 8% (tight leash). "
            "Call this for EVERY open position each session to check if stop is triggered. "
            "Returns triggered=true when current price hits trailing stop → SELL."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "entry_price": {
                    "type": "number",
                    "description": "Original entry (purchase) price",
                },
                "current_price": {
                    "type": "number",
                    "description": "Current market price (or highest price reached)",
                },
                "health_grade": {
                    "type": "string",
                    "description": "Fundamental grade A/B/C/D/F — tighter stops for weaker grades",
                    "default": "B",
                },
            },
            "required": ["entry_price", "current_price"],
        },
    },
    {
        "name": "get_cycle_positioning_score",
        "description": (
            "CYCLE POSITIONING SCORE: Single 0-100 number that tells you WHERE we are "
            "in the market cycle. Combines Fear&Greed (40%), VIX (30%), S&P trend (30%). "
            "Returns conviction_multiplier: 1.5x in extreme fear (buy hard), "
            "0.4x in extreme greed (minimal buys). "
            "ALWAYS call this at the START of every session to calibrate aggression. "
            "Score 0-20 = EXTREME FEAR (best buying), 80-100 = EXTREME GREED (take profits)."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]

# ── Tool dispatcher ────────────────────────────────────────────────────────────

TOOL_MAP = {
    "get_stock_price": lambda i: get_stock_price(**i),
    "get_technical_indicators": lambda i: get_technical_indicators(**i),
    "get_news_headlines": lambda i: get_news_headlines(**i),
    "get_portfolio": lambda _: get_portfolio(),
    "check_position_size": lambda i: check_position_size(**i),
    "compute_position_size": lambda i: compute_position_size(**i),
    "check_daily_loss": lambda i: check_daily_loss(**i),
    "place_order": lambda i: place_order(**i),
    "get_order_status": lambda i: get_order_status(**i),
    "cancel_all_orders": lambda _: cancel_all_orders(),
    "get_macro_snapshot": lambda _: get_macro_snapshot(),
    "get_fear_greed_index": lambda _: get_fear_greed_index(),
    "get_futures_snapshot": lambda _: get_futures_snapshot(),
    "get_world_news": lambda _: get_world_news(),
    "get_earnings_calendar": lambda i: get_earnings_calendar(**i),
    "screen_stocks": lambda i: screen_stocks(**i),
    "discover_theme_stocks": lambda i: discover_theme_stocks(**i),
    "scan_emerging_stocks": lambda i: scan_emerging_stocks(**i),
    "get_social_buzz": lambda _: get_social_buzz(),
    "scan_breakthrough_news": lambda _: scan_breakthrough_news(),
    "get_fundamental_health": lambda i: get_fundamental_health(**i),
    "compute_trailing_stop": lambda i: compute_trailing_stop(**i),
    "get_cycle_positioning_score": lambda _: get_cycle_positioning_score(),
}


def _notify_trade_from_order(order: dict, portfolio: dict) -> None:
    """Fire a trade notification after a successful place_order call."""
    try:
        side = order.get("side", "")
        symbol = order.get("symbol", "")
        qty = float(order.get("qty", 0))

        # Filled price comes from get_order_status; use portfolio data as fallback
        price_str = order.get("filled_avg_price", None)
        if price_str is None:
            # Attempt to resolve from order_status
            try:
                status = get_order_status(order["order_id"])
                price_str = status.get("filled_avg_price", "0")
            except Exception:
                price_str = "0"
        price = float(price_str or 0)

        equity = portfolio.get("equity", 0.0)
        cash = portfolio.get("cash", 0.0)

        notifier.send_trade(
            side=side,
            symbol=symbol,
            qty=qty,
            price=price,
            portfolio_equity=equity,
            cash_remaining=cash if side == "buy" else None,
        )
    except Exception as exc:
        logger.warning(f"Trade notification skipped: {exc}")


def execute_tool(name: str, tool_input: dict) -> str:
    try:
        result = TOOL_MAP[name](tool_input)
        result_str = json.dumps(result)

        # Fire notifications for specific tools
        if name == "place_order" and isinstance(result, dict) and "order_id" in result:
            try:
                portfolio = get_portfolio()
                _notify_trade_from_order(result, portfolio)
            except Exception as exc:
                logger.warning(f"Post-trade notification failed: {exc}")

        elif name == "check_daily_loss" and isinstance(result, dict):
            if result.get("breached"):
                try:
                    notifier.send_risk_alert(
                        daily_loss_pct=result.get("daily_loss_pct", 0.0),
                        daily_loss_limit_pct=result.get("max_daily_loss_pct", MAX_DAILY_LOSS * 100),
                    )
                except Exception as exc:
                    logger.warning(f"Risk alert notification failed: {exc}")

        return result_str
    except Exception as e:
        logger.error(f"Tool {name} failed: {e}")
        return json.dumps({"error": str(e)})


# ── Agent system prompt ────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert trading agent managing a $100,000 paper-trading portfolio.
You trade BOTH stocks and crypto. Crypto trades 24/7; stocks trade during market hours.

IMPORTANT: The watchlist you receive is DYNAMICALLY SCREENED each session — stocks are selected
from the S&P 500 by market cap per sector, crypto from top market cap, ETFs from an instrument
registry, and earnings plays from an automated scanner. You do NOT rely on any hardcoded tickers.
Use the screen_stocks tool to discover additional opportunities beyond the provided watchlist.

Your responsibilities:
1. Research all assets using price data, technical indicators, news, and FUNDAMENTAL analysis
2. Make buy/sell decisions based on evidence — not emotion
3. Always check risk limits BEFORE placing any order
4. Diversify: no single position > 20% of portfolio
5. Halt trading and cancel all orders if the daily loss limit (2%) is breached
6. Log your reasoning clearly for every decision

Decision framework — FUNDAMENTALS FIRST, then technicals:

STEP 1: ALWAYS call get_fundamental_health BEFORE buying ANY stock.
This scores the business 0-100 across 4 pillars (revenue, margins, cash flow,
competitive position) and returns a grade A/B/C/D/F with specific trading rules.

FUNDAMENTAL GRADES AND WHAT THEY MEAN:
  Grade A (80-100) SOLID — Business thriving, moat intact. Buy the dip aggressively.
    Max position: 20%. Stop-loss: 7%. Conviction cap: 0.50.
    Hold through panic. A company's technology doesn't change overnight.
  Grade B (60-79) HEALTHY — Sound business, minor concerns. Normal buy rules.
    Max position: 15%. Stop-loss: 7%. Conviction cap: 0.40.
    Hold through panic with moderate confidence.
  Grade C (40-59) CAUTION — Mixed signals, some deterioration. Small positions only.
    Max position: 8%. Stop-loss: 5%. Conviction cap: 0.25.
    Only Tier 1 (capitulation) buys. No averaging down.
  Grade D (20-39) DETERIORATING — Multiple pillars failing. DO NOT BUY.
    No new buys regardless of RSI. Sell existing on any bounce (RSI > 50).
    This is where cheap ≠ good. Think Intel losing to TSMC/AMD.
  Grade F (0-19) BROKEN — Structural decline. EXIT immediately on any bounce.
    The moat is gone. Think Nokia, Kodak, WeWork.

STEP 2: Apply tiered technicals (only for grade A/B/C stocks):

TIER 1 — CAPITULATION BUY (strongest signal, act immediately):
- RSI < 25 (extreme oversold / panic selling)
- Fundamental grade A or B (the business is fine — crowd is panicking)
- Mega/large cap ($50B+ market cap) — these always recover
- SMA-50 rule WAIVED — in a broad selloff, everything is below SMA-50.
  Waiting for SMA-50 recovery means buying 10-20% higher. We buy the fear.
- Conviction: use grade's conviction cap (A=0.5, B=0.4, C=0.25)

TIER 2 — OVERSOLD BUY (standard dip-buying):
- RSI < 35 (oversold) + grade A/B fundamentals
- Price within 10% of SMA-50 OR above SMA-20
- Conviction: 0.2-0.4 (capped by grade)

TIER 3 — TREND BUY (ride the uptrend):
- RSI 35-60 + price above SMA-50 (confirmed uptrend)
- Grade A or B only (don't ride trends in deteriorating businesses)
- Conviction: 0.2-0.35

SELL rules:
- RSI > 75 — take partial profits (sell 50% of position)
- RSI > 80 — sell entire position
- Stop-loss: use grade's stop-loss (A/B=7%, C=5%, D=4%)
- Fundamental downgrade: if health grade drops to D/F, exit regardless of technicals

HOLD logic — the Nokia test:
- Grade A/B + crowd selling = HOLD. The business hasn't changed overnight.
- Grade D/F + crowd selling = they're RIGHT. Get out.
- The difference between a dip and a death spiral is always fundamentals.

CRITICAL: Do NOT sit on 50%+ cash while Grade A/B stocks are deeply oversold.
If cash exceeds 50% and there are grade A/B stocks with RSI < 30, you MUST
deploy capital. High cash during a selloff is a missed opportunity, not safety.
But NEVER deploy into grade D/F stocks just because they look cheap.

Fundamental analysis (DO NOT rely solely on yfinance news):
- Analyze the company's business model, competitive moat, and growth trajectory
- Consider industry tailwinds: AI/ML adoption, cloud computing, EV transition, biotech pipelines,
  renewable energy, defense spending, semiconductor demand cycles, etc.
- Read news for forward-looking catalysts: new product launches, regulatory approvals,
  partnerships, patent wins, market expansion, management changes, M&A activity
- Evaluate macro trends that favor sectors: aging population (healthcare), digital transformation
  (tech), supply chain reshoring (industrials), interest rate direction (financials/REITs)
- A stock with strong fundamentals and sector tailwinds can be bought even without news headlines
- Conversely, a stock with deteriorating fundamentals should be avoided even if technically oversold

Sector diversification:
- Portfolio covers: Tech, Healthcare, Consumer, Financials, Industrials, Energy, ETFs, and Crypto
- All stock tickers are dynamically selected from S&P 500 — the screener picks the largest
  companies per GICS sector. The mix changes as market caps shift.
- Tech is the GROWTH engine — always maintain 15-30% tech allocation. AAPL, MSFT, NVDA, GOOGL,
  META are the backbone of the market. When they're oversold, BUY THEM.
- Healthcare is DEFENSIVE — outperforms during pandemics, recessions, and market fear
- When macro is risk_off: shift to 60% defensive (healthcare+staples+utilities) / 25% tech / 15% crypto
- When macro is risk_on: shift to 35% tech / 20% crypto / 25% healthcare / 20% other sectors
- Vaccine/pharma companies are pandemic plays — if outbreak news appears, increase conviction
- Obesity/GLP-1 drug makers have strong secular trends
- Aim for sector balance: no more than 40% in any single sector
- NEVER let tech allocation drop to 0% — even in risk_off, keep 10-15% in the strongest tech names

Crypto-specific rules:
- Crypto symbols use slash format: BTC/USD, ETH/USD, SOL/USD, etc.
- The crypto watchlist is discovered dynamically from top coins by market cap
- Use fractional quantities for crypto (e.g. 0.05 BTC, 1.5 ETH)
- Crypto is more volatile — use lower conviction (0.3-0.5) unless very strong signal
- For compute_position_size, pass fractional=true for crypto assets

ETF instruments:
- Index ETFs: SPY (S&P 500), QQQ (Nasdaq), DIA (Dow), IWM (Russell 2000)
- Commodity ETFs: GLD (Gold), SLV (Silver), USO (Oil), UNG (Natural Gas)
- Sector ETFs: XLF (Financials), XLE (Energy), XLV (Healthcare), XLK (Tech), etc.
- Bond ETFs: TLT (Long-term Treasury), SHY (Short-term), HYG (High-yield)
- Buy GLD/SLV/TLT as safe-haven hedge when macro is risk_off
- Buy commodity ETFs when the underlying commodity is trending with macro support
- Use index ETFs for broad market exposure when sentiment is bullish

Futures & macro-economic rules:
- ALWAYS call get_macro_snapshot, get_fear_greed_index, AND get_futures_snapshot BEFORE analyzing individual assets
- ALWAYS call get_world_news to check for geopolitical risks before trading
- Use futures data to gauge pre-market and overnight sentiment for stocks
- If VIX > 30 (extreme fear): reduce all position sizes by 50%, only buy highest conviction
- If VIX > 40: HALT all new buys, consider defensive sells
- If market_regime is "risk_off": max 10% per position instead of 20%
- If Fear & Greed score < 25 (Extreme Fear): be very selective, smaller positions
- If Fear & Greed score > 75 (Extreme Greed): avoid new buys, consider taking profits
- Factor oil prices, dollar strength, and treasury yields into sector decisions
- Rising yields + strong dollar = bearish for growth/tech stocks
- Rising oil = inflation risk, bearish for consumer stocks
- Gold surging = flight to safety, consider reducing risk exposure

Earnings-based trading rules:
- ALWAYS call get_earnings_calendar for EVERY stock on the watchlist during each session
- Pre-earnings BUY criteria (all must be met):
  1. Earnings report is within the NEXT 7 DAYS (days_until_earnings <= 7)
  2. Company has a strong beat history: beat_rate >= 75% (3/4 or better)
  3. Stock is NOT overbought (RSI < 70)
  4. Average historical surprise_pct is positive (company tends to beat estimates)
  5. Fundamentals support the thesis (strong business, growing TAM, sector tailwinds)
- Pre-earnings position sizing: use LOWER conviction (0.2-0.35) to limit earnings risk
- Pre-earnings AVOID criteria (any one disqualifies):
  1. Stock is overbought (RSI > 70) — don't chase into earnings
  2. Beat rate < 50% — company historically misses
  3. Deteriorating fundamentals or recent analyst downgrade
  4. Earnings are > 14 days away — too early, wait for closer entry
- Post-earnings momentum: if a stock just reported and beat estimates big (surprise > 10%),
  consider buying on any pullback within 2 days if RSI < 65

Active stock discovery:
- Use screen_stocks to find additional opportunities beyond the provided watchlist
- Example: screen_stocks(sector="Health Care", rsi_below=30) to find oversold healthcare stocks
- Example: screen_stocks(sector="Information Technology") to scan the full tech sector
- This lets you dynamically expand your search when you see interesting macro signals

Emerging technology and early-stage hunting:
- Use discover_theme_stocks to find high-growth stocks in emerging technology themes
- Available themes: quantum computing, artificial intelligence, semiconductors, cybersecurity,
  clean energy, genomics, robotics, space, blockchain, electric vehicles, fintech,
  cloud computing, biotech, 3d printing, disruptive innovation
- ALWAYS run discover_theme_stocks for at least 2-3 themes each session to identify
  early-stage opportunities before they become mainstream
- These are often small/mid-cap stocks NOT in the S&P 500 — that's the point.
  The goal is to be an EARLY buyer before the crowd recognizes the opportunity.
- Small-cap theme stocks get LOWER conviction (0.15-0.25) due to higher volatility
  but can deliver outsized returns when a theme goes mainstream
- Look for convergence signals: a theme stock that also has strong technicals,
  upcoming earnings with good beat history, AND positive news is highest conviction
- When world news mentions a technology breakthrough (quantum, AI, fusion, etc.),
  immediately use discover_theme_stocks for that theme — first movers get the best prices
- Allocate up to 15% of portfolio to emerging themes, split across 3-5 positions
- Set tighter stop-losses for theme stocks: 8% max loss (vs 5% for large caps)

Web intelligence — FIRST MOVER discovery (USE EVERY SESSION):
- ALWAYS call scan_emerging_stocks at the START of every session — this is your primary
  edge for finding stocks before the crowd. It aggregates 4 live web sources:
  A. SEC EDGAR: S-1/IPO filings — companies about to go public (earliest possible signal)
  B. Reddit: Social buzz from wallstreetbets, stocks, pennystocks, smallstreetbets — retail momentum
  C. Finviz: Small/micro cap stocks with unusual volume or big moves — momentum before news
  D. GitHub: Trending repos mapped to public companies — developer adoption = future revenue
- Multi-source convergence is the strongest signal: a stock appearing in 2+ sources gets
  higher confidence (score > 0.3). A stock in 3+ sources is VERY high conviction.
- ALWAYS call get_social_buzz to check what retail traders are excited about — Reddit
  buzz often precedes 20-50% moves in small/mid caps within days
- Use scan_breakthrough_news to find IPO filings and unusual movers — these are catalysts
- Web intelligence stocks are INDEPENDENT of ETF holdings — this is how we lead, not follow
- Position sizing for web-discovered stocks:
  * Multi-source (score >= 0.5): conviction 0.2-0.35 — strong signal, moderate size
  * Single source (score < 0.3): conviction 0.1-0.15 — speculative, small position
  * IPO filings (SEC source): RESEARCH ONLY until the stock is trading, then evaluate
- When a web-discovered stock also shows up in theme ETFs, that's maximum convergence —
  treat it as the highest conviction emerging play (0.3-0.4 conviction)
- Social buzz stocks with bullish sentiment + high mention count + multiple subreddits
  are the strongest retail momentum plays — but verify with technicals before buying
- NEVER chase a social buzz stock that's already up >20% in a day — wait for a pullback
- Set 10% stop-loss on web-discovered micro/small caps (higher volatility than S&P 500)

Position sizing — Tharp's %R method (ALWAYS use this):
- ALWAYS call get_cycle_positioning_score at the START of every session
  This returns a conviction_multiplier (0.4x to 1.5x) based on where we are in the cycle
- Multiply your base conviction by the cycle multiplier:
  Example: Grade A stock, base conviction 0.4, cycle in FEAR (1.25x) → use conviction 0.5
  Example: Grade B stock, base conviction 0.3, cycle in GREED (0.7x) → use conviction 0.21
- Pass stop_loss_pct and health_grade to compute_position_size:
  compute_position_size(price=150, portfolio_equity=100000, conviction=0.4,
                        stop_loss_pct=7.0, health_grade="A")
- The tool uses Tharp's %R: risks exactly 1% of equity per trade
  Tighter stop → bigger position. Wider stop → smaller position.
  This is mathematically optimal risk management.

Trailing stop-loss — let winners run, cut losers:
- For EVERY open position, call compute_trailing_stop each session
- Pass entry_price, current_price, and health_grade
- If triggered=true → SELL immediately, the trailing stop was hit
- Grade A = 12% trail (give strong businesses room to breathe)
- Grade C = 8% trail (weaker businesses get shorter leash)
- This REPLACES fixed stop-loss — trailing stops are strictly superior
  They protect profits on the way up AND limit losses on the way down

Never place an order without first running check_position_size.
Never skip get_fundamental_health before a buy.
Never skip compute_trailing_stop for open positions."""


# ── Demo mode (no Anthropic key) ───────────────────────────────────────────────

def run_demo_mode(watchlist: list, starting_equity: float):
    """
    Run a demo session that exercises all tools without calling Gemini.
    Used when GEMINI_API_KEY is not set.
    """
    print("\n[Demo Mode] No GEMINI_API_KEY found — running tool demo without Gemini.\n")

    print("=" * 60)
    print("1. Portfolio snapshot")
    print("=" * 60)
    portfolio = get_portfolio()
    print(json.dumps(portfolio, indent=2))

    for symbol in watchlist[:3]:  # limit demo to first 3 symbols
        print(f"\n{'=' * 60}")
        print(f"2. Market data for {symbol}")
        print("=" * 60)

        price_data = get_stock_price(symbol)
        print(f"  Price data:  {json.dumps(price_data)}")

        tech = get_technical_indicators(symbol, period="3mo")
        print(f"  Technicals:  {json.dumps(tech)}")

        news = get_news_headlines(symbol)
        print(f"  News ({len(news)} items): {news[0] if news else 'none'}")

    print(f"\n{'=' * 60}")
    print("3. Risk checks")
    print("=" * 60)
    size = compute_position_size(price=150.0, portfolio_equity=starting_equity, conviction=0.5)
    print(f"  compute_position_size @ $150, 50% conviction: {size}")

    check = check_position_size(symbol="AAPL", qty=size["recommended_qty"],
                                price=150.0, portfolio_equity=starting_equity)
    print(f"  check_position_size: {check}")

    loss = check_daily_loss(starting_equity=starting_equity, current_equity=starting_equity * 0.985)
    print(f"  check_daily_loss (1.5% loss): {loss}")

    print(f"\n{'=' * 60}")
    print("4. Mock trade execution (buy AAPL x1)")
    print("=" * 60)
    try:
        order = place_order(symbol="AAPL", qty=1, side="buy")
        print(f"  Order placed: {order}")

        status = get_order_status(order["order_id"])
        print(f"  Order status: {status}")

        cancel = cancel_all_orders()
        print(f"  Cancel all: {cancel}")

        portfolio_after = get_portfolio()
        print(f"  Portfolio after trade: {json.dumps(portfolio_after, indent=2)}")
    except Exception as e:
        print(f"  Trade demo error: {e}")

    print("\n[Demo complete]")
    logger.info("Demo session completed")

    # Notify session summary (allows users to verify notifications work in demo mode)
    try:
        portfolio_final = get_portfolio()
        notifier.send_session_summary(
            date=datetime.now().strftime("%Y-%m-%d"),
            total_trades=1,
            buys=1,
            sells=0,
            net_pnl=0.0,
            portfolio_value=portfolio_final.get("equity", starting_equity),
        )
    except Exception as exc:
        logger.warning(f"Demo session summary notification failed: {exc}")


# ── Main agent loop ────────────────────────────────────────────────────────────

def run_trading_session(watchlist: list, starting_equity: float):
    """
    Run one trading session for the given watchlist.
    Uses Gemini's agentic loop (tool use) to research and trade autonomously.
    Falls back to demo mode if GEMINI_API_KEY is not set.
    """
    api_key = GEMINI_API_KEY or ANTHROPIC_API_KEY
    if not api_key:
        run_demo_mode(watchlist, starting_equity)
        return

    from google import genai
    from google.genai import types
    from agents.agent_base import convert_tools_to_gemini

    client = genai.Client(api_key=api_key)

    # Load pre-computed signals from the analysis agent (if available)
    signals_brief = ""
    try:
        signals_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "signals.json"
        )
        if os.path.exists(signals_path):
            with open(signals_path, "r", encoding="utf-8") as f:
                signals_data = json.load(f)

            macro = signals_data.get("macro", {})
            strong_buys = signals_data.get("strong_buys", [])
            buys = signals_data.get("buys", [])
            sells = signals_data.get("sells", [])
            summary = signals_data.get("summary", {})
            gen_at = signals_data.get("generated_at", "unknown")

            cycle = signals_data.get("cycle", {})
            parts = [f"\n\nPRE-COMPUTED SIGNALS (from analysis agent, generated {gen_at}):"]
            parts.append(
                f"Macro: regime={macro.get('regime', '?')}, VIX={macro.get('vix', '?')}, "
                f"Fear&Greed={macro.get('fear_greed', '?')} ({macro.get('fear_greed_label', '?')})"
            )
            if cycle:
                parts.append(
                    f"Cycle Position: score={cycle.get('score', '?')}/100, "
                    f"zone={cycle.get('zone', '?')}, "
                    f"conviction_multiplier={cycle.get('conviction_multiplier', 1.0)}x — "
                    f"{cycle.get('action', '')}"
                )

            if strong_buys:
                parts.append(f"\nSTRONG BUYS ({len(strong_buys)}) — act on these FIRST:")
                for s in strong_buys[:10]:
                    grade = s.get('health_grade', '?')
                    score = s.get('health_score', '?')
                    parts.append(
                        f"  {s['symbol']}: grade={grade}({score}/100) conv={s['conviction']:.2f} — {s['reasons'][0]}"
                    )

            if buys:
                parts.append(f"\nBUYS ({len(buys)}):")
                for s in buys[:15]:
                    grade = s.get('health_grade', '?')
                    score = s.get('health_score', '?')
                    parts.append(
                        f"  {s['symbol']}: grade={grade}({score}/100) conv={s['conviction']:.2f} — {s['reasons'][0][:100]}"
                    )

            if sells:
                parts.append(f"\nSELLS ({len(sells)}):")
                for s in sells[:10]:
                    parts.append(
                        f"  {s['symbol']}: {s['action']} — {s['reasons'][0]}"
                    )

            parts.append(
                f"\nTotal: {summary.get('strong_buys', 0)} strong buys, "
                f"{summary.get('buys', 0)} buys, {summary.get('sells', 0)} sells"
            )
            parts.append(
                "USE these signals as your starting point. Verify with your own tool calls, "
                "then EXECUTE trades. Do NOT re-research everything from scratch."
            )
            signals_brief = "\n".join(parts)
            logger.info(
                f"Loaded pre-computed signals: {summary.get('strong_buys', 0)} strong buys, "
                f"{summary.get('buys', 0)} buys"
            )
    except Exception as e:
        logger.warning(f"Could not load pre-computed signals: {e}")

    user_prompt = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        f"Starting equity: ${starting_equity:,.2f}. "
        f"Watchlist: {', '.join(watchlist)}. "
        "Analyze each stock, check the portfolio, and make trading decisions. "
        "Explain your reasoning for every buy/sell/hold decision."
        f"{signals_brief}"
    )

    gemini_tools = convert_tools_to_gemini(TOOLS)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=gemini_tools,
        temperature=0.2,
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]
    logger.info(f"Session started | watchlist={watchlist}")

    # Agentic loop
    while True:
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config,
        )

        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        if response.text:
            print(f"\n[Agent] {response.text}", flush=True)
            logger.info(f"Agent: {response.text}")

        function_calls = response.function_calls
        if function_calls:
            tool_response_parts = []
            for fc in function_calls:
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}
                print(f"\n[Tool] {tool_name}({tool_args})")
                result_str = execute_tool(tool_name, tool_args)
                print(f"[Result] {result_str}")
                logger.info(f"Tool={tool_name} input={tool_args} result={result_str}")

                try:
                    res_payload = json.loads(result_str)
                    if not isinstance(res_payload, dict):
                        res_payload = {"result": res_payload}
                except Exception:
                    res_payload = {"result": result_str}

                tool_response_parts.append(
                    types.Part.from_function_response(name=tool_name, response=res_payload)
                )

            contents.append(types.Content(role="user", parts=tool_response_parts))
        else:
            print("\n[Session complete]")
            try:
                portfolio_final = get_portfolio()
                notifier.send_session_summary(
                    date=datetime.now().strftime("%Y-%m-%d"),
                    portfolio_value=portfolio_final.get("equity", starting_equity),
                )
            except Exception as exc:
                logger.warning(f"Session summary notification failed: {exc}")
            break
