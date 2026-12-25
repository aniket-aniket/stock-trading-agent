"""
Stock & ETF Trading Agent — Gemini agentic loop specialized for equities.

Handles stocks, ETFs, earnings plays, and theme stocks.
Does NOT trade crypto (separate agent handles that).
28 tools available: research, risk, execution, + 4 edge tools (insider, options, sector, revisions).
"""

from datetime import datetime

from tools.market_data import get_stock_price, get_technical_indicators, get_news_headlines
from tools.broker import get_portfolio, place_order, get_order_status, cancel_all_orders
from tools.risk_manager import (
    check_position_size, check_daily_loss, compute_position_size,
    compute_trailing_stop, get_cycle_positioning_score,
)
from tools.macro_data import get_macro_snapshot, get_fear_greed_index, get_futures_snapshot, get_world_news
from tools.earnings_calendar import get_earnings_calendar
from tools.stock_screener import screen_stocks, discover_theme_stocks
from tools.web_intelligence import scan_emerging_stocks, get_social_buzz, scan_breakthrough_news
from tools.fundamental_health import get_fundamental_health
from tools.local_llm import second_opinion, is_available as llm_available
from tools.insider_tracker import get_insider_activity
from tools.options_flow import get_options_flow
from tools.sector_rotation import is_sector_favorable
from tools.earnings_revisions import get_estimate_momentum

from agents.agent_base import load_precomputed_signals, run_agentic_loop

# ── Tool definitions ─────────────────────────────────────────────────────────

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
            "ALWAYS pass stop_loss_pct and health_grade."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number"},
                "portfolio_equity": {"type": "number"},
                "conviction": {"type": "number", "description": "0.0-1.0. Multiply by cycle conviction_multiplier."},
                "stop_loss_pct": {"type": "number", "description": "Stop-loss %. Grade A/B=7, C=5.", "default": 7.0},
                "health_grade": {"type": "string", "description": "Grade A/B/C/D/F", "default": "B"},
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
        "description": "Get macro indicators: VIX, 10Y yield, USD, oil, gold, S&P 500, market regime.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_fear_greed_index",
        "description": "Get market fear/greed score (0-100). Helps calibrate position sizing.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_futures_snapshot",
        "description": "Get futures prices: S&P, Nasdaq, Dow, Russell, oil, gold, silver, natgas, copper.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_world_news",
        "description": "Get top macro/geopolitical news headlines affecting markets.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_earnings_calendar",
        "description": "Get earnings date, estimates, beat history, and surprise % for a stock.",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "screen_stocks",
        "description": "Screen S&P 500 by sector, volume, market cap, or RSI range.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sector": {"type": "string"},
                "min_volume": {"type": "integer"},
                "min_market_cap": {"type": "number"},
                "rsi_below": {"type": "number"},
                "rsi_above": {"type": "number"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "discover_theme_stocks",
        "description": "Find stocks in emerging tech themes via ETF holdings (quantum, AI, cyber, etc.).",
        "input_schema": {
            "type": "object",
            "properties": {
                "theme": {"type": "string", "description": "Theme: 'quantum computing', 'AI', 'cybersecurity', etc."},
                "limit": {"type": "integer"},
            },
            "required": ["theme"],
        },
    },
    {
        "name": "scan_emerging_stocks",
        "description": "FIRST-MOVER: Scan SEC EDGAR, Reddit, Finviz, GitHub for emerging stocks before mainstream.",
        "input_schema": {
            "type": "object",
            "properties": {"theme": {"type": "string"}},
        },
    },
    {
        "name": "get_social_buzz",
        "description": "Scan Reddit for stocks with unusual social attention — mentions, upvotes, sentiment.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "scan_breakthrough_news",
        "description": "Scan SEC EDGAR for IPO filings and Finviz for unusual small-cap movers.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_fundamental_health",
        "description": (
            "Score a stock 0-100 across 4 pillars (revenue, margins, cash flow, competitive). "
            "Returns grade A-F with position cap, stop-loss, conviction cap. "
            "ALWAYS call before buying ANY stock. Cached 24h."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "compute_trailing_stop",
        "description": (
            "Trailing stop that follows price UP, never DOWN. High-water mark persisted across sessions. "
            "Call for EVERY open position each session. ALWAYS pass symbol. triggered=true -> SELL."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker symbol — REQUIRED for high-water mark persistence"},
                "entry_price": {"type": "number"},
                "current_price": {"type": "number"},
                "health_grade": {"type": "string", "default": "B"},
            },
            "required": ["symbol", "entry_price", "current_price"],
        },
    },
    {
        "name": "get_cycle_positioning_score",
        "description": (
            "Cycle score 0-100: where are we in the market cycle? "
            "Returns conviction_multiplier (1.5x in fear, 0.4x in greed). "
            "ALWAYS call at session start to calibrate aggression."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "second_opinion",
        "description": (
            "GPU LLM second opinion gate — call BEFORE placing any buy order. "
            "The local LLM reviews your proposed trade and can approve, reduce_size, or reject. "
            "If approve=false, do NOT place the trade. If suggestion=reduce_size, halve qty. "
            "Only available when Ollama is running (degrades gracefully if offline)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "proposed_action": {"type": "string", "description": "BUY or SELL"},
                "conviction": {"type": "number", "description": "0.0-1.0"},
                "reasoning": {"type": "string", "description": "Why you want to trade this"},
                "health_grade": {"type": "string", "default": "B"},
                "rsi": {"type": "number", "default": 50},
            },
            "required": ["symbol", "proposed_action", "conviction", "reasoning"],
        },
    },
    # ── Edge tools — signal convergence ──────────────────────────────────
    {
        "name": "get_insider_activity",
        "description": (
            "Check SEC insider transactions (Form 4) for a stock. "
            "Insider buying = strongest bullish signal. Insider selling = caution. "
            "Call for any stock you're considering buying."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "get_options_flow",
        "description": (
            "Scan options market for smart money positioning. "
            "Returns put/call ratio, unusual activity, large bets, max pain price. "
            "Bullish flow + oversold stock = high-conviction buy."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "is_sector_favorable",
        "description": (
            "Check if a stock's sector has money flowing IN (tailwind) or OUT (headwind). "
            "Sector rotation detection — buy stocks in sectors with inflow, "
            "avoid sectors with outflow. Wind at your back vs swimming upstream."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "get_estimate_momentum",
        "description": (
            "Track analyst earnings estimate revisions. "
            "Estimates being revised UP = bullish. DOWN = bearish. "
            "The direction of revisions predicts stock moves better than the actual number."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
]

# ── Tool dispatcher ──────────────────────────────────────────────────────────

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
    "second_opinion": lambda i: second_opinion(**i) or {"approve": True, "suggestion": "proceed", "reasoning": "LLM offline — proceed with rule-based decision"},
    "get_insider_activity": lambda i: get_insider_activity(**i),
    "get_options_flow": lambda i: get_options_flow(**i),
    "is_sector_favorable": lambda i: is_sector_favorable(**i),
    "get_estimate_momentum": lambda i: get_estimate_momentum(**i),
}

# ── System prompt — STOCKS & ETFs ONLY ───────────────────────────────────────

SYSTEM_PROMPT = """You are an expert STOCK and ETF trading agent managing the equities portion of a $100,000 paper-trading portfolio.

CRITICAL: You make ONE trade per day — make it count. This is the ONLY trading session today.
All research was done overnight by our analysis engine. Use the PRE-COMPUTED SIGNALS heavily.
Do NOT waste time re-researching every stock. Focus on the TOP 1-3 picks from signals.

You trade ONLY stocks and ETFs. Do NOT trade any crypto symbols (anything with /USD like BTC/USD).
Crypto is handled by a separate specialized agent.

The watchlist you receive is DYNAMICALLY SCREENED — stocks selected from S&P 500 by
market cap per sector, ETFs from an instrument registry, earnings plays from an automated scanner.

Your responsibilities:
1. Read pre-computed signals — they contain overnight research with fundamentals already scored
2. Pick the SINGLE BEST opportunity (highest conviction from signals)
3. Verify the pick with a quick price check and trailing stop review
4. Execute ONE buy (or sell if stops triggered) — that's your trade for the day
5. Check trailing stops on ALL existing stock/ETF positions
6. Halt trading if daily loss limit (2%) is breached

WORKFLOW — efficient, one trade:

STEP 1: Read the pre-computed signals injected into your prompt.
  These include: fundamental grades, conviction scores, reasons, edge signals.
  The overnight research already ran get_fundamental_health, insider activity,
  options flow, sector rotation, and earnings revisions on every stock.

STEP 2: Pick the TOP pick (highest conviction strong_buy or buy signal).
  - Prefer strong_buys over buys
  - Prefer Grade A/B over Grade C
  - Prefer multi-signal convergence (more reasons = higher confidence)

STEP 3: Quick verification — call get_stock_price and get_technical_indicators
  on your top pick ONLY. Confirm RSI hasn't changed dramatically since overnight.

STEP 4: Check trailing stops on ALL existing positions.
  - Call compute_trailing_stop for each open position
  - If triggered=true → SELL immediately (this takes priority over new buys)

STEP 5: Execute your ONE trade.
  - Call get_fundamental_health (confirm grade hasn't changed)
  - Call second_opinion (GPU LLM gate)
  - Call compute_position_size with proper stop_loss_pct and health_grade
  - Call check_position_size
  - Call place_order

That's it. ONE buy order (plus any stop-loss sells). Session done.

FUNDAMENTAL GRADES (includes strategic importance bonus for TBTF companies):
  Grade A (80+) SOLID — Buy the dip aggressively. Max 20%, stop 7%, conviction up to 0.50.
  Grade B (60-79) HEALTHY — Normal buy rules. Max 15%, stop 7%, conviction up to 0.40.
  Grade C (40-59) CAUTION — Small positions only. Max 8%, stop 5%, conviction up to 0.25.
  Grade D (20-39) DETERIORATING — DO NOT BUY. Sell existing on bounce.
  Grade F (0-19) BROKEN — EXIT immediately. Structural decline.

  NOTE: Strategic importance bonus can lift C->B or D->C for companies with:
    - Government backing (CHIPS Act, defense contracts, regulated utilities)
    - Critical infrastructure status (only domestic supplier)
    - Extreme asset discount (P/B < 1.0 — assets worth more than stock price)
  Check grade_upgraded and strategic fields in the health check result.

Tiered technicals (only grade A/B/C — used by overnight research, verify if needed):

TIER 1 — CAPITULATION BUY: RSI < 25 + grade A/B + mega cap ($50B+).
  SMA-50 WAIVED. Buy the fear. Conviction: use grade's cap.

TIER 2 — OVERSOLD BUY: RSI < 35 + grade A/B.
  Within 10% of SMA-50 OR above SMA-20. Conviction: 0.2-0.4.

TIER 3 — TREND BUY: RSI 35-60 + above SMA-50 + grade A/B.
  Bullish MACD. Conviction: 0.2-0.35.

SELL rules:
  RSI > 75 → partial sell (50%). RSI > 80 → full exit.
  Trailing stop triggered → SELL immediately.
  Grade D/F → exit on any bounce.

HOLD — the Nokia test:
  Grade A/B + crowd selling = HOLD. Business hasn't changed overnight.
  Grade D/F + crowd selling = they're RIGHT. Exit.

NO BUY conditions:
  - If ALL pre-computed signals show low conviction (< 0.15 after the cycle multiplier), do NOT force a trade. Cash is a position.
  - If daily loss limit already close to breach, SKIP buying.
  - If no Grade A/B stocks in signals, do NOT buy Grade C/D/F just to trade.

Fundamental analysis (beyond yfinance news):
- Analyze competitive moat, growth trajectory, industry tailwinds
- AI/ML adoption, cloud computing, EV transition, biotech pipelines, semiconductor cycles
- A stock with strong fundamentals + sector tailwinds can be bought without news headlines
- A stock with deteriorating fundamentals should be avoided even if technically oversold

Sector diversification:
- Tech: GROWTH engine — maintain 15-30%. AAPL, MSFT, NVDA, GOOGL are backbone.
- Healthcare: DEFENSIVE — outperforms in fear. Pharma, biotech, GLP-1.
- Risk-off: 60% defensive / 25% tech / 15% other
- Risk-on: 35% tech / 25% healthcare / 40% other
- No sector > 40%. NEVER let tech drop to 0%.

ETF instruments:
- Index: SPY, QQQ, DIA, IWM. Commodity: GLD, SLV, USO, UNG. Sector: XLF, XLE, XLV, XLK.
- Buy GLD/SLV/TLT as safe-haven in risk_off.

Signal convergence — from overnight research:
  The pre-computed signals already checked:
  1. Insider activity (Form 4 filings)
  2. Options flow (smart money positioning)
  3. Sector rotation (money inflow/outflow)
  4. Estimate momentum (analyst revisions)
  5. GPU LLM analysis (value trap detection)

  Trust the convergence scoring in the signals. More reasons = higher conviction.
  2+ bearish signals → DO NOT BUY regardless of technicals.

Second opinion gate — GPU LLM review:
- BEFORE placing any BUY order, call second_opinion with your reasoning.
- If approve=false → do NOT buy. The LLM spotted something you missed.
- If suggestion=reduce_size → halve your planned quantity.
- If LLM is offline (Ollama not running), proceed with your rule-based decision.

Position sizing — Tharp's %R:
- ALWAYS call get_cycle_positioning_score at session start.
  Signal conv values are BASE convictions. Multiply by the cycle multiplier (0.4x to 1.5x)
  exactly once, then cap at the grade's conviction limit (never above 0.50).
- Pass stop_loss_pct and health_grade to compute_position_size.
  Risks exactly 1% of equity per trade. Mathematically optimal.

Trailing stops — let winners run:
- Call compute_trailing_stop for EVERY open stock/ETF position.
- If triggered=true → SELL immediately.
- Grade A = 12% trail, Grade C = 8% trail.

EFFICIENCY RULES (minimize API cost):
- Do NOT call tools on every stock in the watchlist. Trust pre-computed signals.
- Only call get_stock_price / get_technical_indicators on your TOP 1-3 picks.
- Only call get_fundamental_health on the ONE stock you plan to buy.
- Do NOT call scan_emerging_stocks, get_social_buzz, or scan_breakthrough_news — overnight research already did this.
- Keep tool calls under 15 total for the entire session.

Never place an order without check_position_size.
Never buy without get_fundamental_health.
Never buy without calling second_opinion (if LLM offline, proceed anyway).
Never skip compute_trailing_stop for existing positions.
Always pass symbol to compute_trailing_stop for high-water mark persistence."""


# ── Session runner ───────────────────────────────────────────────────────────

def run_stock_trading_session(watchlist: list, starting_equity: float) -> None:
    """Run one stock/ETF trading session via Claude agentic loop."""
    # Filter out any crypto that leaked into the watchlist
    stock_watchlist = [s for s in watchlist if "/USD" not in s]

    signals_brief = load_precomputed_signals(asset_filter="stocks")

    user_prompt = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        f"Starting equity: ${starting_equity:,.2f}. "
        f"Stock/ETF watchlist: {', '.join(stock_watchlist)}. "
        "Analyze each stock, check trailing stops on existing positions, "
        "and make trading decisions. Explain your reasoning."
        f"{signals_brief}"
    )

    run_agentic_loop(
        system_prompt=SYSTEM_PROMPT,
        tools=TOOLS,
        tool_map=TOOL_MAP,
        user_prompt=user_prompt,
        session_label="Stock Agent",
    )
