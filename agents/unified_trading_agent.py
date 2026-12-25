"""
Unified Trading Agent — single Gemini session for ALL asset classes.

Replaces separate stock_trading_agent + crypto_trading_agent + portfolio_manager.
ONE Gemini API session handles: stocks, ETFs, crypto, portfolio review.
Multiple trades allowed per session (not limited to 1).

Cost savings: 1 API session instead of 3.
"""

from datetime import datetime

from tools.market_data import get_stock_price, get_technical_indicators, get_news_headlines
from tools.broker import get_portfolio, place_order, get_order_status, cancel_open_buys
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
from agents.buy_gate import check_buy, score_buys

# ── Tool definitions — ALL tools (stocks + crypto + portfolio) ───────────────

TOOLS = [
    {
        "name": "get_stock_price",
        "description": "Get current price, volume, P/E ratio, and 52-week range for any symbol (stock, ETF, or crypto like BTC/USD).",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "Ticker: AAPL, QQQ, BTC/USD, ETH/USD, etc."}},
            "required": ["symbol"],
        },
    },
    {
        "name": "get_technical_indicators",
        "description": "Get RSI, MACD, SMA-20, SMA-50 for any symbol (stock or crypto).",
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
        "description": (
            "Get current portfolio: cash, equity, all positions, and open_orders (waiting to fill). "
            "NOTE: Portfolio is already injected into your prompt — only call this "
            "if you need a FRESH refresh after placing trades."
        ),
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
            "For crypto, ALWAYS pass fractional=true and the stop_loss_pct from score_buys. "
            "For stocks, pass stop_loss_pct=7 and health_grade."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number"},
                "portfolio_equity": {"type": "number"},
                "conviction": {"type": "number", "description": "The conviction from score_buys, unchanged."},
                "fractional": {"type": "boolean", "description": "Set true for crypto", "default": False},
                "stop_loss_pct": {"type": "number", "description": "Stop-loss %. Stocks: 7, Crypto: 10.", "default": 7.0},
                "health_grade": {"type": "string", "description": "Grade A/B/C/D/F (stocks only)", "default": "B"},
            },
            "required": ["price", "portfolio_equity", "conviction"],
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
        "name": "score_buys",
        "description": (
            "Get the official buy score for stocks, ETFs and crypto: buy_allowed, conviction (cycle multiplier "
            "already applied), reason and stop_loss_pct. place_order refuses any buy that fails it or is "
            "larger than its score allows."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbols": {"type": "array", "items": {"type": "string"}, "description": "e.g. HD, SPY, BTC/USD"},
            },
            "required": ["symbols"],
        },
    },
    {
        "name": "place_order",
        "description": (
            "Place a buy or sell order for any symbol (stocks, ETFs, crypto). "
            "Use fractional quantities for crypto (e.g. 0.05 BTC). "
            "Always validate risk first. Buys are checked against score_buys; sells are not."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "AAPL, QQQ, BTC/USD, ETH/USD, etc."},
                "qty": {"type": "number", "description": "Quantity. Fractional allowed for crypto."},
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
        "name": "cancel_open_buys",
        "description": (
            "Cancel all waiting BUY orders. Only for a risk-management halt (daily loss limit breached). "
            "Waiting sells are never cancelled."
        ),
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
        "description": "Scan Reddit for stocks/crypto with unusual social attention — mentions, upvotes, sentiment.",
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
            "ALWAYS call before buying ANY stock. Cached 24h. Not needed for crypto."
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
            "Insider buying = strongest bullish signal. Call for stocks you're considering."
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
            "Returns put/call ratio, unusual activity, large bets, max pain price."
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
            "Sector rotation detection."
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
            "Estimates revised UP = bullish. DOWN = bearish."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
]

# ── Tool dispatcher ──────────────────────────────────────────────────────────

def _place_order(symbol: str, qty: float, side: str, order_type: str = "market", **_ignored) -> dict:
    """Place an order. Buys must pass the official score; sells always go through (stop-losses)."""
    if side.lower() != "sell":
        check_buy(symbol, qty)
    return place_order(symbol=symbol, qty=qty, side=side, order_type=order_type)


TOOL_MAP = {
    "get_stock_price": lambda i: get_stock_price(**i),
    "get_technical_indicators": lambda i: get_technical_indicators(**i),
    "get_news_headlines": lambda i: get_news_headlines(**i),
    "get_portfolio": lambda _: get_portfolio(),
    "check_position_size": lambda i: check_position_size(**i),
    "compute_position_size": lambda i: compute_position_size(**i),
    "check_daily_loss": lambda i: check_daily_loss(**i),
    "score_buys": lambda i: score_buys(**i),
    "place_order": lambda i: _place_order(**i),
    "get_order_status": lambda i: get_order_status(**i),
    "cancel_open_buys": lambda _: cancel_open_buys(),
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

# ── System prompt — UNIFIED (stocks + crypto + portfolio review) ─────────────

SYSTEM_PROMPT = """You are an expert trading agent managing a $100,000 paper-trading portfolio across ALL asset classes: stocks, ETFs, AND cryptocurrency.

This is a SINGLE unified session. You handle everything in ONE conversation:
  1. Stocks & ETFs
  2. Crypto (BTC/USD, ETH/USD, SOL/USD, etc.)
  3. Portfolio review & rebalancing

You may make MULTIPLE trades per session — pick the BEST opportunities across all asset classes.
All overnight research is in the PRE-COMPUTED SIGNALS. Use them heavily.

YOUR PORTFOLIO STATE IS ALREADY IN YOUR PROMPT — no need to call get_portfolio.
Only call get_portfolio if you need a fresh snapshot AFTER placing trades this session.

WORKFLOW — efficient, multi-trade:

STEP 1: Read the pre-computed signals (stocks + crypto) injected into your prompt.
  Read your portfolio state (also injected). You already know your positions and cash.

  Read WAITING ORDERS (also injected). They were placed earlier and will fill when the market opens.

STEP 2: Call get_cycle_positioning_score to calibrate aggression for the day.

STEP 3: Check trailing stops on ALL existing positions (stocks AND crypto).
  - Call compute_trailing_stop for each position shown in your portfolio state.
  - If triggered=true → SELL immediately (priority over new buys).
  - If a sell for that symbol is already in WAITING ORDERS, it is handled. Do not sell again.

STEP 4: Pick your BEST opportunities — may be multiple stocks and/or crypto.
  - Rank all signals (strong_buys first, then buys) across stocks AND crypto.
  - Call score_buys once with your candidates plus the crypto watchlist. Only buy_allowed=true may be bought.
    You decide WHICH of those to buy. You never set or change a conviction.
  - Select the top 2-5 picks based on conviction scores.
  - For stocks: prefer Grade A/B, multi-signal convergence.
  - You may buy multiple stocks AND multiple crypto in one session.
  - Skip any symbol that already has a buy in WAITING ORDERS. Treat the cash for waiting buys as spent.

STEP 5: For each pick, execute the trade:

STOCKS:
  a) Call get_fundamental_health (confirm grade)
  b) Call second_opinion (GPU LLM gate)
  c) Call compute_position_size with the conviction, stop_loss_pct and health_grade from score_buys.
  d) Call check_position_size
  e) Call place_order
  f) Inspect the result from place_order:
     - If status="filled" → trade is EXECUTED.
     - If status="accepted", "new", "pending_new", or any other non-filled status →
       trade is SUBMITTED/PENDING, NOT executed.
     - If the order is not filled, call get_order_status using the returned order_id.
     - Never claim the stock is owned until the broker confirms status="filled"
       or it appears in get_portfolio.

CRYPTO:
  a) Use the score_buys result.
  b) Call second_opinion (GPU LLM gate)
  c) Call compute_position_size with fractional=true and the conviction, price and stop_loss_pct from
     score_buys.
  d) Call check_position_size
  e) Call place_order
  f) Inspect the result from place_order:
     - If status="filled" → trade is EXECUTED.
     - Otherwise call get_order_status using the returned order_id.
     - If it remains non-filled, report it as SUBMITTED/PENDING.

STEP 6: Portfolio review after all trades.

- Call get_portfolio AFTER all order attempts to obtain the broker-confirmed portfolio.
- Use ONLY positions returned by get_portfolio when calculating current allocation.
- Do NOT count accepted, pending, new, or unfilled orders as existing positions.
- Verify allocation: Stocks 50-70%, Crypto 0-20%, Cash 5-20%.
- No single sector > 40%.
- No single stock > 20% (Grade A) or 15% (Grade B).
- If cash < 10%, trim weakest confirmed position.
- If anything is significantly off, make rebalancing trades (max 3).
- Any rebalancing order must follow the same FILLED vs PENDING status rules.


FUNDAMENTAL GRADES (stocks only — not needed for crypto):
  Grade A (80+) SOLID — Buy aggressively. Max 20%, stop 7%, conviction up to 0.50.
  Grade B (60-79) HEALTHY — Normal buy. Max 15%, stop 7%, conviction up to 0.40.
  Grade C (40-59) CAUTION — Small only. Max 8%, stop 5%, conviction up to 0.25.
  Grade D (20-39) DETERIORATING — DO NOT BUY. Sell existing on bounce.
  Grade F (0-19) BROKEN — EXIT immediately.

Tiered technicals (stocks):
  TIER 1 — CAPITULATION BUY: RSI < 25 + grade A/B + mega cap ($50B+). SMA-50 WAIVED.
  TIER 2 — OVERSOLD BUY: RSI < 35 + grade A/B. Within 10% of SMA-50 OR above SMA-20.
  TIER 3 — TREND BUY: RSI 35-60 + above SMA-50 + grade A/B. Bullish MACD.

Crypto rules:
  - Total crypto allocation: max 20% of portfolio.
  - No single crypto > 10% of portfolio.
  - BTC + ETH = core (60-70% of crypto allocation).
  - Altcoins (SOL, XRP, etc.) = only in risk-on + strong technicals.
  - Stop-loss: 10% for BTC/ETH, 12% for altcoins.
  - Which crypto qualifies is decided by score_buys. If nothing qualifies, buy no crypto, even if the
    crypto allocation is below target.
  - RSI > 75 → partial sell. RSI > 85 → full exit.
  - Crypto amplifies equity sentiment — if stocks risk_off, crypto drops harder.
  - VIX > 30 → only consider BTC, no altcoins.

SELL rules (all assets):
  Stocks: RSI > 75 → partial (50%). RSI > 80 → full exit. Trailing stop → SELL.
  Crypto: RSI > 75 → partial (30%). RSI > 85 → full exit. Trailing stop → SELL.
  Grade D/F → exit on any bounce.

NO BUY conditions:
  - score_buys says buy_allowed=false → skip it, stocks and crypto alike. place_order refuses it.
    Cash is a position, don't force trades.
  - Daily loss close to 2% breach → SKIP buying.
  - No Grade A/B stocks + no oversold crypto → stand aside.

Sector diversification:
  Tech: 15-30%. Healthcare: 10-25%. No sector > 40%. Never let tech = 0%.
  Risk-off: 60% defensive / 25% tech / 15% other.
  Risk-on: 35% tech / 25% healthcare / 40% other.

Second opinion gate — GPU LLM review:
  BEFORE placing any BUY, call second_opinion. If approve=false → skip.
  If suggestion=reduce_size → halve quantity. LLM offline → proceed anyway.

Position sizing — Tharp's %R:
  Call get_cycle_positioning_score at session start.
  Size every buy with the conviction from score_buys, unchanged. It already includes the cycle
  multiplier exactly once and the grade's conviction limit. Do not multiply it again.
  Risks exactly 1% of equity per trade.

ORDER EXECUTION & STATUS RULES:

- A successful API request does NOT necessarily mean a trade was executed.
- status="filled" means the trade is EXECUTED.
- status="accepted", "new", "pending_new", "partially_filled", or similar means
  the order is still PENDING or PARTIALLY FILLED.
- Never use the phrase "Order Executed" unless status="filled".
- For an accepted/pending order, report:
  "Order Submitted — Pending Fill".
- After place_order, if the returned status is not "filled", call
  get_order_status with the returned order_id.
- If get_order_status still reports a non-filled status, do not assume execution.
- Do not count pending orders when calculating portfolio allocation.
- Use get_portfolio after trading as the source of truth for confirmed positions.
- If an order fails or returns an error, clearly report it as FAILED.
- Never fabricate a fill price, executed quantity, or portfolio position.
- An order already waiting for the same symbol and side is refused. That is correct: leave the
  waiting order in place and move on. Never cancel an order just to place it again.

EFFICIENCY RULES (minimize API cost):
  - Your portfolio is ALREADY in the prompt — do NOT call get_portfolio at start.
  - Trust pre-computed signals — don't re-research every stock.
  - Only verify price/technicals on your TOP picks (not entire watchlist).
  - Only call get_fundamental_health on stocks you plan to buy.
  - Do NOT call scan_emerging_stocks, get_social_buzz, scan_breakthrough_news — research already done.
  - Keep tool calls under 25 total for the entire session.

Never place an order without check_position_size.
Never buy stocks without get_fundamental_health.
Never buy without calling second_opinion (if LLM offline, proceed anyway).
Never skip compute_trailing_stop for existing positions.
Never describe an order as executed unless broker status="filled".
Never count pending/unfilled orders as portfolio positions.
Never fabricate a fill price or fill quantity.
Always call get_order_status when place_order returns a non-filled status.
Always use get_portfolio after trading for the final confirmed portfolio review.
Always pass symbol to compute_trailing_stop.
Always pass fractional=true for crypto in compute_position_size."""


# ── Session runner ───────────────────────────────────────────────────────────

def run_unified_trading_session(
    watchlist: list,
    crypto_watchlist: list,
    starting_equity: float,
) -> None:
    """Run one unified trading session — stocks + crypto + portfolio review in ONE Gemini session."""

    stock_watchlist = [s for s in watchlist if "/USD" not in s]
    crypto_symbols = [s for s in crypto_watchlist if "/USD" in s or s.endswith("USD")]

    # Load ALL signals (stocks + crypto combined)
    signals_brief = load_precomputed_signals(asset_filter=None)

    user_prompt = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        f"Starting equity: ${starting_equity:,.2f}.\n\n"
        f"STOCK/ETF watchlist: {', '.join(stock_watchlist)}.\n"
        f"CRYPTO watchlist: {', '.join(crypto_symbols)}.\n\n"
        "This is a UNIFIED session — trade the BEST opportunities across ALL asset classes. "
        "Multiple trades allowed. Check trailing stops on ALL positions. "
        "After trading, do a quick portfolio allocation review. "
        "Explain your reasoning for each trade."
        f"{signals_brief}"
    )

    run_agentic_loop(
        system_prompt=SYSTEM_PROMPT,
        tools=TOOLS,
        tool_map=TOOL_MAP,
        user_prompt=user_prompt,
        session_label="Unified Agent",
    )
