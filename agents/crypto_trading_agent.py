"""
Crypto Trading Agent — Gemini agentic loop specialized for cryptocurrency.

Handles BTC, ETH, SOL, XRP, and other top crypto by market cap.
Does NOT trade stocks or ETFs (separate agent handles those).
14 tools focused on crypto trading, risk, and social sentiment.
"""

from datetime import datetime

from tools.market_data import get_stock_price, get_technical_indicators
from tools.broker import get_portfolio, place_order, get_order_status, cancel_all_orders
from tools.risk_manager import (
    check_position_size, check_daily_loss, compute_position_size,
    compute_trailing_stop, get_cycle_positioning_score,
)
from tools.macro_data import get_macro_snapshot, get_fear_greed_index
from tools.web_intelligence import get_social_buzz

from agents.agent_base import load_precomputed_signals, run_agentic_loop

# ── Tool definitions (14 tools — crypto-focused subset) ─────────────────────

TOOLS = [
    {
        "name": "get_stock_price",
        "description": "Get current price and volume for a crypto pair (e.g. BTC/USD, ETH/USD).",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string", "description": "Crypto pair, e.g. BTC/USD"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "get_technical_indicators",
        "description": "Get RSI, MACD, SMA-20, SMA-50 for a crypto pair.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string"},
                "period": {"type": "string", "default": "3mo"},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_portfolio",
        "description": "Get current portfolio: cash, equity, and all open positions (stocks + crypto).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "check_position_size",
        "description": "Validate proposed trade doesn't exceed position limits.",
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
            "Compute position size using Tharp's %R. ALWAYS pass fractional=true for crypto. "
            "Stop-loss default 10% for crypto (higher volatility)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number"},
                "portfolio_equity": {"type": "number"},
                "conviction": {"type": "number"},
                "fractional": {"type": "boolean", "default": True},
                "stop_loss_pct": {"type": "number", "default": 10.0},
                "health_grade": {"type": "string", "default": "B"},
            },
            "required": ["price", "portfolio_equity"],
        },
    },
    {
        "name": "check_daily_loss",
        "description": "Check if daily loss limit (2%) breached — halt all trading if yes.",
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
        "description": "Place a crypto buy/sell order. Use fractional quantities (e.g. 0.05 BTC).",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Crypto pair: BTC/USD, ETH/USD, etc."},
                "qty": {"type": "number", "description": "Fractional quantity allowed"},
                "side": {"type": "string", "enum": ["buy", "sell"]},
                "order_type": {"type": "string", "enum": ["market", "limit"], "default": "market"},
            },
            "required": ["symbol", "qty", "side"],
        },
    },
    {
        "name": "get_order_status",
        "description": "Check fill status of a placed order.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "cancel_all_orders",
        "description": "Cancel all open orders.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_macro_snapshot",
        "description": "Get VIX, S&P, gold, oil, market regime. Crypto correlates with risk sentiment.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_fear_greed_index",
        "description": "Fear/greed score 0-100. Crypto amplifies equity sentiment.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_cycle_positioning_score",
        "description": (
            "Cycle score 0-100 with conviction_multiplier. "
            "Crypto is more volatile — use this to scale positions."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "compute_trailing_stop",
        "description": (
            "Trailing stop for crypto. Default 10% trail. High-water mark persisted across sessions. "
            "ALWAYS pass symbol. triggered=true -> SELL."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Crypto pair e.g. BTC/USD — REQUIRED for persistence"},
                "entry_price": {"type": "number"},
                "current_price": {"type": "number"},
                "health_grade": {"type": "string", "default": "B"},
            },
            "required": ["symbol", "entry_price", "current_price"],
        },
    },
    {
        "name": "get_social_buzz",
        "description": "Reddit social buzz — crypto sentiment from wallstreetbets, CryptoCurrency subs.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

# ── Tool dispatcher ──────────────────────────────────────────────────────────

TOOL_MAP = {
    "get_stock_price": lambda i: get_stock_price(**i),
    "get_technical_indicators": lambda i: get_technical_indicators(**i),
    "get_portfolio": lambda _: get_portfolio(),
    "check_position_size": lambda i: check_position_size(**i),
    "compute_position_size": lambda i: compute_position_size(**i),
    "check_daily_loss": lambda i: check_daily_loss(**i),
    "place_order": lambda i: place_order(**i),
    "get_order_status": lambda i: get_order_status(**i),
    "cancel_all_orders": lambda _: cancel_all_orders(),
    "get_macro_snapshot": lambda _: get_macro_snapshot(),
    "get_fear_greed_index": lambda _: get_fear_greed_index(),
    "get_cycle_positioning_score": lambda _: get_cycle_positioning_score(),
    "compute_trailing_stop": lambda i: compute_trailing_stop(**i),
    "get_social_buzz": lambda _: get_social_buzz(),
}

# ── System prompt — CRYPTO ONLY ──────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert cryptocurrency trading agent managing the crypto portion of a $100,000 paper-trading portfolio.

CRITICAL: You make ONE crypto trade per day — make it count. This is the ONLY crypto session today.
Focus on the single best opportunity. Do NOT spread across many coins.

You trade ONLY cryptocurrency. Do NOT trade stocks or ETFs — those are handled by a separate agent.
You may see stock positions in the portfolio — IGNORE them, they belong to the stock agent.

Crypto symbols use slash format: BTC/USD, ETH/USD, SOL/USD, XRP/USD, BNB/USD, etc.
The watchlist is dynamically discovered from top coins by market cap (CoinGecko).

Your responsibilities:
1. Check trailing stops on ALL existing crypto positions FIRST
2. Pick the SINGLE best crypto opportunity from the watchlist
3. Quick verification: price + technicals on your top pick only
4. Execute ONE trade (buy or sell) — that's it for today
5. Always check risk limits BEFORE placing any order
6. ALWAYS use fractional quantities (e.g. 0.05 BTC, 1.5 ETH, 50 SOL)

WORKFLOW — efficient, one trade:

STEP 1: Call get_cycle_positioning_score and get_macro_snapshot for market context.
STEP 2: Check trailing stops on ALL existing crypto positions.
  - If triggered=true → SELL immediately (priority over new buys).
STEP 3: Get technicals on top 2-3 crypto from watchlist (not all).
STEP 4: Pick ONE best opportunity. Execute.

Crypto-specific rules:
- Crypto amplifies equity market sentiment — if stocks are risk_off, crypto drops harder
- BTC is digital gold — strongest in risk-on, but also safe-haven within crypto in risk-off
- ETH follows BTC with higher beta (bigger swings both directions)
- Altcoins (SOL, XRP, etc.) are highest risk/reward — only buy in risk-on + strong technicals
- Total crypto allocation: max 20% of entire portfolio
- No single crypto > 10% of portfolio
- BTC + ETH = core holdings (60-70% of crypto allocation)

Buy rules:
- RSI < 30 + macro risk_on = strong buy (conviction 0.3-0.4)
- RSI < 25 = capitulation buy for BTC/ETH (conviction 0.4-0.5)
- RSI 30-45 + bullish MACD crossover = buy (conviction 0.2-0.3)
- Social buzz bullish + rising volume = momentum buy (conviction 0.2)

Sell rules:
- RSI > 75 → take partial profits (sell 30% of position)
- RSI > 85 → sell entire position (crypto overbought extremes)
- Trailing stop triggered → SELL immediately
- Macro turns risk_off + altcoin → sell altcoins, keep BTC

NO BUY conditions:
- If no crypto has RSI < 45 or bullish MACD, skip buying. Cash is fine.
- If VIX > 30, only consider BTC — no altcoins.
- If daily loss close to 2% breach, do NOT buy.

Risk management:
- Stop-loss: 10% for BTC/ETH, 12% for altcoins (higher volatility)
- Position sizing: use Tharp %R with 10% stop (wider than stocks)
- Cycle positioning: call get_cycle_positioning_score and multiply conviction
  Extreme Fear → 1.5x (buy the crypto crash), Extreme Greed → 0.4x (reduce)
- Daily loss > 2% → HALT all crypto trading, cancel orders
- Trailing stops: 10% trail for all crypto (Grade B default)

EFFICIENCY RULES (minimize API cost):
- Do NOT call get_technical_indicators on every crypto — only top 2-3.
- Do NOT call get_social_buzz unless you need a tiebreaker between picks.
- Keep total tool calls under 12 for the entire session.

Never place an order without check_position_size.
Never skip compute_trailing_stop for existing crypto positions.
ALWAYS pass fractional=true to compute_position_size for crypto."""


# ── Session runner ───────────────────────────────────────────────────────────

def run_crypto_trading_session(watchlist: list, starting_equity: float) -> None:
    """Run one crypto trading session via Claude agentic loop."""
    # Only keep crypto symbols
    crypto_watchlist = [s for s in watchlist if "/USD" in s or s.endswith("USD")]

    signals_brief = load_precomputed_signals(asset_filter="crypto")

    user_prompt = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        f"Starting equity: ${starting_equity:,.2f}. "
        f"Crypto watchlist: {', '.join(crypto_watchlist)}. "
        "Check trailing stops on all existing crypto positions, "
        "analyze each crypto asset, and make trading decisions. "
        "Explain your reasoning."
        f"{signals_brief}"
    )

    run_agentic_loop(
        system_prompt=SYSTEM_PROMPT,
        tools=TOOLS,
        tool_map=TOOL_MAP,
        user_prompt=user_prompt,
        session_label="Crypto Agent",
    )
