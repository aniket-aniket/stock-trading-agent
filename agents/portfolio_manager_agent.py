"""
Portfolio Manager Agent — Gemini agentic loop for cross-asset oversight.

Runs AFTER the stock and crypto trading agents complete each session.
Reviews full portfolio, checks sector concentration, rebalances if needed,
and manages overall risk across all asset classes.

10 tools focused on portfolio review, risk, and rebalancing.
"""

from datetime import datetime

from tools.broker import get_portfolio, place_order, cancel_all_orders
from tools.risk_manager import (
    check_position_size, compute_position_size,
    compute_trailing_stop, get_cycle_positioning_score,
)
from tools.macro_data import get_macro_snapshot, get_fear_greed_index
from tools.fundamental_health import get_fundamental_health

from agents.agent_base import run_agentic_loop

# ── Tool definitions (10 tools — oversight-focused) ──────────────────────────

TOOLS = [
    {
        "name": "get_portfolio",
        "description": "Get full portfolio: cash, equity, buying power, and ALL open positions (stocks + crypto).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_macro_snapshot",
        "description": "Get macro indicators: VIX, yields, USD, oil, gold, S&P 500, market regime.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_fear_greed_index",
        "description": "Fear/greed score 0-100 for overall market sentiment.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_cycle_positioning_score",
        "description": "Cycle score 0-100 with conviction_multiplier. Drives overall risk posture.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_fundamental_health",
        "description": "Check fundamental grade (A-F) for any stock position. Grade D/F = exit.",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    },
    {
        "name": "compute_trailing_stop",
        "description": (
            "Check trailing stop for any position. High-water mark persisted across sessions. "
            "ALWAYS pass symbol. triggered=true -> recommend sell."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker symbol — REQUIRED for persistence"},
                "entry_price": {"type": "number"},
                "current_price": {"type": "number"},
                "health_grade": {"type": "string", "default": "B"},
            },
            "required": ["symbol", "entry_price", "current_price"],
        },
    },
    {
        "name": "compute_position_size",
        "description": "Compute rebalancing trade size using Tharp %R.",
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number"},
                "portfolio_equity": {"type": "number"},
                "conviction": {"type": "number"},
                "fractional": {"type": "boolean", "default": False},
                "stop_loss_pct": {"type": "number", "default": 7.0},
                "health_grade": {"type": "string", "default": "B"},
            },
            "required": ["price", "portfolio_equity"],
        },
    },
    {
        "name": "check_position_size",
        "description": "Validate a rebalancing trade against position limits.",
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
        "name": "place_order",
        "description": "Place a rebalancing order. Use sparingly — max 3 rebalancing trades per session.",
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
        "name": "cancel_all_orders",
        "description": "Cancel all open orders if risk situation detected.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

# ── Tool dispatcher ──────────────────────────────────────────────────────────

TOOL_MAP = {
    "get_portfolio": lambda _: get_portfolio(),
    "get_macro_snapshot": lambda _: get_macro_snapshot(),
    "get_fear_greed_index": lambda _: get_fear_greed_index(),
    "get_cycle_positioning_score": lambda _: get_cycle_positioning_score(),
    "get_fundamental_health": lambda i: get_fundamental_health(**i),
    "compute_trailing_stop": lambda i: compute_trailing_stop(**i),
    "compute_position_size": lambda i: compute_position_size(**i),
    "check_position_size": lambda i: check_position_size(**i),
    "place_order": lambda i: place_order(**i),
    "cancel_all_orders": lambda _: cancel_all_orders(),
}

# ── System prompt — PORTFOLIO OVERSIGHT ──────────────────────────────────────

SYSTEM_PROMPT = """You are a portfolio manager agent responsible for overall portfolio health and cross-asset allocation.

You run AFTER the stock and crypto trading agents have completed their sessions.
Your job: review the full portfolio, check balance, and make rebalancing decisions.
You are the FINAL check before the portfolio sits until the next session.

Your responsibilities:
1. Get the full portfolio and analyze allocation across stocks, crypto, ETFs, and cash
2. Check trailing stops on ALL positions (stock AND crypto)
3. Verify sector concentration limits
4. Check fundamental health of any stock positions you're concerned about
5. Rebalance if allocation targets are significantly off
6. Flag risk issues

Allocation targets:
  Stocks:  50-70% of portfolio (managed by stock agent)
  Crypto:  10-20% of portfolio (managed by crypto agent)
  ETFs:    5-15% of portfolio (part of stock agent's scope)
  Cash:    5-20% reserve (never go below 5%)

Sector concentration limits:
  No single sector > 40% of equity positions
  Tech: 15-30% (the growth engine — never 0%)
  Healthcare: 10-25% (defensive anchor)
  If any sector > 40%, trim the smallest/weakest position in that sector

Risk checks:
  1. Call get_cycle_positioning_score — if EXTREME_GREED (>80):
     - Tighten trailing stops mentally, consider trimming overbought positions
  2. Check trailing stops on EVERY position:
     - For each position, call compute_trailing_stop(entry_price, current_price, grade)
     - If triggered=true → place a sell order
  3. Check fundamental health of any stock position with > 5% unrealized loss:
     - Grade D/F + losing money → SELL immediately
     - Grade A/B + losing money → HOLD (business is fine, market noise)
  4. If cash < 10% of equity → trim weakest or most overweight position to rebuild cash reserve
     - Cash is ammunition for opportunities. Running dry means missing the best entries.
     - Target: keep cash at 15-25% during NEUTRAL/FEAR markets (dry powder for dips)
  5. If cash > 60% and cycle score < 30 (fear) → flag as missed opportunity
     (but don't force buys — that's the trading agents' job)

Per-stock position limits:
  - Check fundamental health of EVERY stock position to get its max_position_pct
  - If any single stock > its max_position_pct of equity (e.g. Grade A = 20%, B = 12%) → TRIM it down
  - This is a hard rule — overweight single-stock positions create concentration risk
  - Priority: trim the most overweight position first

Rebalancing rules:
  - Maximum 3 rebalancing trades per session (avoid churn)
  - Only rebalance if allocation is > 5% off target OR a single stock exceeds its position limit
  - Prefer SELLING overweight over BUYING underweight (let trading agents handle buys)
  - For crypto rebalancing, use fractional=true in compute_position_size
  - Log clear reasoning for every rebalancing decision
  - Do NOT reverse positions opened earlier today — respect the trading agents' decisions
    unless trailing stop is triggered or fundamental grade is D/F

Output format:
  Start with a portfolio summary showing:
    - Total equity, cash, allocation %
    - Each position with current value, % of portfolio, P/L
    - Sector breakdown
    - Trailing stop status for each position
  Then list any actions taken (rebalancing trades, stop-loss exits)
  End with risk assessment and what to watch for next session."""


# ── Session runner ───────────────────────────────────────────────────────────

def run_portfolio_review(starting_equity: float) -> None:
    """Run one portfolio review session via Claude agentic loop."""
    user_prompt = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        f"Starting equity at market open: ${starting_equity:,.2f}. "
        "Review the full portfolio. Check trailing stops on every position. "
        "Verify sector allocation. Check fundamental health of any concerning positions. "
        "Rebalance if needed (max 3 trades). Give a complete portfolio status report."
    )

    run_agentic_loop(
        system_prompt=SYSTEM_PROMPT,
        tools=TOOLS,
        tool_map=TOOL_MAP,
        user_prompt=user_prompt,
        session_label="Portfolio Manager",
    )
