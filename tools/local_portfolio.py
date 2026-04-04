"""
Local portfolio state — persistent JSON file that tracks positions, cash,
and trade history WITHOUT calling any external API.

Eliminates the need for Claude to call get_portfolio as a tool during sessions.
Portfolio state is injected directly into prompts, saving API round-trips.

File: data/portfolio_state.json
"""

import json
import logging
import os
import threading
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# File lock to prevent concurrent read/write corruption
_file_lock = threading.Lock()

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATE_FILE = os.path.join(_ROOT, "data", "portfolio_state.json")


def _default_state() -> dict:
    """Return empty portfolio state."""
    return {
        "cash": 0.0,
        "positions": {},  # symbol -> {qty, avg_entry, current_price, health_grade}
        "trade_history": [],  # list of {date, symbol, side, qty, price, reasoning}
        "last_updated": None,
    }


def load_state() -> dict:
    """Load portfolio state from disk. Returns default if file missing."""
    with _file_lock:
        try:
            if os.path.exists(_STATE_FILE):
                with open(_STATE_FILE, "r", encoding="utf-8") as f:
                    state = json.load(f)
                logger.debug(f"Loaded portfolio state: {len(state.get('positions', {}))} positions")
                return state
        except Exception as e:
            logger.warning(f"Could not load portfolio state: {e}")
        return _default_state()


def save_state(state: dict) -> None:
    """Persist portfolio state to disk atomically."""
    with _file_lock:
        try:
            state["last_updated"] = datetime.now(timezone.utc).isoformat()
            os.makedirs(os.path.dirname(_STATE_FILE), exist_ok=True)
            # Write to temp file first, then rename for atomicity
            tmp_file = _STATE_FILE + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
            os.replace(tmp_file, _STATE_FILE)
            logger.debug("Portfolio state saved")
        except Exception as e:
            logger.error(f"Could not save portfolio state: {e}")


def sync_from_broker(broker_portfolio: dict) -> dict:
    """
    Sync local state from broker's get_portfolio() response.
    Call this once at startup or after external changes.
    """
    state = load_state()
    state["cash"] = broker_portfolio.get("cash", state["cash"])

    # Rebuild positions from broker
    positions = {}
    for p in broker_portfolio.get("positions", []):
        symbol = p["symbol"]
        positions[symbol] = {
            "qty": p["qty"],
            "avg_entry": p["avg_entry"],
            "current_price": p["current_price"],
            "unrealized_pnl": p.get("unrealized_pnl", 0.0),
            "unrealized_pnl_pct": p.get("unrealized_pnl_pct", 0.0),
        }
    state["positions"] = positions
    save_state(state)
    return state


def record_trade(symbol: str, side: str, qty: float, price: float,
                 reasoning: str = "") -> None:
    """
    Record a trade and update local portfolio state.
    Called automatically by broker after place_order succeeds.
    """
    state = load_state()

    # Update cash
    cost = qty * price
    if side == "buy":
        state["cash"] -= cost
        # Update or create position
        if symbol in state["positions"]:
            pos = state["positions"][symbol]
            total_qty = pos["qty"] + qty
            avg_entry = (pos["qty"] * pos["avg_entry"] + qty * price) / total_qty
            pos["qty"] = total_qty
            pos["avg_entry"] = round(avg_entry, 4)
            pos["current_price"] = price
        else:
            state["positions"][symbol] = {
                "qty": qty,
                "avg_entry": round(price, 4),
                "current_price": price,
                "unrealized_pnl": 0.0,
                "unrealized_pnl_pct": 0.0,
            }
    elif side == "sell":
        state["cash"] += cost
        if symbol in state["positions"]:
            state["positions"][symbol]["qty"] -= qty
            if state["positions"][symbol]["qty"] <= 0.001:  # float tolerance
                del state["positions"][symbol]

    # Append to trade history (keep last 100)
    state["trade_history"].append({
        "date": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "price": round(price, 4),
        "reasoning": reasoning[:200] if reasoning else "",
    })
    state["trade_history"] = state["trade_history"][-100:]

    save_state(state)
    logger.info(f"Local portfolio updated: {side} {qty} {symbol} @ ${price:.2f}")


def get_portfolio_summary() -> str:
    """
    Return a formatted string of current portfolio state for prompt injection.
    This replaces the need for Claude to call get_portfolio as a tool.
    """
    state = load_state()
    if not state["last_updated"]:
        return ""

    positions = state.get("positions", {})
    cash = state.get("cash", 0.0)
    positions_value = sum(
        p["qty"] * p.get("current_price", p["avg_entry"])
        for p in positions.values()
    )
    equity = cash + positions_value

    parts = ["\n\nLOCAL PORTFOLIO STATE (no API call needed — read from local file):"]
    parts.append(f"  Cash: ${cash:,.2f}")
    parts.append(f"  Positions value: ${positions_value:,.2f}")
    parts.append(f"  Total equity: ${equity:,.2f}")
    parts.append(f"  Last updated: {state['last_updated']}")

    if positions:
        parts.append(f"\n  OPEN POSITIONS ({len(positions)}):")
        stock_positions = []
        crypto_positions = []
        for symbol, pos in sorted(positions.items()):
            qty = pos["qty"]
            entry = pos["avg_entry"]
            current = pos.get("current_price", entry)
            pnl = qty * (current - entry)
            pnl_pct = ((current - entry) / entry * 100) if entry > 0 else 0
            line = (
                f"    {symbol}: {qty} shares @ ${entry:.2f} "
                f"(now ${current:.2f}, P/L: ${pnl:+,.2f} / {pnl_pct:+.1f}%)"
            )
            if "/USD" in symbol:
                crypto_positions.append(line)
            else:
                stock_positions.append(line)

        if stock_positions:
            parts.append("  Stocks/ETFs:")
            parts.extend(stock_positions)
        if crypto_positions:
            parts.append("  Crypto:")
            parts.extend(crypto_positions)
    else:
        parts.append("  No open positions.")

    # Recent trades (last 5)
    history = state.get("trade_history", [])
    if history:
        parts.append(f"\n  RECENT TRADES (last {min(5, len(history))}):")
        for t in history[-5:]:
            parts.append(
                f"    {t['date'][:10]} {t['side'].upper()} {t['qty']} {t['symbol']} "
                f"@ ${t['price']:.2f}"
            )

    parts.append(
        "\n  NOTE: This is your current portfolio. No need to call get_portfolio — "
        "it's already here. Only call get_portfolio if you suspect data is stale."
    )
    return "\n".join(parts)
