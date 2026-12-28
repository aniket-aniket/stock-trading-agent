"""
Selling without the AI: the afternoon sell check and the final sell-out.

The morning AI session follows the same sell rules, but only once a day. This checks
them again in code before the close. It never buys.
"""

import logging

from tools.broker import cancel_open_buys, get_portfolio, is_crypto, place_order, symbols_sold_today
from tools.fundamental_health import get_fundamental_health
from tools.market_data import get_stock_price, get_technical_indicators
from tools.risk_manager import compute_trailing_stop, forget_trailing_highs_except

logger = logging.getLogger("sell_check")


def _sell_decision(position: dict) -> tuple[float, str]:
    """(share of the position to sell, 0 to 1, and why)."""
    symbol = position["symbol"]
    health = get_fundamental_health(symbol)
    grade = "B" if health.get("error") else health["grade"]  # B is what the stop assumes when unknown

    stop = compute_trailing_stop(position["avg_entry"], position["current_price"], grade, symbol)
    if stop["triggered"]:
        return 1.0, f"fell to its trailing stop of ${stop['trailing_stop_price']:,.2f}"
    if grade == "F":
        return 1.0, "company health is grade F"

    rsi = get_technical_indicators(symbol).get("rsi_14")
    crypto = is_crypto(symbol)
    if rsi is not None and rsi > (85 if crypto else 80):
        return 1.0, f"rose far too fast (RSI {rsi:.0f})"
    if grade == "D" and (get_stock_price(symbol).get("change_pct") or 0) > 0:
        return 1.0, "company health is grade D and the price is up today"
    if rsi is not None and rsi > 75:
        return (0.3 if crypto else 0.5), f"rose too fast (RSI {rsi:.0f}), taking part of the profit"
    return 0.0, "hold"


def run_sell_check() -> list[dict]:
    """Apply the sell rules to every position. Returns the sells that were placed."""
    portfolio = get_portfolio()
    waiting = {o["symbol"] for o in portfolio.get("open_orders", []) if o["side"] == "sell"}
    sold_today = symbols_sold_today()
    forget_trailing_highs_except([p["symbol"] for p in portfolio["positions"]])

    sells = []
    for position in portfolio["positions"]:
        symbol, held = position["symbol"], position["qty"]
        if held <= 0 or symbol in waiting:
            continue
        try:
            share, reason = _sell_decision(position)
            if share == 0:
                logger.info(f"Sell check {symbol}: hold")
                continue
            if share < 1 and symbol in sold_today:
                logger.info(f"Sell check {symbol}: {reason}, but part was already sold today")
                continue
            qty = held if share == 1 else held * share
            if share < 1:
                qty = round(qty, 6) if is_crypto(symbol) else int(qty)
            if qty <= 0:  # half of one share
                logger.info(f"Sell check {symbol}: {reason}, but too few shares to sell part")
                continue
            place_order(symbol, qty, "sell")
            logger.info(f"Sell check {symbol}: sold {qty:g} of {held:g}: {reason}")
            sells.append({"symbol": symbol, "qty": qty, "reason": reason})
        except Exception as exc:
            logger.error(f"Sell check failed for {symbol}: {exc}")
    return sells


def sell_everything() -> list[str]:
    """
    Cancel waiting buys and sell every position. Returns the symbols still held.

    Safe to call repeatedly: a sell that is still waiting to fill is left alone.
    """
    cancel_open_buys()
    portfolio = get_portfolio()
    waiting = {o["symbol"] for o in portfolio["open_orders"] if o["side"] == "sell"}
    for position in portfolio["positions"]:
        symbol, held = position["symbol"], position["qty"]
        if held <= 0 or symbol in waiting:
            continue
        try:
            place_order(symbol, held, "sell")
            logger.info(f"Final sell-out: sold {held:g} {symbol}")
        except Exception as exc:
            logger.error(f"Final sell-out failed for {symbol}: {exc}")
    return [p["symbol"] for p in get_portfolio()["positions"]]
