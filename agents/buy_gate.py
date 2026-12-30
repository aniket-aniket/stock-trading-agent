"""
Official buy scores, and the check every buy must pass.

The trading agent chooses what to buy from this list but cannot set or raise a score:
stock scores come from the saved research, crypto scores from fixed rules on live data.
"""

from datetime import datetime, timedelta, timezone

from agents.agent_base import read_signals
from tools.broker import _same_symbol_key, get_portfolio, is_crypto
from tools.crypto_signals import score_crypto
from tools.fundamental_health import GRADES
from tools.market_data import get_stock_price
from tools.risk_manager import (
    MIN_CONVICTION, compute_position_size, get_cycle_positioning_score, meets_min_conviction,
)

MAX_RESEARCH_AGE = timedelta(hours=24)


def _research_problem(research: dict) -> str | None:
    """Why the saved research cannot be used, or None if it is fine."""
    if not research.get("generated_at"):
        return "no research found, run the research step first"
    age = datetime.now(timezone.utc) - datetime.fromisoformat(research["generated_at"])
    if age > MAX_RESEARCH_AGE:
        return f"research is {age.total_seconds() / 3600:.0f} hours old, run the research step again"
    return None


def _score_stocks(symbols: list[str]) -> list[dict]:
    research = read_signals()
    problem = _research_problem(research)
    picks = {s["symbol"]: s for s in research.get("strong_buys", []) + research.get("buys", [])}
    multiplier = get_cycle_positioning_score()["conviction_multiplier"]

    results = []
    for symbol in symbols:
        pick = picks.get(symbol.upper())
        conviction, grade = 0.0, None
        if problem:
            reason = problem
        elif pick is None:
            reason = "not a buy in the research"
        else:
            # Ungraded stocks are treated as grade C, like the research does
            grade = pick.get("health_grade", "C")
            conviction = round(min(pick["conviction"] * multiplier, GRADES[grade]["conviction_cap"]), 4)
            reason = f"grade {grade}, research score {pick['conviction']:.3g} x {multiplier} cycle multiplier"
            if not meets_min_conviction(conviction):
                reason += f" = {conviction:.3g}, below the {MIN_CONVICTION} minimum"
        results.append({
            "symbol": symbol.upper(),
            "buy_allowed": meets_min_conviction(conviction),
            "conviction": conviction,
            "reason": reason,
            "health_grade": grade,
            "stop_loss_pct": GRADES[grade]["stop_loss_pct"] if grade else None,
        })
    return results


def score_buys(symbols: list[str]) -> list[dict]:
    """Official score for each stock, ETF or crypto pair. The cycle multiplier is already applied."""
    crypto = [s for s in symbols if is_crypto(s)]
    stocks = [s for s in symbols if not is_crypto(s)]
    return (_score_stocks(stocks) if stocks else []) + (score_crypto(crypto) if crypto else [])


def check_buy(symbol: str, qty: float) -> None:
    """
    Raise ValueError unless this buy is allowed at this size.

    Shares already held count towards the largest share of the account one symbol may take.
    """
    score = score_buys([symbol])[0]
    if not score["buy_allowed"]:
        raise ValueError(f"Not placed: {symbol} does not qualify — {score['reason']}. Skip this buy.")

    price = score.get("price") or get_stock_price(symbol).get("price")
    if not price:
        raise ValueError(f"Not placed: no current price for {symbol}, so its size cannot be checked.")
    portfolio = get_portfolio()
    size = compute_position_size(
        price=price, portfolio_equity=portfolio["equity"], conviction=score["conviction"],
        fractional=True, stop_loss_pct=score["stop_loss_pct"], health_grade=score.get("health_grade") or "B",
    )
    held = sum(p["qty"] for p in portfolio["positions"]
               if _same_symbol_key(p["symbol"]) == _same_symbol_key(symbol))
    room = max(0.0, portfolio["equity"] * size["max_position_pct"] / 100 / price - held)
    max_qty = size["recommended_qty"]
    if qty > room:
        limit = min(room, max_qty)
        limit = round(limit, 6) if is_crypto(symbol) else int(limit)
        raise ValueError(
            f"Not placed: you already hold {held:g} {symbol}, and one position can be at most "
            f"{size['max_position_pct']:g}% of the portfolio. "
            + (f"The most you can add is {limit:g}." if limit > 0 else "Skip this buy.")
        )
    if qty > max_qty * 1.02:  # the price can move a little between sizing and ordering
        limit = max_qty if is_crypto(symbol) else int(max_qty)
        raise ValueError(
            f"Not placed: {qty:g} {symbol} is too large. At its official conviction of "
            f"{score['conviction']} the most you can buy is {limit}."
        )
