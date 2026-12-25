"""Crypto buy scores, calculated from fixed rules so the trading agent cannot choose its own."""

import logging

from tools.broker import _to_alpaca_symbol
from tools.macro_data import get_macro_snapshot
from tools.market_data import get_technical_indicators
from tools.risk_manager import MIN_CONVICTION, get_cycle_positioning_score, meets_min_conviction

logger = logging.getLogger(__name__)

CORE_CRYPTO = ("BTC/USD", "ETH/USD")
MAX_CONVICTION = 0.50


def stop_loss_pct(symbol: str) -> float:
    """10% for BTC/ETH, 12% for the more volatile altcoins."""
    return 10.0 if _to_alpaca_symbol(symbol) in CORE_CRYPTO else 12.0


def base_score(symbol: str, tech: dict, regime: str, vix: float | None) -> tuple[float, str]:
    """
    Buy conviction before the cycle multiplier, and the reason. 0.0 means do not buy.

    Scores are the midpoints of the ranges in the crypto agent's buy rules:
      RSI < 25, BTC/ETH only     0.4-0.5
      RSI < 30 in risk_on        0.3-0.4
      RSI < 45 + bullish MACD    0.2-0.3
    """
    symbol = _to_alpaca_symbol(symbol)
    rsi, macd, macd_signal = tech.get("rsi_14"), tech.get("macd"), tech.get("macd_signal")
    if rsi is None or macd is None or macd_signal is None:
        return 0.0, "price history unavailable"
    if vix is None:
        return 0.0, "VIX unavailable, market risk unknown"
    if vix > 30 and symbol != "BTC/USD":
        return 0.0, f"VIX {vix:.1f} is above 30, only BTC allowed"
    if symbol not in CORE_CRYPTO and regime != "risk_on":
        return 0.0, f"altcoins need a risk_on market (now {regime})"

    if rsi < 25 and symbol in CORE_CRYPTO:
        return 0.45, f"Capitulation: RSI {rsi:.1f}"
    if rsi < 30 and regime == "risk_on":
        return 0.35, f"Oversold: RSI {rsi:.1f} in a risk_on market"
    if rsi < 45 and macd > macd_signal:
        return 0.25, f"RSI {rsi:.1f} with bullish MACD"
    return 0.0, f"no buy rule met (RSI {rsi:.1f}, MACD {'bullish' if macd > macd_signal else 'bearish'})"


def score_crypto(symbols: list[str]) -> list[dict]:
    """Score crypto pairs on live data. `conviction` already includes the cycle multiplier."""
    macro = get_macro_snapshot()
    multiplier = get_cycle_positioning_score()["conviction_multiplier"]
    results = []
    for symbol in map(_to_alpaca_symbol, symbols):  # prices need the BTC/USD form
        tech = get_technical_indicators(symbol)
        base, reason = base_score(symbol, tech, macro.get("market_regime", "unknown"), macro.get("vix"))
        conviction = round(min(base * multiplier, MAX_CONVICTION), 4)
        buy_allowed = meets_min_conviction(conviction)
        if base and not buy_allowed:
            reason += f", but {conviction} after the {multiplier}x cycle multiplier is below {MIN_CONVICTION}"
        results.append({
            "symbol": symbol,
            "buy_allowed": buy_allowed,
            "conviction": conviction,
            "reason": reason,
            "price": tech.get("current_price"),
            "rsi": tech.get("rsi_14"),
            "stop_loss_pct": stop_loss_pct(symbol),
        })
    return results
