"""Market data tools — fetches price, technicals, and fundamentals via free sources.

Price cross-validation: fetches from yfinance (Yahoo Finance API) and validates
against recent history. All data is FREE — no paid API keys required.
"""

import logging
import yfinance as yf
import pandas as pd

from tools.price_data import drop_missing_closes

logger = logging.getLogger(__name__)


def _to_yfinance_symbol(symbol: str) -> str:
    """Convert Alpaca-style crypto symbols (BTC/USD) to yfinance format (BTC-USD)."""
    return symbol.replace("/", "-")


def is_crypto(symbol: str) -> bool:
    """Return True if the symbol looks like a crypto pair."""
    return "/" in symbol or symbol.endswith("-USD")


def _get_price_from_history(yf_symbol: str) -> float | None:
    """Fetch latest closing price from yfinance history (secondary source)."""
    try:
        hist = drop_missing_closes(yf.download(yf_symbol, period="5d", progress=False, auto_adjust=True))
        if hist.empty:
            return None
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(0)
        return float(hist["Close"].squeeze().iloc[-1])
    except Exception:
        return None


def _cross_validate_price(price_info: float | None, price_hist: float | None, symbol: str) -> dict:
    """
    Cross-validate price from two sources. Returns validated price and metadata.

    If both sources agree within 2%, use the info price (more current).
    If they diverge > 2%, flag it but still return the info price.
    If one source fails, use the other.
    """
    if price_info is not None and price_hist is not None:
        if price_info > 0 and price_hist > 0:
            divergence = abs(price_info - price_hist) / price_info * 100
            validated = divergence < 2.0
            if not validated:
                logger.warning(
                    f"{symbol}: price divergence {divergence:.1f}% — "
                    f"info={price_info:.4f}, history={price_hist:.4f}"
                )
            return {
                "price": round(price_info, 4),
                "price_secondary": round(price_hist, 4),
                "price_validated": validated,
                "price_sources": 2,
                "divergence_pct": round(divergence, 2),
            }

    # One source failed — use whatever we have
    price = price_info if price_info is not None else price_hist
    return {
        "price": round(float(price), 4) if price is not None else None,
        "price_secondary": None,
        "price_validated": False,
        "price_sources": 1 if price is not None else 0,
        "divergence_pct": 0,
    }


def get_stock_price(symbol: str) -> dict:
    """
    Get current price and basic stats for a symbol (stocks and crypto).

    Cross-validates price from two free sources:
    1. yfinance ticker.info (real-time-ish quote)
    2. yfinance download history (recent close)

    Both are FREE — no API key needed.
    """
    try:
        yf_symbol = _to_yfinance_symbol(symbol)
        ticker = yf.Ticker(yf_symbol)
        info = ticker.info or {}

        # Source 1: ticker.info (most current)
        price_info = info.get("currentPrice") or info.get("regularMarketPrice")
        if price_info is not None:
            price_info = float(price_info)

        # Fallback within source 1: ticker.history
        if price_info is None:
            hist = drop_missing_closes(ticker.history(period="2d"))
            if not hist.empty:
                price_info = float(hist["Close"].iloc[-1])

        # Source 2: yf.download (independent API path for cross-validation)
        price_hist = _get_price_from_history(yf_symbol)

        # Cross-validate
        validation = _cross_validate_price(price_info, price_hist, symbol)

        result = {
            "symbol": symbol,
            "change_pct": info.get("regularMarketChangePercent"),
            "volume": info.get("regularMarketVolume"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
        }
        result.update(validation)
        return result
    except Exception as e:
        logger.error(f"get_stock_price({symbol}) failed: {e}")
        return {"symbol": symbol, "error": str(e), "price": None}


def wilder_rsi(close: pd.Series, days: int = 14) -> float:
    """
    Latest RSI by the standard (Wilder) formula.

    A plain average of the last 14 days can jump on a day the price falls, just because
    an older drop leaves the 14 days. Wilder's smoothing fades old days out instead.
    """
    change = close.diff().dropna()
    gains, losses = change.clip(lower=0), -change.clip(upper=0)
    gain, loss = gains.iloc[:days].mean(), losses.iloc[:days].mean()
    for up, down in zip(gains.iloc[days:], losses.iloc[days:]):
        gain = (gain * (days - 1) + up) / days
        loss = (loss * (days - 1) + down) / days
    if gain + loss == 0:
        return 50.0  # the price never moved
    return float(100 * gain / (gain + loss))


def get_technical_indicators(symbol: str, period: str = "3mo") -> dict:
    """Compute RSI, MACD, and moving averages for a symbol (stocks and crypto)."""
    try:
        yf_symbol = _to_yfinance_symbol(symbol)
        df = drop_missing_closes(yf.download(yf_symbol, period=period, progress=False, auto_adjust=True))
        if df.empty:
            return {"symbol": symbol, "error": "No price history returned"}

        # Handle MultiIndex columns from yfinance (symbol in column level)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close = df["Close"].squeeze()

        if len(close) < 50:
            return {"symbol": symbol, "error": f"Insufficient data: only {len(close)} rows"}

        # Simple Moving Averages
        sma_20 = float(close.rolling(20).mean().iloc[-1])
        sma_50 = float(close.rolling(50).mean().iloc[-1])

        # RSI (14-period)
        rsi = wilder_rsi(close)

        # MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        macd = float(macd_line.iloc[-1])
        signal = float(signal_line.iloc[-1])

        current_price = float(close.iloc[-1])

        return {
            "symbol": symbol,
            "sma_20": round(sma_20, 2),
            "sma_50": round(sma_50, 2),
            "rsi_14": round(rsi, 2),
            "macd": round(macd, 4),
            "macd_signal": round(signal, 4),
            "current_price": round(current_price, 2),
        }
    except Exception as e:
        logger.error(f"get_technical_indicators({symbol}) failed: {e}")
        return {"symbol": symbol, "error": str(e)}


def get_news_headlines(symbol: str) -> list:
    """Fetch recent news headlines for a symbol via yfinance."""
    try:
        yf_symbol = _to_yfinance_symbol(symbol)
        ticker = yf.Ticker(yf_symbol)
        news = ticker.news or []
        results = []
        for item in news[:10]:
            content = item.get("content", {})
            if isinstance(content, dict):
                title = content.get("title", "")
                publisher = content.get("provider", {}).get("displayName", "") if isinstance(content.get("provider"), dict) else ""
                summary = content.get("summary", "")
            else:
                # Flat structure (older yfinance versions)
                title = item.get("title", "")
                publisher = item.get("publisher", "")
                summary = item.get("summary", "")
            results.append({"title": title, "publisher": publisher, "summary": summary})
        return results
    except Exception as e:
        logger.error(f"get_news_headlines({symbol}) failed: {e}")
        return [{"error": str(e)}]
