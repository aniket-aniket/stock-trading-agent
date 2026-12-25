"""Macro-economic and geopolitical data tools — fetches VIX, yields, USD, oil,
gold, S&P 500, fear/greed score, and world news via yfinance."""

import logging
import sys

# Fix Windows console encoding for emoji/unicode output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import yfinance as yf
import pandas as pd

from tools.price_data import drop_missing_closes

logger = logging.getLogger(__name__)

# Macro tickers used across multiple functions
_MACRO_TICKERS = {
    "vix": "^VIX",
    "treasury_10y": "^TNX",
    "usd_index": "DX-Y.NYB",
    "oil_wti": "CL=F",
    "gold": "GC=F",
    "silver": "SI=F",
    "sp500": "^GSPC",
}

# Futures index tickers
_FUTURES_TICKERS = {
    "sp500_futures": "ES=F",
    "nasdaq_futures": "NQ=F",
    "dow_futures": "YM=F",
    "russell2000_futures": "RTY=F",
    "oil_futures": "CL=F",
    "gold_futures": "GC=F",
    "silver_futures": "SI=F",
    "natural_gas_futures": "NG=F",
    "copper_futures": "HG=F",
}


def _safe_price(ticker_symbol: str) -> float | None:
    """Fetch the latest closing price for a ticker, returning None on failure."""
    try:
        ticker = yf.Ticker(ticker_symbol)
        info = ticker.info or {}
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price is None:
            hist = drop_missing_closes(ticker.history(period="2d"))
            if not hist.empty:
                price = float(hist["Close"].iloc[-1])
        return round(float(price), 4) if price is not None else None
    except Exception as e:
        logger.warning(f"_safe_price({ticker_symbol}) failed: {e}")
        return None


def _daily_change_pct(ticker_symbol: str) -> float | None:
    """Compute daily change % from the last two closing prices."""
    try:
        hist = drop_missing_closes(yf.download(ticker_symbol, period="5d", progress=False, auto_adjust=True))
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(0)
        close = hist["Close"].squeeze()
        if len(close) < 2:
            return None
        prev = float(close.iloc[-2])
        curr = float(close.iloc[-1])
        if prev == 0:
            return None
        return round((curr - prev) / prev * 100, 2)
    except Exception as e:
        logger.warning(f"_daily_change_pct({ticker_symbol}) failed: {e}")
        return None


def get_macro_snapshot() -> dict:
    """Fetch all macro indicators in one call and derive a market regime.

    Returns a dict with VIX, 10Y yield, USD index, oil, gold, S&P 500,
    and an overall market_regime: "risk_on", "cautious", "risk_off",
    or "unknown" when the VIX is unavailable.
    """
    try:
        vix = _safe_price(_MACRO_TICKERS["vix"])
        treasury_10y = _safe_price(_MACRO_TICKERS["treasury_10y"])
        usd_index = _safe_price(_MACRO_TICKERS["usd_index"])
        oil_wti = _safe_price(_MACRO_TICKERS["oil_wti"])
        gold = _safe_price(_MACRO_TICKERS["gold"])
        silver = _safe_price(_MACRO_TICKERS["silver"])
        sp500 = _safe_price(_MACRO_TICKERS["sp500"])
        sp500_change_pct = _daily_change_pct(_MACRO_TICKERS["sp500"])

        # Classify VIX level
        if vix is not None:
            if vix > 30:
                vix_status = "extreme"
            elif vix > 20:
                vix_status = "elevated"
            else:
                vix_status = "normal"
        else:
            vix_status = "unknown"

        # Derive market regime
        if vix is None:
            market_regime = "unknown"
        elif vix > 30:
            market_regime = "risk_off"
        elif vix > 20:
            market_regime = "cautious"
        else:
            market_regime = "risk_on"

        return {
            "vix": vix,
            "vix_status": vix_status,
            "treasury_10y_yield": treasury_10y,
            "usd_index": usd_index,
            "oil_wti": oil_wti,
            "gold": gold,
            "silver": silver,
            "sp500": sp500,
            "sp500_daily_change_pct": sp500_change_pct,
            "market_regime": market_regime,
        }
    except Exception as e:
        logger.error(f"get_macro_snapshot() failed: {e}")
        return {"error": str(e)}


def get_fear_greed_index() -> dict:
    """Compute a simple fear/greed score (0-100) based on VIX, S&P trend, and volume.

    Returns: {"score": int, "label": str} where label is one of
    "Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed".
    """
    try:
        components = []

        # Component 1: VIX level (inverse — high VIX = fear)
        vix = _safe_price(_MACRO_TICKERS["vix"])
        if vix is not None:
            # VIX 10 -> score 100, VIX 40+ -> score 0
            vix_score = max(0, min(100, int((40 - vix) / 30 * 100)))
            components.append(vix_score)

        # Component 2: S&P 500 vs its 50-day SMA (above = greed, below = fear)
        try:
            sp_hist = drop_missing_closes(yf.download(
                _MACRO_TICKERS["sp500"], period="3mo", progress=False, auto_adjust=True
            ))
            if isinstance(sp_hist.columns, pd.MultiIndex):
                sp_hist.columns = sp_hist.columns.get_level_values(0)
            sp_close = sp_hist["Close"].squeeze()
            if len(sp_close) >= 50:
                sma_50 = float(sp_close.rolling(50).mean().iloc[-1])
                current = float(sp_close.iloc[-1])
                # Percentage deviation from SMA-50, capped at +/-5%
                deviation = (current - sma_50) / sma_50 * 100
                trend_score = max(0, min(100, int(50 + deviation * 10)))
                components.append(trend_score)
        except Exception as e:
            logger.warning(f"Fear/greed S&P trend component failed: {e}")

        # Component 3: Market breadth proxy — volume vs 20-day average volume
        try:
            if len(sp_close) >= 20:
                vol = sp_hist["Volume"].squeeze()
                avg_vol = float(vol.rolling(20).mean().iloc[-1])
                curr_vol = float(vol.iloc[-1])
                if avg_vol > 0:
                    vol_ratio = curr_vol / avg_vol
                    # High volume on up day = greed, high volume on down day = fear
                    last_return = float(sp_close.iloc[-1] - sp_close.iloc[-2])
                    if last_return >= 0:
                        vol_score = max(0, min(100, int(50 + (vol_ratio - 1) * 50)))
                    else:
                        vol_score = max(0, min(100, int(50 - (vol_ratio - 1) * 50)))
                    components.append(vol_score)
        except Exception as e:
            logger.warning(f"Fear/greed volume component failed: {e}")

        if not components:
            return {"score": 50, "label": "Neutral", "error": "Could not compute any components"}

        score = int(sum(components) / len(components))
        score = max(0, min(100, score))

        if score <= 20:
            label = "Extreme Fear"
        elif score <= 40:
            label = "Fear"
        elif score <= 60:
            label = "Neutral"
        elif score <= 80:
            label = "Greed"
        else:
            label = "Extreme Greed"

        return {"score": score, "label": label}
    except Exception as e:
        logger.error(f"get_fear_greed_index() failed: {e}")
        return {"error": str(e), "score": 50, "label": "Neutral"}


def get_futures_snapshot() -> dict:
    """Fetch current prices and daily changes for major futures indexes.

    Covers equity indexes (S&P 500, Nasdaq, Dow, Russell 2000) and
    commodities (oil, gold, silver, natural gas, copper).
    """
    try:
        results = {}
        for name, ticker_sym in _FUTURES_TICKERS.items():
            price = _safe_price(ticker_sym)
            change = _daily_change_pct(ticker_sym)
            results[name] = {
                "ticker": ticker_sym,
                "price": price,
                "daily_change_pct": change,
            }

        # Derive overall futures sentiment
        eq_futures = ["sp500_futures", "nasdaq_futures", "dow_futures"]
        changes = [results[f]["daily_change_pct"] for f in eq_futures
                   if results[f]["daily_change_pct"] is not None]
        if changes:
            avg_change = sum(changes) / len(changes)
            if avg_change > 0.5:
                futures_sentiment = "bullish"
            elif avg_change < -0.5:
                futures_sentiment = "bearish"
            else:
                futures_sentiment = "neutral"
        else:
            futures_sentiment = "unknown"

        results["equity_futures_sentiment"] = futures_sentiment
        return results
    except Exception as e:
        logger.error(f"get_futures_snapshot() failed: {e}")
        return {"error": str(e)}


def get_world_news() -> list[dict]:
    """Fetch top macro/geopolitical/economic news from major index tickers.

    Returns up to 10 headlines with title, publisher, and summary.
    """
    try:
        seen_titles = set()
        results = []

        for ticker_symbol in ["^GSPC", "^DJI"]:
            try:
                ticker = yf.Ticker(ticker_symbol)
                news = ticker.news or []
                for item in news:
                    content = item.get("content", {})
                    if isinstance(content, dict):
                        title = content.get("title", "")
                        publisher = (
                            content.get("provider", {}).get("displayName", "")
                            if isinstance(content.get("provider"), dict)
                            else ""
                        )
                        summary = content.get("summary", "")
                    else:
                        # Flat structure (older yfinance versions)
                        title = item.get("title", "")
                        publisher = item.get("publisher", "")
                        summary = item.get("summary", "")

                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        results.append({
                            "title": title,
                            "publisher": publisher,
                            "summary": summary,
                        })
            except Exception as e:
                logger.warning(f"get_world_news() failed for {ticker_symbol}: {e}")

        return results[:10]
    except Exception as e:
        logger.error(f"get_world_news() failed: {e}")
        return [{"error": str(e)}]
