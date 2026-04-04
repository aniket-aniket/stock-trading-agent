"""
Dynamic stock screener — discovers tradeable symbols from live data sources
instead of hardcoded watchlists.

Sources:
  - S&P 500 constituents via Wikipedia (cached 24h)
  - Top crypto by market cap via CoinGecko free API (cached 1h)
  - ETF instruments from config/instruments.py (static product registry)
  - Upcoming earnings from tools/earnings_calendar.py

The main entry point is build_dynamic_watchlist() which assembles a structured
watchlist for each trading session.
"""

import json
import logging
import os
import time
from datetime import datetime

import pandas as pd
import requests
import yfinance as yf

from config.instruments import (
    COINGECKO_TO_YFINANCE,
    CRYPTO_FALLBACK,
    ETF_INSTRUMENTS,
    GICS_SECTOR_MAP,
    THEME_ETFS,
    get_all_etf_tickers,
    get_etf_category,
)

logger = logging.getLogger(__name__)

# Cache paths
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_SP500_CACHE = os.path.join(_DATA_DIR, "sp500_cache.json")
_CRYPTO_CACHE = os.path.join(_DATA_DIR, "crypto_cache.json")
_SCREENER_CACHE = os.path.join(_DATA_DIR, "screener_cache.json")

# Cache TTLs in seconds
_SP500_TTL = 86400       # 24 hours
_CRYPTO_TTL = 3600       # 1 hour
_SCREENER_TTL = 1800     # 30 minutes


# ── Cache helpers ────────────────────────────────────────────────────────────

def _cache_is_fresh(path: str, ttl: int) -> bool:
    """Check if a cache file exists and is within its TTL."""
    if not os.path.exists(path):
        return False
    age = time.time() - os.path.getmtime(path)
    return age < ttl


def _read_cache(path: str) -> dict | list | None:
    """Read a JSON cache file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_cache(path: str, data) -> None:
    """Write data to a JSON cache file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"Cache write failed for {path}: {e}")


# ── S&P 500 discovery ───────────────────────────────────────────────────────

def get_sp500_constituents() -> list[dict]:
    """
    Fetch current S&P 500 constituents from Wikipedia.

    Returns list of dicts: [{"symbol": "AAPL", "name": "Apple Inc.",
                             "sector": "Information Technology", "sub_industry": "..."}]

    Cached for 24 hours. Falls back to stale cache on scrape failure.
    """
    # Check cache
    if _cache_is_fresh(_SP500_CACHE, _SP500_TTL):
        cached = _read_cache(_SP500_CACHE)
        if cached:
            logger.debug(f"S&P 500 cache hit ({len(cached)} constituents)")
            return cached

    # Scrape Wikipedia (requires User-Agent to avoid 403)
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        from io import StringIO
        resp = requests.get(url, headers={"User-Agent": "StockTradingAgent/1.0"}, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        if not tables:
            raise ValueError("No tables found on Wikipedia page")

        df = tables[0]
        # Expected columns: Symbol, Security, GICS Sector, GICS Sub-Industry, ...
        result = []
        for _, row in df.iterrows():
            symbol = str(row.get("Symbol", "")).strip().replace(".", "-")
            name = str(row.get("Security", ""))
            sector = str(row.get("GICS Sector", ""))
            sub_industry = str(row.get("GICS Sub-Industry", ""))

            if symbol and symbol != "nan":
                result.append({
                    "symbol": symbol,
                    "name": name,
                    "sector": sector,
                    "sub_industry": sub_industry,
                })

        if result:
            _write_cache(_SP500_CACHE, result)
            logger.info(f"S&P 500 scraped: {len(result)} constituents, cached to {_SP500_CACHE}")
            return result
        else:
            raise ValueError("Parsed zero constituents from table")

    except Exception as e:
        logger.warning(f"S&P 500 scrape failed: {e}")
        # Fall back to stale cache
        stale = _read_cache(_SP500_CACHE)
        if stale:
            logger.info(f"Using stale S&P 500 cache ({len(stale)} constituents)")
            return stale
        logger.error("No S&P 500 data available (scrape failed, no cache)")
        return []


def get_sp500_by_sector(sector: str) -> list[str]:
    """Return S&P 500 symbols for a given GICS sector name."""
    constituents = get_sp500_constituents()
    return [c["symbol"] for c in constituents if c.get("sector") == sector]


def classify_sector(symbol: str) -> str:
    """
    Dynamically classify a symbol into a sector bucket.

    Priority: ETF registry -> S&P 500 cache -> crypto heuristic -> 'other'
    """
    # ETF check
    etf_cat = get_etf_category(symbol)
    if etf_cat:
        return "commodity" if etf_cat in ("commodity",) else "etf"

    # Crypto check
    if "/USD" in symbol or symbol.endswith("USD") and len(symbol) <= 10:
        return "crypto"

    # S&P 500 lookup
    constituents = get_sp500_constituents()
    for c in constituents:
        if c["symbol"] == symbol:
            gics = c.get("sector", "")
            return GICS_SECTOR_MAP.get(gics, "other")

    return "other"


# ── Crypto discovery ─────────────────────────────────────────────────────────

def get_top_crypto(limit: int = 10) -> list[str]:
    """
    Discover top crypto by market cap via CoinGecko free API.
    Falls back to CRYPTO_FALLBACK on failure. Cached for 1 hour.

    Returns list of yfinance-compatible symbols: ["BTC/USD", "ETH/USD", ...]
    """
    # Check cache
    if _cache_is_fresh(_CRYPTO_CACHE, _CRYPTO_TTL):
        cached = _read_cache(_CRYPTO_CACHE)
        if cached and isinstance(cached, list):
            logger.debug(f"Crypto cache hit ({len(cached)} pairs)")
            return cached[:limit]

    # Call CoinGecko
    url = "https://api.coingecko.com/api/v3/coins/markets"
    params = {
        "vs_currency": "usd",
        "order": "market_cap_desc",
        "per_page": min(limit * 2, 30),  # fetch extra to filter stablecoins
        "page": 1,
        "sparkline": "false",
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        coins = resp.json()

        # Filter out stablecoins and wrapped tokens
        skip_ids = {"tether", "usd-coin", "dai", "binance-usd", "wrapped-bitcoin", "staked-ether"}
        symbols = []
        for coin in coins:
            coin_id = coin.get("id", "")
            if coin_id in skip_ids:
                continue
            yf_sym = COINGECKO_TO_YFINANCE.get(coin_id)
            if yf_sym:
                symbols.append(yf_sym)
            else:
                # Try to construct symbol from coin symbol
                ticker = coin.get("symbol", "").upper()
                if ticker and len(ticker) <= 6:
                    symbols.append(f"{ticker}/USD")

            if len(symbols) >= limit:
                break

        if symbols:
            _write_cache(_CRYPTO_CACHE, symbols)
            logger.info(f"CoinGecko: discovered {len(symbols)} crypto pairs")
            return symbols

    except Exception as e:
        logger.warning(f"CoinGecko API failed: {e}")

    # Fallback to stale cache
    stale = _read_cache(_CRYPTO_CACHE)
    if stale and isinstance(stale, list):
        logger.info(f"Using stale crypto cache ({len(stale)} pairs)")
        return stale[:limit]

    # Last resort: config fallback
    logger.info("Using crypto fallback list from config")
    return CRYPTO_FALLBACK[:limit]


# ── ETF selection ────────────────────────────────────────────────────────────

def get_etf_watchlist(regime: str = "risk_on") -> list[str]:
    """
    Return ETF tickers, prioritized by macro regime relevance.

    risk_off  → safe-haven first (GLD, SLV, TLT, SHY), then indexes
    risk_on   → index first (SPY, QQQ, DIA), then commodities
    cautious  → balanced mix
    """
    all_etfs = get_all_etf_tickers()

    if regime == "risk_off":
        priority = ["GLD", "SLV", "TLT", "SHY", "HYG"]
        rest = [t for t in all_etfs if t not in priority]
        return priority + rest
    elif regime == "risk_on":
        priority = ["SPY", "QQQ", "DIA", "IWM"]
        rest = [t for t in all_etfs if t not in priority]
        return priority + rest
    else:
        # cautious / unknown — return all, no special ordering
        return all_etfs


# ── Stock screening filters ─────────────────────────────────────────────────

def screen_by_sector(sectors: list[str] | None = None) -> list[str]:
    """
    Return S&P 500 symbols filtered to specific GICS sectors.
    If sectors is None, return all S&P 500 symbols.
    """
    constituents = get_sp500_constituents()
    if sectors is None:
        return [c["symbol"] for c in constituents]
    return [c["symbol"] for c in constituents if c.get("sector") in sectors]


def screen_stocks(
    sector: str | None = None,
    min_volume: int | None = None,
    min_market_cap: float | None = None,
    rsi_below: float | None = None,
    rsi_above: float | None = None,
    limit: int = 30,
) -> list[dict]:
    """
    Screen S&P 500 stocks by criteria. This is the tool-callable function
    the Claude agent can invoke mid-session to discover opportunities.

    Returns list of dicts with symbol, name, sector, and any computed metrics.
    """
    constituents = get_sp500_constituents()

    # Sector filter
    if sector:
        # Match partial sector names case-insensitively
        sector_lower = sector.lower()
        constituents = [
            c for c in constituents
            if sector_lower in c.get("sector", "").lower()
        ]

    results = []
    for c in constituents:
        symbol = c["symbol"]
        entry = {
            "symbol": symbol,
            "name": c.get("name", ""),
            "sector": c.get("sector", ""),
        }

        # Volume / market cap filters require yfinance call — only do if requested
        if min_volume is not None or min_market_cap is not None:
            try:
                info = yf.Ticker(symbol).info or {}
                vol = info.get("averageVolume", 0)
                cap = info.get("marketCap", 0)

                if min_volume and vol < min_volume:
                    continue
                if min_market_cap and cap < min_market_cap:
                    continue

                entry["avg_volume"] = vol
                entry["market_cap"] = cap
            except Exception:
                continue

        # RSI filter requires technical computation — expensive
        if rsi_below is not None or rsi_above is not None:
            try:
                from tools.market_data import get_technical_indicators
                tech = get_technical_indicators(symbol, period="3mo")
                rsi = tech.get("rsi_14")
                if rsi is None:
                    continue
                if rsi_below is not None and rsi > rsi_below:
                    continue
                if rsi_above is not None and rsi < rsi_above:
                    continue
                entry["rsi_14"] = rsi
            except Exception:
                continue

        results.append(entry)
        if len(results) >= limit:
            break

    return results


# ── Pre-filter: select representative stocks per sector ──────────────────────

def _select_sector_representatives(
    constituents: list[dict],
    max_per_sector: int = 5,
) -> list[str]:
    """
    Select top stocks from each sector to keep the watchlist manageable.
    Uses market cap (from yfinance) to pick the largest per sector.
    Falls back to first N alphabetically if market cap unavailable.
    """
    from collections import defaultdict

    by_sector: dict[str, list[dict]] = defaultdict(list)
    for c in constituents:
        by_sector[c.get("sector", "Other")].append(c)

    # Fetch market cap for ALL constituents in parallel so we don't
    # miss large-cap names that happen to sort late alphabetically.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    all_stocks = [s for stocks in by_sector.values() for s in stocks]

    def _fetch_mcap(stock: dict) -> None:
        try:
            info = yf.Ticker(stock["symbol"]).fast_info
            stock["_market_cap"] = getattr(info, "market_cap", 0) or 0
        except Exception:
            stock["_market_cap"] = 0

    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = [pool.submit(_fetch_mcap, s) for s in all_stocks]
        for f in as_completed(futures):
            f.result()  # propagate exceptions if any

    selected = []
    for sector, stocks in by_sector.items():
        stocks.sort(key=lambda x: x.get("_market_cap", 0), reverse=True)
        top = stocks[:max_per_sector]
        selected.extend([s["symbol"] for s in top])
        logger.debug(f"Sector '{sector}': selected {[s['symbol'] for s in top]}")

    return selected


# ── Emerging technology theme discovery ───────────────────────────────────────

_THEME_CACHE = os.path.join(_DATA_DIR, "theme_cache.json")
_THEME_TTL = 86400  # 24 hours — ETF holdings don't change intraday


def discover_theme_stocks(theme: str, limit: int = 15) -> list[dict]:
    """
    Discover stocks related to an emerging technology theme by extracting
    holdings from theme-specific ETFs.

    Examples: "quantum computing", "artificial intelligence", "cybersecurity",
    "clean energy", "genomics", "robotics", "electric vehicles", "space"

    Also searches S&P 500 sub-industry descriptions for keyword matches,
    catching large-cap exposure the ETFs might miss.

    Returns list of dicts: [{symbol, name, source, weight}, ...]
    """
    theme_lower = theme.lower().strip()

    # Check cache
    cache = _read_cache(_THEME_CACHE) or {}
    if theme_lower in cache:
        cached_entry = cache[theme_lower]
        # Check if cached entry is still fresh
        cached_time = cached_entry.get("_cached_at", 0)
        if time.time() - cached_time < _THEME_TTL:
            logger.debug(f"Theme cache hit for '{theme}'")
            return cached_entry.get("stocks", [])[:limit]

    stocks = []
    seen = set()

    # 1. Extract holdings from matching theme ETFs
    matched_etfs = []
    for theme_name, etfs in THEME_ETFS.items():
        if theme_lower in theme_name or theme_name in theme_lower:
            matched_etfs.extend(etfs)

    # Also try fuzzy matching on individual words
    if not matched_etfs:
        theme_words = set(theme_lower.split())
        for theme_name, etfs in THEME_ETFS.items():
            name_words = set(theme_name.split())
            if theme_words & name_words:  # any word overlap
                matched_etfs.extend(etfs)

    matched_etfs = list(dict.fromkeys(matched_etfs))  # dedup preserving order

    for etf_sym in matched_etfs:
        try:
            etf = yf.Ticker(etf_sym)
            data = etf.get_funds_data()
            if hasattr(data, "top_holdings") and data.top_holdings is not None:
                for sym, row in data.top_holdings.iterrows():
                    sym = str(sym).strip()
                    # Skip non-US tickers (contain dots like 6723.T, ABBN.SW)
                    if "." in sym or sym in seen:
                        continue
                    seen.add(sym)
                    name = row.get("Name", "") if hasattr(row, "get") else str(row.iloc[0]) if len(row) > 0 else ""
                    weight = row.get("Holding Percent", 0) if hasattr(row, "get") else 0
                    stocks.append({
                        "symbol": sym,
                        "name": name,
                        "source": f"ETF:{etf_sym}",
                        "weight": round(float(weight) * 100, 2) if weight else 0,
                    })
            logger.info(f"Theme '{theme}': extracted {len(stocks)} stocks from {etf_sym}")
        except Exception as e:
            logger.debug(f"Theme ETF {etf_sym} failed: {e}")

    # 2. Search S&P 500 sub-industry descriptions for keyword matches
    sp500 = get_sp500_constituents()
    for c in sp500:
        sym = c["symbol"]
        if sym in seen:
            continue
        sub_ind = c.get("sub_industry", "").lower()
        name = c.get("name", "").lower()
        # Match theme keywords against sub-industry and company name
        if any(word in sub_ind or word in name for word in theme_lower.split()):
            seen.add(sym)
            stocks.append({
                "symbol": sym,
                "name": c.get("name", ""),
                "source": f"S&P500:{c.get('sub_industry', '')}",
                "weight": 0,
            })

    # Sort: ETF holdings with weight first, then S&P 500 matches
    stocks.sort(key=lambda x: x.get("weight", 0), reverse=True)

    # Cache the result
    cache[theme_lower] = {
        "stocks": stocks,
        "_cached_at": time.time(),
        "_etfs_searched": matched_etfs,
    }
    _write_cache(_THEME_CACHE, cache)

    logger.info(f"Theme '{theme}': discovered {len(stocks)} stocks from {len(matched_etfs)} ETFs + S&P 500")
    return stocks[:limit]


def get_all_themes() -> list[str]:
    """Return all available theme names from the config."""
    return list(THEME_ETFS.keys())


def get_theme_watchlist(themes: list[str] | None = None, max_per_theme: int = 5) -> list[str]:
    """
    Build a watchlist from multiple emerging tech themes.
    If themes is None, selects from all themes.
    Returns deduplicated list of symbols.
    """
    if themes is None:
        themes = list(THEME_ETFS.keys())

    seen = set()
    symbols = []
    for theme in themes:
        stocks = discover_theme_stocks(theme, limit=max_per_theme)
        for s in stocks:
            sym = s["symbol"]
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)

    return symbols


# ── Main orchestrator ────────────────────────────────────────────────────────

def build_dynamic_watchlist(
    regime: str = "risk_on",
    max_stocks: int = 30,
    max_per_sector: int = 5,
    max_crypto: int = 5,
    max_etfs: int = 10,
    include_earnings: bool = True,
    include_themes: bool = True,
    themes: list[str] | None = None,
    max_theme_stocks: int = 10,
) -> dict:
    """
    Build the full trading watchlist dynamically.

    Returns
    -------
    dict with keys:
        stocks    : list[str] — filtered S&P 500 equities (top by sector)
        etfs      : list[str] — index/commodity ETFs
        crypto    : list[str] — top crypto by market cap
        earnings  : list[str] — stocks with upcoming earnings
        all       : list[str] — deduplicated union of everything
        metadata  : dict      — screener stats
    """
    # Check screener cache
    if _cache_is_fresh(_SCREENER_CACHE, _SCREENER_TTL):
        cached = _read_cache(_SCREENER_CACHE)
        if cached and isinstance(cached, dict) and "all" in cached:
            logger.info(f"Screener cache hit: {len(cached['all'])} symbols")
            return cached

    logger.info("Building dynamic watchlist...")
    start_time = time.time()

    # 1. S&P 500 stocks — select top by market cap per sector
    sp500 = get_sp500_constituents()
    stock_symbols = _select_sector_representatives(sp500, max_per_sector=max_per_sector)
    if len(stock_symbols) > max_stocks:
        stock_symbols = stock_symbols[:max_stocks]
    logger.info(f"Stocks: {len(stock_symbols)} selected from {len(sp500)} S&P 500")

    # 2. ETFs based on macro regime
    etf_symbols = get_etf_watchlist(regime=regime)[:max_etfs]
    logger.info(f"ETFs: {len(etf_symbols)} selected (regime={regime})")

    # 3. Crypto — top by market cap
    crypto_symbols = get_top_crypto(limit=max_crypto)
    logger.info(f"Crypto: {len(crypto_symbols)} discovered")

    # 4. Earnings plays — stocks with earnings in next 14 days
    earnings_symbols = []
    if include_earnings:
        try:
            from tools.earnings_calendar import scan_upcoming_earnings
            # Scan the full S&P 500 for upcoming earnings
            sp500_symbols = [c["symbol"] for c in sp500]
            upcoming = scan_upcoming_earnings(days_ahead=14, universe=sp500_symbols)
            earnings_symbols = [r["symbol"] for r in upcoming if r.get("symbol")]
            logger.info(f"Earnings: {len(earnings_symbols)} stocks reporting in next 14 days")
        except Exception as e:
            logger.warning(f"Earnings scan failed: {e}")

    # 5. Emerging tech themes — stocks from theme ETF holdings
    theme_symbols = []
    if include_themes:
        try:
            # Default: scan key high-growth themes
            if themes is None:
                themes = [
                    "quantum computing", "artificial intelligence",
                    "semiconductors", "cybersecurity", "clean energy",
                ]
            theme_symbols = get_theme_watchlist(
                themes=themes, max_per_theme=max_theme_stocks // max(len(themes), 1)
            )
            # Filter out any already in stock_symbols to avoid bloat
            theme_symbols = [s for s in theme_symbols if s not in set(stock_symbols)]
            if len(theme_symbols) > max_theme_stocks:
                theme_symbols = theme_symbols[:max_theme_stocks]
            logger.info(f"Themes: {len(theme_symbols)} emerging tech stocks from {len(themes)} themes")
        except Exception as e:
            logger.warning(f"Theme discovery failed: {e}")

    # 6. Web intelligence — first-mover discovery from SEC, Reddit, Finviz, GitHub
    web_intel_symbols = []
    try:
        from tools.web_intelligence import scan_emerging_stocks
        existing = set(stock_symbols + etf_symbols + crypto_symbols + earnings_symbols + theme_symbols)
        emerging = scan_emerging_stocks()
        for s in emerging:
            sym = s.get("symbol")
            if sym and sym not in existing and s.get("score", 0) >= 0.15:
                web_intel_symbols.append(sym)
                if len(web_intel_symbols) >= 15:
                    break
        logger.info(f"Web intelligence: {len(web_intel_symbols)} first-mover stocks "
                     f"(from {len(emerging)} scanned)")
    except Exception as e:
        logger.warning(f"Web intelligence scan failed: {e}")

    # 7. Deduplicate into unified list
    seen = set()
    all_symbols = []
    for sym in stock_symbols + etf_symbols + crypto_symbols + earnings_symbols + theme_symbols + web_intel_symbols:
        if sym not in seen:
            all_symbols.append(sym)
            seen.add(sym)

    elapsed = time.time() - start_time

    result = {
        "stocks": stock_symbols,
        "etfs": etf_symbols,
        "crypto": crypto_symbols,
        "earnings": earnings_symbols,
        "themes": theme_symbols,
        "web_intel": web_intel_symbols,
        "all": all_symbols,
        "metadata": {
            "sp500_count": len(sp500),
            "screened_at": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "regime": regime,
            "themes_searched": themes or [],
            "cache_hit": False,
        },
    }

    _write_cache(_SCREENER_CACHE, result)
    logger.info(
        f"Dynamic watchlist built: {len(all_symbols)} total symbols "
        f"({len(stock_symbols)} stocks, {len(etf_symbols)} ETFs, "
        f"{len(crypto_symbols)} crypto, {len(earnings_symbols)} earnings, "
        f"{len(theme_symbols)} themes, {len(web_intel_symbols)} web intel) "
        f"in {elapsed:.1f}s"
    )

    return result
