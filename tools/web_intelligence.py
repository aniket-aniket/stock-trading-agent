"""
Web intelligence tool — discovers emerging stocks from primary web sources
BEFORE they become mainstream.

Sources:
  A. SEC EDGAR — S-1/IPO filings, new company registrations
  B. Reddit   — Social buzz from wallstreetbets, stocks, pennystocks, smallcaps
  C. Finviz   — Small/micro cap screener, unusual volume, top gainers
  D. GitHub   — Trending repos mapped to publicly traded companies

The goal: find stocks before ETFs pick them up and before retail investors notice.
Be the smart money, not the follower.
"""

import json
import logging
import os
import re
import time
from datetime import datetime, timedelta

import requests

logger = logging.getLogger(__name__)

# ── Paths & TTLs ─────────────────────────────────────────────────────────────

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

_SEC_CACHE = os.path.join(_DATA_DIR, "sec_filings_cache.json")
_REDDIT_CACHE = os.path.join(_DATA_DIR, "reddit_buzz_cache.json")
_NEWS_CACHE = os.path.join(_DATA_DIR, "news_scan_cache.json")
_GITHUB_CACHE = os.path.join(_DATA_DIR, "github_trending_cache.json")
_INTEL_CACHE = os.path.join(_DATA_DIR, "web_intel_cache.json")
_TICKER_VALID_CACHE = os.path.join(_DATA_DIR, "ticker_validation_cache.json")

_SEC_TTL = 3600        # 1 hour (IPO filings don't change every minute)
_REDDIT_TTL = 120      # 2 minutes (social buzz moves fast)
_NEWS_TTL = 120        # 2 minutes (Finviz movers change intraday)
_GITHUB_TTL = 3600     # 1 hour (trending repos don't flip every minute)
_INTEL_TTL = 120       # 2 minutes (master cache)
_TICKER_TTL = 86400    # 24 hours (ticker validity is stable)

_UA = "StockTradingAgent/1.0 (research; contact@example.com)"


# ── Cache helpers (same pattern as stock_screener.py) ────────────────────────

def _cache_is_fresh(path: str, ttl: int) -> bool:
    if not os.path.exists(path):
        return False
    return (time.time() - os.path.getmtime(path)) < ttl


def _read_cache(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_cache(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"Cache write failed {path}: {e}")


# ── Rate limiter ─────────────────────────────────────────────────────────────

_LAST_REQUEST: dict[str, float] = {}
_RATE_LIMITS = {
    "reddit.com": 1.5,
    "efts.sec.gov": 0.15,
    "finviz.com": 1.0,
    "github.com": 1.0,
}


def _rate_limit(domain: str) -> None:
    """Sleep if needed to respect rate limits."""
    limit = _RATE_LIMITS.get(domain, 0.5)
    last = _LAST_REQUEST.get(domain, 0)
    elapsed = time.time() - last
    if elapsed < limit:
        time.sleep(limit - elapsed)
    _LAST_REQUEST[domain] = time.time()


def _get(url: str, domain: str, **kwargs) -> requests.Response | None:
    """Rate-limited GET request with error handling."""
    _rate_limit(domain)
    headers = kwargs.pop("headers", {})
    headers.setdefault("User-Agent", _UA)
    try:
        resp = requests.get(url, headers=headers, timeout=15, **kwargs)
        resp.raise_for_status()
        return resp
    except Exception as e:
        logger.warning(f"GET {url} failed: {e}")
        return None


# ── Ticker extraction & validation ───────────────────────────────────────────

_TICKER_STOPWORDS = {
    "A", "I", "CEO", "CFO", "CTO", "DD", "IT", "AI", "API", "US", "UK", "EU",
    "IPO", "ETF", "GDP", "CPI", "FED", "SEC", "FDA", "EPS", "PE", "PM", "AM",
    "RSI", "SMA", "ATH", "ATL", "OTC", "NYSE", "MOASS", "YOLO", "FOMO",
    "IMO", "TBH", "FYI", "PSA", "EDIT", "ALL", "ARE", "FOR", "THE",
    "HAS", "HIS", "HOW", "ITS", "MAY", "NEW", "NOW", "OLD", "ANY",
    "OUR", "OUT", "OWN", "SAY", "SHE", "TOO", "USE", "WAY", "WHO",
    "NOT", "BUT", "AND", "OR", "SO", "UP", "ON", "IN", "AT", "BY",
    "TO", "DO", "GO", "NO", "IF", "IS", "AS", "BE", "HE", "WE",
    "AN", "MY", "OF", "ER", "RE", "OK", "VS", "OP", "RN", "JK",
    "CEO", "COO", "CIO", "VP", "EVP", "SVP", "MD", "HR", "PR",
    "FAQ", "TL", "DR", "TLDR", "WSB", "DFV", "RH", "LOL", "WTF",
    "LMAO", "SMH", "BRB", "AMA", "TIL", "AFAIK", "ELI5",
    "CALLS", "PUTS", "SHORT", "LONG", "HOLD", "BUY", "SELL",
    "BEAR", "BULL", "DIP", "RIP", "PUMP", "DUMP",
    "FREE", "NEXT", "BEST", "TOP", "BIG", "HIGH", "LOW",
    "USD", "EUR", "GBP", "JPY", "CAD", "CNY",
}


def _extract_tickers(text: str) -> list[str]:
    """Extract potential ticker symbols from text."""
    # Match $TICKER format (most reliable)
    cashtags = re.findall(r'\$([A-Z]{1,5})\b', text.upper())
    # Match standalone uppercase 2-5 letter words
    bare = re.findall(r'\b([A-Z]{2,5})\b', text)
    all_tickers = list(dict.fromkeys(cashtags + bare))  # dedup, preserve order
    return [t for t in all_tickers if t not in _TICKER_STOPWORDS]


def _validate_ticker(symbol: str) -> bool:
    """Validate a ticker exists via yfinance (cached)."""
    cache = _read_cache(_TICKER_VALID_CACHE) or {}
    if symbol in cache:
        entry = cache[symbol]
        if time.time() - entry.get("_ts", 0) < _TICKER_TTL:
            return entry.get("valid", False)

    try:
        import yfinance as yf
        info = yf.Ticker(symbol).fast_info
        valid = hasattr(info, "market_cap") and (getattr(info, "market_cap", 0) or 0) > 0
    except Exception:
        valid = False

    cache[symbol] = {"valid": valid, "_ts": time.time()}
    _write_cache(_TICKER_VALID_CACHE, cache)
    return valid


def _get_known_tickers() -> set[str]:
    """Get all known valid tickers from S&P 500 cache for fast validation."""
    try:
        from tools.stock_screener import get_sp500_constituents
        return {c["symbol"] for c in get_sp500_constituents()}
    except Exception:
        return set()


# ── Source A: SEC EDGAR (S-1 filings / IPOs) ────────────────────────────────

def _scan_sec_filings(days_back: int = 90) -> list[dict]:
    """
    Scan SEC EDGAR for recent S-1 filings (IPO registrations).
    These are companies about to go public — the earliest possible signal.
    """
    if _cache_is_fresh(_SEC_CACHE, _SEC_TTL):
        cached = _read_cache(_SEC_CACHE)
        if cached:
            return cached

    results = []
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    url = "https://efts.sec.gov/LATEST/search-index"
    headers = {
        "User-Agent": _UA,
        "Accept": "application/json",
    }

    for form_type in ["S-1", "S-1/A"]:
        try:
            _rate_limit("efts.sec.gov")
            resp = requests.get(
                url,
                params={
                    "q": f"formType:\"{form_type}\"",
                    "dateRange": "custom",
                    "startdt": start_date,
                    "enddt": end_date,
                    "from": "0",
                    "size": "50",
                },
                headers=headers,
                timeout=15,
            )

            if resp.status_code == 200:
                data = resp.json()
                hits = data.get("hits", {}).get("hits", [])
                for hit in hits:
                    src = hit.get("_source", {})
                    display_names = src.get("display_names", [])
                    file_date = src.get("file_date", "")
                    form = src.get("form_type", form_type)

                    for name in display_names:
                        ticker_match = re.search(r'\(([A-Z]{1,5})\)', name)
                        ticker = ticker_match.group(1) if ticker_match else None
                        company = re.sub(r'\s*\([^)]*\)\s*', '', name).strip()

                        results.append({
                            "symbol": ticker,
                            "name": company,
                            "source": f"SEC:{form}",
                            "signal": "IPO filing" if form == "S-1" else "IPO amendment",
                            "date": file_date,
                        })

                logger.info(f"SEC {form_type}: found {len(hits)} filings")
            else:
                logger.warning(f"SEC EDGAR returned {resp.status_code} for {form_type}")

        except Exception as e:
            logger.warning(f"SEC EDGAR scan failed for {form_type}: {e}")

    # Dedup by symbol
    seen = set()
    deduped = []
    for r in results:
        sym = r.get("symbol")
        if sym and sym not in seen:
            seen.add(sym)
            deduped.append(r)

    _write_cache(_SEC_CACHE, deduped)
    logger.info(f"SEC scan complete: {len(deduped)} unique filings")
    return deduped


# ── Source B: Reddit social buzz ─────────────────────────────────────────────

def _scan_reddit_buzz(
    subreddits: list[str] | None = None,
    limit_per_sub: int = 50,
) -> list[dict]:
    """
    Scan Reddit for stocks getting unusual social attention.
    Uses the public .json endpoint (no OAuth needed).
    """
    if _cache_is_fresh(_REDDIT_CACHE, _REDDIT_TTL):
        cached = _read_cache(_REDDIT_CACHE)
        if cached:
            return cached

    if subreddits is None:
        subreddits = ["wallstreetbets", "stocks", "investing", "pennystocks", "smallstreetbets"]

    known_tickers = _get_known_tickers()
    ticker_data: dict[str, dict] = {}  # symbol -> aggregated data

    for sub in subreddits:
        try:
            url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit_per_sub}"
            resp = _get(url, "reddit.com")
            if not resp:
                continue

            data = resp.json()
            posts = data.get("data", {}).get("children", [])

            for post in posts:
                pdata = post.get("data", {})
                title = pdata.get("title", "")
                selftext = pdata.get("selftext", "")[:500]  # limit text
                ups = pdata.get("ups", 0)
                num_comments = pdata.get("num_comments", 0)
                created = pdata.get("created_utc", 0)

                # Extract tickers from title + body
                tickers = _extract_tickers(title + " " + selftext)

                for ticker in tickers:
                    if ticker not in ticker_data:
                        ticker_data[ticker] = {
                            "symbol": ticker,
                            "mentions": 0,
                            "upvotes": 0,
                            "comments": 0,
                            "subreddits": set(),
                            "sample_titles": [],
                            "bullish_count": 0,
                            "bearish_count": 0,
                        }

                    td = ticker_data[ticker]
                    td["mentions"] += 1
                    td["upvotes"] += ups
                    td["comments"] += num_comments
                    td["subreddits"].add(sub)
                    if len(td["sample_titles"]) < 3:
                        td["sample_titles"].append(title[:100])

                    # Basic sentiment from title
                    title_lower = title.lower()
                    bullish_words = ["buy", "calls", "moon", "undervalued", "bullish",
                                    "long", "rocket", "breakout", "squeeze", "gem"]
                    bearish_words = ["puts", "short", "overvalued", "bearish",
                                    "sell", "dump", "crash", "avoid", "scam"]
                    td["bullish_count"] += sum(1 for w in bullish_words if w in title_lower)
                    td["bearish_count"] += sum(1 for w in bearish_words if w in title_lower)

            logger.info(f"Reddit r/{sub}: scanned {len(posts)} posts")

        except Exception as e:
            logger.warning(f"Reddit r/{sub} scan failed: {e}")

    # Score and sort
    results = []
    for sym, td in ticker_data.items():
        if td["mentions"] < 2:
            continue  # skip single mentions (noise)

        # Only include if it's a known ticker or validates via yfinance
        if sym not in known_tickers:
            if not _validate_ticker(sym):
                continue

        # Determine sentiment
        if td["bullish_count"] > td["bearish_count"] * 1.5:
            sentiment = "bullish"
        elif td["bearish_count"] > td["bullish_count"] * 1.5:
            sentiment = "bearish"
        else:
            sentiment = "mixed"

        # Buzz score: normalized 0-1 based on mentions * log(upvotes)
        import math
        raw_score = td["mentions"] * math.log1p(td["upvotes"])
        buzz_score = min(raw_score / 100.0, 1.0)  # normalize

        results.append({
            "symbol": sym,
            "mentions": td["mentions"],
            "upvotes": td["upvotes"],
            "comments": td["comments"],
            "subreddits": sorted(td["subreddits"]),
            "sentiment": sentiment,
            "buzz_score": round(buzz_score, 3),
            "sample_titles": td["sample_titles"],
        })

    results.sort(key=lambda x: x["buzz_score"], reverse=True)
    _write_cache(_REDDIT_CACHE, results)
    logger.info(f"Reddit scan complete: {len(results)} buzzing stocks")
    return results


# ── Source C: Finviz small-cap screener ──────────────────────────────────────

def _scan_finviz_screener() -> list[dict]:
    """
    Scrape Finviz for small/micro cap stocks with unusual volume or big moves.
    This catches stocks gaining momentum before they hit mainstream radar.
    """
    if _cache_is_fresh(_NEWS_CACHE, _NEWS_TTL):
        cached = _read_cache(_NEWS_CACHE)
        if cached:
            return cached

    results = []

    # Scan: small-cap, high relative volume, positive performance
    screens = [
        # Small cap, unusual volume, up today
        ("small_cap_volume", "v=111&f=cap_smallover,sh_relvol_o2,ta_perf_dup&ft=4&o=-change"),
        # Micro cap gainers (the real early-stage stocks)
        ("micro_cap_gainers", "v=111&f=cap_micro,ta_perf_dup&ft=4&o=-change"),
        # New highs in small caps
        ("new_highs", "v=111&f=cap_smallover,ta_newhigh&ft=4&o=-change"),
    ]

    for scan_name, params in screens:
        try:
            url = f"https://finviz.com/screener.ashx?{params}"
            resp = _get(url, "finviz.com", headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            })
            if not resp:
                continue

            html = resp.text

            # Extract ticker symbols from Finviz HTML table
            # Finviz puts tickers in <a class="screener-link-primary"> tags
            ticker_pattern = r'<a[^>]*class="screener-link-primary"[^>]*>([A-Z]{1,5})</a>'
            tickers = re.findall(ticker_pattern, html)

            if not tickers:
                # Alternative pattern
                ticker_pattern = r'href="quote\.ashx\?t=([A-Z]{1,5})"'
                tickers = re.findall(ticker_pattern, html)

            for ticker in tickers[:20]:  # limit to top 20 per screen
                results.append({
                    "symbol": ticker,
                    "source": f"finviz:{scan_name}",
                    "signal": scan_name.replace("_", " "),
                })

            logger.info(f"Finviz {scan_name}: found {len(tickers)} stocks")

        except Exception as e:
            logger.warning(f"Finviz {scan_name} scan failed: {e}")

    # Dedup
    seen = set()
    deduped = []
    for r in results:
        sym = r["symbol"]
        if sym not in seen:
            seen.add(sym)
            deduped.append(r)

    _write_cache(_NEWS_CACHE, deduped)
    logger.info(f"Finviz scan complete: {len(deduped)} unique stocks")
    return deduped


# ── Source D: GitHub trending → company mapping ──────────────────────────────

_GITHUB_ORG_TO_TICKER = {
    "microsoft": "MSFT", "google": "GOOGL", "meta": "META", "facebook": "META",
    "nvidia": "NVDA", "apple": "AAPL", "amazon": "AMZN", "aws": "AMZN",
    "salesforce": "CRM", "ibm": "IBM", "oracle": "ORCL", "intel": "INTC",
    "palantir": "PLTR", "snowflake": "SNOW", "datadog": "DDOG",
    "cloudflare": "NET", "hashicorp": "HCP", "elastic": "ESTC",
    "confluent": "CFLT", "mongodb": "MDB", "gitlab": "GTLB",
    "fastly": "FSLY", "twilio": "TWLO", "okta": "OKTA",
    "crowdstrike": "CRWD", "paloaltonetworks": "PANW", "zscaler": "ZS",
    "sentinelone": "S", "fortinet": "FTNT",
    "tesla": "TSLA", "openai": None,  # not public
    "anthropic": None,  # not public
    "huggingface": None,  # not public
    "vercel": None, "supabase": None,
    "databricks": None, "stripe": None,
    "shopify": "SHOP", "square": "SQ", "block": "SQ",
    "coinbase": "COIN", "robinhood": "HOOD", "plaid": None,
    "roblox": "RBLX", "unity": "U", "epicgames": None,
    "adobe": "ADBE", "figma": None, "canva": None,
    "zoom": "ZM", "docusign": "DOCU", "asana": "ASAN",
    "atlassian": "TEAM", "jfrog": "FROG", "dynatrace": "DT",
    "splunk": None,  # acquired by Cisco
    "amd": "AMD", "qualcomm": "QCOM", "broadcom": "AVGO",
    "servicenow": "NOW", "workday": "WDAY",
    "pagerduty": "PD", "newrelic": None,  # acquired
    "uber": "UBER", "lyft": "LYFT", "doordash": "DASH",
    "airbnb": "ABNB", "instacart": "CART",
    "ionq": "IONQ", "rigetti": "RGTI", "quantumscape": "QS",
    "archer": "ACHR", "joby": "JOBY", "lilium": "LILM",
    "rocket-lab": "RKLB", "rocketlab": "RKLB",
    "nio": "NIO", "rivian": "RIVN", "lucid": "LCID",
}


def _scan_github_trending() -> list[dict]:
    """
    Scan GitHub trending repos and map organizations to public companies.
    When a company's open-source project is trending, it signals developer
    adoption and potential future revenue growth.
    """
    if _cache_is_fresh(_GITHUB_CACHE, _GITHUB_TTL):
        cached = _read_cache(_GITHUB_CACHE)
        if cached:
            return cached

    results = []
    seen_tickers = set()

    for timeframe in ["daily", "weekly"]:
        try:
            url = f"https://github.com/trending?since={timeframe}"
            resp = _get(url, "github.com")
            if not resp:
                continue

            html = resp.text

            # Extract repo paths: /org/repo from trending page
            repo_pattern = r'href="/([^/]+)/([^/"]+)"[^>]*class="[^"]*"'
            # More robust: look for the repo links in article elements
            article_pattern = r'<article[^>]*>.*?href="/([^/]+/[^/"]+)".*?</article>'
            repos = re.findall(r'href="/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)"', html)

            # Dedup repos
            repos = list(dict.fromkeys(repos))

            for repo_path in repos[:50]:
                org = repo_path.split("/")[0].lower().strip()

                # Check if org maps to a public company
                ticker = _GITHUB_ORG_TO_TICKER.get(org)
                if ticker and ticker not in seen_tickers:
                    seen_tickers.add(ticker)
                    results.append({
                        "symbol": ticker,
                        "source": f"github:{timeframe}",
                        "signal": f"trending repo: {repo_path}",
                        "repo": repo_path,
                    })

            logger.info(f"GitHub trending ({timeframe}): scanned {len(repos)} repos, "
                        f"matched {len(results)} companies")

        except Exception as e:
            logger.warning(f"GitHub trending scan failed ({timeframe}): {e}")

    _write_cache(_GITHUB_CACHE, results)
    logger.info(f"GitHub scan complete: {len(results)} matched companies")
    return results


# ── Public API #1: scan_emerging_stocks ──────────────────────────────────────

def scan_emerging_stocks(theme: str | None = None) -> list[dict]:
    """
    Master discovery function. Aggregates all web intelligence sources,
    scores and deduplicates results.

    Parameters
    ----------
    theme : str, optional
        Focus theme like "quantum computing", "AI chips", "fusion energy".
        If None, runs a broad scan across all sources.

    Returns
    -------
    list[dict]
        Each dict: symbol, name, sources, signals, score, mentions, market_cap_category
    """
    if _cache_is_fresh(_INTEL_CACHE, _INTEL_TTL):
        cached = _read_cache(_INTEL_CACHE)
        if cached and isinstance(cached, list):
            if theme:
                theme_lower = theme.lower()
                filtered = [s for s in cached
                            if theme_lower in " ".join(s.get("signals", [])).lower()
                            or theme_lower in s.get("name", "").lower()]
                if filtered:
                    return filtered
            else:
                return cached

    # Gather from all sources
    all_stocks: dict[str, dict] = {}  # symbol -> merged data

    def _merge(symbol, name="", source="", signal="", mentions=1, upvotes=0):
        if not symbol or symbol in _TICKER_STOPWORDS:
            return
        if symbol not in all_stocks:
            all_stocks[symbol] = {
                "symbol": symbol,
                "name": name or "",
                "sources": set(),
                "signals": [],
                "mentions": 0,
                "upvotes": 0,
            }
        s = all_stocks[symbol]
        if name and not s["name"]:
            s["name"] = name
        s["sources"].add(source.split(":")[0])  # just the source type
        if signal and signal not in s["signals"]:
            s["signals"].append(signal)
        s["mentions"] += mentions
        s["upvotes"] += upvotes

    # Source A: SEC EDGAR
    try:
        sec_results = _scan_sec_filings(days_back=90)
        for r in sec_results:
            _merge(r.get("symbol"), r.get("name"), r.get("source", "SEC"),
                   r.get("signal", "IPO filing"))
    except Exception as e:
        logger.warning(f"SEC source failed: {e}")

    # Source B: Reddit
    try:
        reddit_results = _scan_reddit_buzz()
        for r in reddit_results:
            _merge(r["symbol"], source="reddit",
                   signal=f"reddit buzz (sentiment: {r.get('sentiment', '?')})",
                   mentions=r.get("mentions", 1), upvotes=r.get("upvotes", 0))
    except Exception as e:
        logger.warning(f"Reddit source failed: {e}")

    # Source C: Finviz
    try:
        finviz_results = _scan_finviz_screener()
        for r in finviz_results:
            _merge(r["symbol"], source="finviz", signal=r.get("signal", "screener match"))
    except Exception as e:
        logger.warning(f"Finviz source failed: {e}")

    # Source D: GitHub
    try:
        github_results = _scan_github_trending()
        for r in github_results:
            _merge(r["symbol"], source="github",
                   signal=r.get("signal", "trending on GitHub"))
    except Exception as e:
        logger.warning(f"GitHub source failed: {e}")

    # Score each stock
    import math
    results = []
    for sym, data in all_stocks.items():
        score = 0.0
        num_sources = len(data["sources"])

        # Multi-source bonus (the strongest signal)
        if num_sources >= 3:
            score += 0.5
        elif num_sources >= 2:
            score += 0.3

        # SEC filing is a strong early signal
        if "SEC" in data["sources"]:
            score += 0.2

        # Reddit momentum
        if "reddit" in data["sources"]:
            score += min(0.3, data["mentions"] * 0.05)
            score += min(0.2, math.log1p(data["upvotes"]) * 0.02)

        # Finviz screener match
        if "finviz" in data["sources"]:
            score += 0.15

        # GitHub trending (tech company adoption signal)
        if "github" in data["sources"]:
            score += 0.1

        # Cap at 1.0
        score = min(round(score, 3), 1.0)

        results.append({
            "symbol": sym,
            "name": data["name"],
            "sources": sorted(data["sources"]),
            "signals": data["signals"],
            "score": score,
            "mentions": data["mentions"],
            "source_count": num_sources,
        })

    # Sort by score descending
    results.sort(key=lambda x: x["score"], reverse=True)

    # Theme filter
    if theme:
        theme_lower = theme.lower()
        theme_filtered = [
            s for s in results
            if theme_lower in " ".join(s.get("signals", [])).lower()
            or theme_lower in s.get("name", "").lower()
        ]
        if theme_filtered:
            results = theme_filtered

    _write_cache(_INTEL_CACHE, results)
    logger.info(f"Web intelligence scan complete: {len(results)} emerging stocks discovered")
    return results[:30]  # limit output


# ── Public API #2: get_social_buzz ───────────────────────────────────────────

def get_social_buzz() -> list[dict]:
    """
    Find stocks getting unusual social media attention on Reddit.
    Returns mention counts, upvotes, sentiment, and sample post titles.
    """
    return _scan_reddit_buzz()


# ── Public API #3: scan_breakthrough_news ────────────────────────────────────

def scan_breakthrough_news() -> list[dict]:
    """
    Scan for companies making technology breakthroughs, IPO filings,
    and gaining momentum on financial screeners.
    Combines SEC filings + Finviz unusual activity.
    """
    results = []

    # SEC: recent IPO filings
    try:
        sec = _scan_sec_filings(days_back=60)
        for r in sec:
            if r.get("symbol"):
                results.append({
                    "symbol": r["symbol"],
                    "name": r.get("name", ""),
                    "headline": f"{r.get('name', r['symbol'])} filed {r.get('signal', 'S-1')} with SEC",
                    "source": "SEC EDGAR",
                    "category": "ipo",
                    "date": r.get("date", ""),
                })
    except Exception as e:
        logger.warning(f"SEC scan for breakthroughs failed: {e}")

    # Finviz: unusual movers (proxy for breakthrough catalysts)
    try:
        finviz = _scan_finviz_screener()
        for r in finviz:
            results.append({
                "symbol": r["symbol"],
                "name": "",
                "headline": f"{r['symbol']} detected: {r.get('signal', 'unusual activity')}",
                "source": "Finviz",
                "category": r.get("signal", "momentum"),
                "date": datetime.now().strftime("%Y-%m-%d"),
            })
    except Exception as e:
        logger.warning(f"Finviz scan for breakthroughs failed: {e}")

    return results
