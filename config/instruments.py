"""
Instrument registry — defines tradeable instrument *classes* that cannot be
dynamically discovered (ETFs are products, not index members; crypto pairs
need known symbol formats).

This is CONFIGURATION, not a watchlist. The screener filters these
dynamically by volume, technicals, and macro regime relevance.
"""

# ── ETF instruments by category ──────────────────────────────────────────────
# These are financial products (not companies) — they don't appear in S&P 500
# scrapes. New ETFs can be added here as they launch.

ETF_INSTRUMENTS = {
    "index": ["SPY", "QQQ", "DIA", "IWM"],
    "commodity": ["GLD", "SLV", "USO", "UNG"],
    "sector": ["XLF", "XLE", "XLV", "XLK", "XLI", "XLY", "XLP"],
    "bond": ["TLT", "SHY", "HYG"],
}

# ── Crypto fallback list ─────────────────────────────────────────────────────
# Used when CoinGecko API is unavailable. Primary source is live API discovery.

CRYPTO_FALLBACK = [
    "BTC/USD", "ETH/USD", "SOL/USD", "DOGE/USD", "AVAX/USD",
    "ADA/USD", "DOT/USD", "LINK/USD", "XRP/USD", "MATIC/USD",
]

# CoinGecko ID -> yfinance symbol mapping for crypto discovery
COINGECKO_TO_YFINANCE = {
    "bitcoin": "BTC/USD",
    "ethereum": "ETH/USD",
    "solana": "SOL/USD",
    "dogecoin": "DOGE/USD",
    "avalanche-2": "AVAX/USD",
    "cardano": "ADA/USD",
    "polkadot": "DOT/USD",
    "chainlink": "LINK/USD",
    "ripple": "XRP/USD",
    "matic-network": "MATIC/USD",
    "uniswap": "UNI/USD",
    "litecoin": "LTC/USD",
    "near": "NEAR/USD",
    "stellar": "XLM/USD",
    "internet-computer": "ICP/USD",
    "shiba-inu": "SHIB/USD",
    "tron": "TRX/USD",
    "polygon-ecosystem-token": "POL/USD",
}

# ── GICS sector name -> internal bucket mapping ─────────────────────────────
# Wikipedia's S&P 500 table uses GICS sector names; we map to bucket names
# used by the risk manager for sector exposure tracking.

GICS_SECTOR_MAP = {
    "Information Technology": "tech",
    "Communication Services": "tech",      # META, GOOGL, NFLX etc.
    "Consumer Discretionary": "consumer",
    "Consumer Staples": "consumer",
    "Health Care": "healthcare",
    "Financials": "financials",
    "Industrials": "industrials",
    "Energy": "energy",
    "Materials": "materials",
    "Utilities": "utilities",
    "Real Estate": "real_estate",
}


# ── Emerging technology themes -> ETF mapping ────────────────────────────────
# Maps investment themes to ETFs that hold stocks in those themes.
# The screener extracts actual holdings from these ETFs dynamically —
# so when an ETF rebalances (adds/removes stocks), we pick it up automatically.
# Each theme maps to one or more ETFs; holdings are merged and deduplicated.

THEME_ETFS = {
    "quantum computing": ["QTUM"],
    "artificial intelligence": ["BOTZ", "ROBT", "AIQ"],
    "semiconductors": ["SMH", "SOXX"],
    "cybersecurity": ["CIBR", "HACK", "BUG"],
    "clean energy": ["ICLN", "TAN", "QCLN"],
    "genomics": ["ARKG", "XBI"],
    "robotics": ["BOTZ", "ROBO"],
    "space": ["UFO", "ARKX"],
    "blockchain": ["BLOK"],
    "electric vehicles": ["DRIV", "IDRV"],
    "disruptive innovation": ["ARKK", "ARKW"],
    "fintech": ["ARKF", "FINX"],
    "cloud computing": ["SKYY", "WCLD"],
    "3d printing": ["PRNT"],
    "biotech": ["XBI", "IBB", "ARKG"],
}


def get_all_etf_tickers() -> list[str]:
    """Flatten the ETF instruments dict into a single list of tickers."""
    tickers = []
    for category_tickers in ETF_INSTRUMENTS.values():
        tickers.extend(category_tickers)
    return tickers


def get_etf_category(symbol: str) -> str | None:
    """Return the ETF category for a given symbol, or None if not an ETF."""
    for category, tickers in ETF_INSTRUMENTS.items():
        if symbol in tickers:
            return category
    return None
