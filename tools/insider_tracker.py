"""
Insider Transaction Tracker — monitors SEC Form 4 filings to detect when
corporate insiders are buying or selling their own stock.

Why insider buying is one of the strongest signals in equity markets:

  1. Information asymmetry: Insiders (CEOs, CFOs, directors) know more about
     their company's future than any outside analyst. When they spend their
     own money buying shares on the open market, they're betting their personal
     wealth that the stock is undervalued.

  2. Asymmetric reliability: Insider SELLS are noisy — executives sell for
     taxes, diversification, divorce, house purchases. Insider BUYS have only
     one explanation: they believe the stock is going up.

  3. Cluster buys are the strongest signal: a single director buying $50k is
     interesting. Three C-suite officers buying $500k+ each in the same month
     is a screaming buy signal. Academic research (Lakonishok & Lee, 2001)
     shows cluster insider buying predicts 12-month outperformance of 5-8%.

  4. Rank matters: CEO/CFO buys carry 2-3x the predictive weight of director
     buys. These are the people with the deepest operational visibility.

Data source: yfinance's insider_transactions and insider_purchases DataFrames,
which pull from SEC Form 4 filings. Cached for 24 hours since insider filings
are typically posted after market close and don't change intraday.
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Any

import yfinance as yf

logger = logging.getLogger("insider_tracker")

# ── Cache ────────────────────────────────────────────────────────────────────

_cache: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 86400  # 24 hours — insider filings don't change intraday

# ── Insider rank weights ─────────────────────────────────────────────────────
# Higher weight = more predictive signal when this person buys/sells.

_RANK_WEIGHTS: dict[str, float] = {
    "chief executive officer": 1.0,
    "ceo": 1.0,
    "chief financial officer": 0.9,
    "cfo": 0.9,
    "chief operating officer": 0.85,
    "coo": 0.85,
    "chief technology officer": 0.8,
    "cto": 0.8,
    "president": 0.8,
    "chairman": 0.75,
    "vice chairman": 0.7,
    "executive vice president": 0.7,
    "evp": 0.7,
    "senior vice president": 0.65,
    "svp": 0.65,
    "vice president": 0.6,
    "vp": 0.6,
    "general counsel": 0.6,
    "treasurer": 0.55,
    "controller": 0.55,
    "director": 0.5,
    "10% owner": 0.45,
    "officer": 0.5,
}


def _get_rank_weight(title: str) -> float:
    """Map an insider's title/relationship to a predictive weight (0.0-1.0).

    Matches against known role keywords, falling back to 0.4 for unrecognized
    titles.  Checks longest matches first so "chief executive officer" beats
    a bare "officer" match.
    """
    if not title:
        return 0.4
    title_lower = title.lower().strip()
    # Try exact match first
    if title_lower in _RANK_WEIGHTS:
        return _RANK_WEIGHTS[title_lower]
    # Substring match — check longer keys first to avoid "officer" matching
    # before "chief executive officer"
    for role, weight in sorted(_RANK_WEIGHTS.items(), key=lambda x: -len(x[0])):
        if role in title_lower:
            return weight
    return 0.4


def _classify_transaction(text: str) -> str | None:
    """Classify a transaction string as 'buy', 'sell', or None (option/gift/etc).

    yfinance insider_transactions typically contain values like:
      - 'Purchase', 'Buy'
      - 'Sale', 'Sell', 'Automatic Sell'
      - 'Option Exercise', 'Gift', 'Conversion'
    """
    if not text:
        return None
    t = text.lower().strip()
    if any(kw in t for kw in ("purchase", "buy")):
        return "buy"
    if any(kw in t for kw in ("sale", "sell")):
        return "sell"
    # Option exercises, gifts, conversions are not directional signals
    return None


def _parse_date(val: Any) -> datetime | None:
    """Coerce various date formats to datetime."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val
    try:
        import pandas as pd
        if isinstance(val, pd.Timestamp):
            return val.to_pydatetime()
    except Exception:
        pass
    if isinstance(val, str):
        for fmt in ("%Y-%m-%d", "%b %d, %Y", "%m/%d/%Y", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(val.strip(), fmt)
            except ValueError:
                continue
    return None


# ── Main entry point ────────────────────────────────────────────────────────

def get_insider_activity(symbol: str, lookback_days: int = 90) -> dict:
    """
    Analyze insider transaction activity for a given stock symbol.

    Pulls Form 4 data via yfinance (insider_transactions + insider_purchases),
    summarizes buying/selling activity, and computes a directional signal
    with confidence score.

    Parameters
    ----------
    symbol : str
        Ticker symbol (e.g. "AAPL", "NVDA").
    lookback_days : int
        Number of days to look back for transactions (default 90).

    Returns
    -------
    dict
        Keys:
          symbol              — the ticker
          net_buys            — count of buy transactions in window
          net_sells           — count of sell transactions in window
          total_buy_value     — aggregate dollar value of buys
          total_sell_value    — aggregate dollar value of sells
          unique_buyers       — count of distinct insiders buying
          unique_sellers      — count of distinct insiders selling
          insider_signal      — "strong_buy" | "buy" | "neutral" | "sell" | "strong_sell"
          insider_confidence  — 0.0 to 1.0
          top_transactions    — list of the most significant individual transactions
          aggregate_purchases — summary from yfinance insider_purchases (if available)
          cached              — whether this result came from cache
          error               — error message, if any
    """
    now = time.time()

    # Cache hit
    if symbol in _cache:
        ts, result = _cache[symbol]
        if now - ts < _CACHE_TTL:
            out = dict(result)
            out["cached"] = True
            return out

    cutoff = datetime.now() - timedelta(days=lookback_days)
    result: dict[str, Any] = {
        "symbol": symbol,
        "net_buys": 0,
        "net_sells": 0,
        "total_buy_value": 0.0,
        "total_sell_value": 0.0,
        "unique_buyers": set(),
        "unique_sellers": set(),
        "insider_signal": "neutral",
        "insider_confidence": 0.0,
        "top_transactions": [],
        "aggregate_purchases": None,
        "cached": False,
        "error": None,
    }

    try:
        ticker = yf.Ticker(symbol)

        # ── Detailed transactions (insider_transactions) ─────────────────
        txns = ticker.insider_transactions
        if txns is not None and not txns.empty:
            # Normalize column names to lowercase for resilient parsing.
            # yfinance column names vary across versions.
            txns.columns = [c.lower().strip() for c in txns.columns]

            all_txns: list[dict] = []

            for _, row in txns.iterrows():
                # Date — try multiple column names
                date_val = None
                for col in ("start date", "date", "startdate", "filing date"):
                    if col in row.index:
                        date_val = _parse_date(row[col])
                        if date_val:
                            break
                if date_val and date_val < cutoff:
                    continue  # outside lookback window

                # Transaction type
                tx_text = ""
                for col in ("transaction", "text", "type", "transaction type"):
                    if col in row.index and row[col]:
                        tx_text = str(row[col])
                        break
                direction = _classify_transaction(tx_text)
                if direction is None:
                    continue  # skip option exercises, gifts, etc.

                # Shares and value
                shares = 0
                for col in ("shares", "number of shares", "qty"):
                    if col in row.index:
                        try:
                            shares = abs(int(float(row[col])))
                            break
                        except (ValueError, TypeError):
                            pass

                value = 0.0
                for col in ("value", "dollar value", "amount"):
                    if col in row.index:
                        try:
                            value = abs(float(row[col]))
                            break
                        except (ValueError, TypeError):
                            pass

                # Insider name / title
                insider_name = ""
                for col in ("insider trading", "insider", "name", "reporting owner"):
                    if col in row.index and row[col]:
                        insider_name = str(row[col]).strip()
                        break

                insider_title = ""
                for col in ("relationship", "title", "position", "insider title"):
                    if col in row.index and row[col]:
                        insider_title = str(row[col]).strip()
                        break

                rank_weight = _get_rank_weight(insider_title or insider_name)

                txn_record = {
                    "date": date_val.strftime("%Y-%m-%d") if date_val else "unknown",
                    "insider": insider_name,
                    "title": insider_title,
                    "direction": direction,
                    "shares": shares,
                    "value": value,
                    "rank_weight": rank_weight,
                }
                all_txns.append(txn_record)

                # Accumulate
                if direction == "buy":
                    result["net_buys"] += 1
                    result["total_buy_value"] += value
                    result["unique_buyers"].add(insider_name)
                elif direction == "sell":
                    result["net_sells"] += 1
                    result["total_sell_value"] += value
                    result["unique_sellers"].add(insider_name)

            # Keep top transactions sorted by value descending
            all_txns.sort(key=lambda t: t["value"], reverse=True)
            result["top_transactions"] = all_txns[:10]

        # ── Aggregate insider purchases (insider_purchases) ──────────────
        try:
            purchases = ticker.insider_purchases
            if purchases is not None and not purchases.empty:
                purchases.columns = [c.lower().strip() for c in purchases.columns]
                agg = {}
                for _, row in purchases.iterrows():
                    for col in purchases.columns:
                        agg[col] = _coerce_value(row[col])
                result["aggregate_purchases"] = agg
        except Exception as e:
            logger.debug(f"insider_purchases unavailable for {symbol}: {e}")

    except Exception as e:
        logger.warning(f"Failed to fetch insider data for {symbol}: {e}")
        result["error"] = str(e)

    # Convert sets to counts (sets aren't JSON-serializable for caching)
    unique_buyers = len(result["unique_buyers"])
    unique_sellers = len(result["unique_sellers"])
    result["unique_buyers"] = unique_buyers
    result["unique_sellers"] = unique_sellers

    # ── Compute signal and confidence ────────────────────────────────────
    result["insider_signal"], result["insider_confidence"] = _compute_signal(
        net_buys=result["net_buys"],
        net_sells=result["net_sells"],
        total_buy_value=result["total_buy_value"],
        total_sell_value=result["total_sell_value"],
        unique_buyers=unique_buyers,
        unique_sellers=unique_sellers,
        top_transactions=result["top_transactions"],
    )

    _cache[symbol] = (now, result)
    logger.info(
        f"{symbol}: buys={result['net_buys']} sells={result['net_sells']} "
        f"buy_val=${result['total_buy_value']:,.0f} sell_val=${result['total_sell_value']:,.0f} "
        f"signal={result['insider_signal']} conf={result['insider_confidence']:.2f}"
    )
    return result


def _coerce_value(val: Any) -> Any:
    """Convert pandas/numpy types to native Python for JSON serialization."""
    if val is None:
        return None
    try:
        import numpy as np
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating,)):
            return float(val)
        if isinstance(val, (np.bool_,)):
            return bool(val)
    except ImportError:
        pass
    try:
        import pandas as pd
        if isinstance(val, pd.Timestamp):
            return val.isoformat()
        if pd.isna(val):
            return None
    except (ImportError, TypeError, ValueError):
        pass
    return val


def _compute_signal(
    net_buys: int,
    net_sells: int,
    total_buy_value: float,
    total_sell_value: float,
    unique_buyers: int,
    unique_sellers: int,
    top_transactions: list[dict],
) -> tuple[str, float]:
    """
    Determine insider_signal and insider_confidence from aggregated data.

    Signal levels:
      strong_buy  — multiple insiders cluster-buying with >$1M total value
      buy         — net buying activity, meaningful dollar amounts
      neutral     — no clear directional signal
      sell        — net selling activity
      strong_sell — C-suite officers dumping significant holdings

    Confidence (0.0-1.0) is a composite of:
      - number of distinct buyers/sellers
      - dollar magnitude
      - recency of transactions
      - rank weight of the insiders involved
    """
    # No data at all
    if net_buys == 0 and net_sells == 0:
        return "neutral", 0.0

    # ── Directional signal ───────────────────────────────────────────────
    signal = "neutral"

    if net_buys > 0 and net_sells == 0:
        signal = "buy"
    elif net_sells > 0 and net_buys == 0:
        signal = "sell"
    elif net_buys > net_sells:
        signal = "buy"
    elif net_sells > net_buys:
        signal = "sell"

    # Upgrade to strong_buy: cluster buying with significant dollar value
    if (signal == "buy"
            and unique_buyers >= 2
            and total_buy_value >= 1_000_000):
        signal = "strong_buy"
    elif (signal == "buy"
            and unique_buyers >= 3
            and total_buy_value >= 500_000):
        signal = "strong_buy"

    # Upgrade to strong_sell: C-suite dumping
    if signal == "sell":
        csuite_selling = any(
            t["direction"] == "sell" and t["rank_weight"] >= 0.8
            for t in top_transactions
        )
        if csuite_selling and total_sell_value >= 5_000_000:
            signal = "strong_sell"

    # ── Confidence score ─────────────────────────────────────────────────
    confidence = 0.0

    # Factor 1: Number of distinct insiders (cluster signal)
    # Cluster buying is the strongest predictor
    if signal in ("buy", "strong_buy"):
        buyer_score = min(unique_buyers / 5.0, 1.0)  # 5+ buyers = max
        confidence += buyer_score * 0.30
    elif signal in ("sell", "strong_sell"):
        seller_score = min(unique_sellers / 5.0, 1.0)
        confidence += seller_score * 0.30

    # Factor 2: Dollar magnitude
    if signal in ("buy", "strong_buy"):
        # $1M+ is significant, $10M+ is extreme conviction
        magnitude = min(total_buy_value / 10_000_000, 1.0)
        confidence += magnitude * 0.30
    elif signal in ("sell", "strong_sell"):
        magnitude = min(total_sell_value / 50_000_000, 1.0)
        confidence += magnitude * 0.30

    # Factor 3: Rank weight of the highest-ranked transactor
    if top_transactions:
        if signal in ("buy", "strong_buy"):
            buy_txns = [t for t in top_transactions if t["direction"] == "buy"]
            max_rank = max((t["rank_weight"] for t in buy_txns), default=0.4)
        else:
            sell_txns = [t for t in top_transactions if t["direction"] == "sell"]
            max_rank = max((t["rank_weight"] for t in sell_txns), default=0.4)
        confidence += max_rank * 0.25

    # Factor 4: Buy/sell ratio imbalance
    total_txns = net_buys + net_sells
    if total_txns > 0:
        if signal in ("buy", "strong_buy"):
            ratio = net_buys / total_txns
        else:
            ratio = net_sells / total_txns
        confidence += ratio * 0.15

    confidence = round(min(confidence, 1.0), 3)
    return signal, confidence


# ── Batch scanner ────────────────────────────────────────────────────────────

def scan_insider_buys(symbols: list[str]) -> list[dict]:
    """
    Scan a list of symbols for recent insider buying activity.

    Useful for screening a watchlist or S&P 500 constituents to find
    stocks where insiders are putting their own money to work.

    Parameters
    ----------
    symbols : list[str]
        List of ticker symbols to scan.

    Returns
    -------
    list[dict]
        Results sorted by insider_confidence descending, excluding symbols
        with no insider data or neutral/sell signals. Each dict is the full
        output of get_insider_activity().
    """
    results: list[dict] = []

    for symbol in symbols:
        try:
            data = get_insider_activity(symbol)
            if data.get("error"):
                continue
            if data["insider_signal"] in ("buy", "strong_buy"):
                results.append(data)
        except Exception as e:
            logger.debug(f"scan_insider_buys: skipping {symbol}: {e}")
            continue

    results.sort(key=lambda x: x["insider_confidence"], reverse=True)
    logger.info(
        f"Insider buy scan: {len(results)} hits from {len(symbols)} symbols screened"
    )
    return results
