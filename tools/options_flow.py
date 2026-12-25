"""
Options flow analysis — detects smart money positioning via unusual volume,
put/call ratios, max pain, IV skew, and large directional bets.

Key signals (ranked by predictive value):
  1. Unusual volume (vol > 3x OI) — institutional accumulation before a move
  2. Put/Call ratio extremes — crowd positioning, contrarian at extremes
  3. Large directional bets (>1000 contracts, >$100K) — whale conviction
  4. Max pain — gravitational strike near expiration (market maker pinning)
  5. IV skew — market pricing asymmetric risk to one side

Cache: 1 hour — options data changes during trading hours but not fast enough
to justify hammering the API every call.
"""

import logging
import time
from typing import Any

import yfinance as yf

from tools.price_data import drop_missing_closes

logger = logging.getLogger("options_flow")

# ── Cache ────────────────────────────────────────────────────────────────────

_cache: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 3600  # 1 hour

# ── Signal thresholds ────────────────────────────────────────────────────────

_PC_VERY_BULLISH = 0.5   # extreme call buying
_PC_BULLISH = 0.7
_PC_BEARISH = 1.3
_PC_VERY_BEARISH = 2.0   # extreme put buying or heavy hedging

_UNUSUAL_VOL_MULTIPLIER = 3   # volume > 3x open interest = unusual
_LARGE_BET_MIN_CONTRACTS = 1000
_LARGE_BET_MIN_DOLLAR = 100_000

# ── Neutral default (returned on any error) ──────────────────────────────────

def _neutral_default(symbol: str, error: str | None = None) -> dict:
    """Return a safe neutral result when options data is unavailable."""
    result: dict[str, Any] = {
        "symbol": symbol,
        "signal": "neutral",
        "confidence": 0.0,
        "put_call_ratio": None,
        "put_call_oi_ratio": None,
        "unusual_activity": [],
        "smart_money_direction": "no_signal",
        "max_pain_price": None,
        "notable_bets": [],
        "expirations_analyzed": 0,
        "cached": False,
    }
    if error:
        result["error"] = error
    return result


# ── Max pain calculation ─────────────────────────────────────────────────────

def _compute_max_pain(calls_df, puts_df) -> float | None:
    """
    Compute max pain: the strike where total ITM dollar pain is minimized.

    At each candidate strike, sum up:
      - For every call with strike < candidate: (candidate - call_strike) * call_OI * 100
      - For every put  with strike > candidate: (put_strike - candidate) * put_OI * 100

    The strike that minimizes this total is where MMs lose the least —
    stock tends to pin here near expiration.
    """
    try:
        all_strikes = sorted(set(calls_df["strike"].tolist() + puts_df["strike"].tolist()))
        if not all_strikes:
            return None

        call_strikes = calls_df["strike"].values
        call_oi = calls_df["openInterest"].fillna(0).values
        put_strikes = puts_df["strike"].values
        put_oi = puts_df["openInterest"].fillna(0).values

        min_pain = float("inf")
        max_pain_strike = None

        for price in all_strikes:
            # ITM calls: calls with strike below price
            call_pain = 0.0
            for i in range(len(call_strikes)):
                if call_strikes[i] < price:
                    call_pain += (price - call_strikes[i]) * call_oi[i] * 100

            # ITM puts: puts with strike above price
            put_pain = 0.0
            for i in range(len(put_strikes)):
                if put_strikes[i] > price:
                    put_pain += (put_strikes[i] - price) * put_oi[i] * 100

            total_pain = call_pain + put_pain
            if total_pain < min_pain:
                min_pain = total_pain
                max_pain_strike = price

        return max_pain_strike
    except Exception as e:
        logger.debug(f"Max pain calculation failed: {e}")
        return None


# ── IV skew ──────────────────────────────────────────────────────────────────

def _compute_iv_skew(calls_df, puts_df, current_price: float | None) -> float | None:
    """
    Compare ATM put IV vs ATM call IV.

    Positive skew = puts are more expensive = market pricing more downside risk.
    Negative skew = calls are more expensive = demand for upside exposure.

    Returns (ATM_put_IV - ATM_call_IV). Typical range: -0.10 to +0.15.
    """
    if current_price is None or current_price <= 0:
        return None

    try:
        # Find the strike closest to current price for calls and puts
        valid_calls = calls_df.dropna(subset=["impliedVolatility"])
        valid_puts = puts_df.dropna(subset=["impliedVolatility"])

        if valid_calls.empty or valid_puts.empty:
            return None

        # ATM call: closest strike to current price
        call_distances = (valid_calls["strike"] - current_price).abs()
        atm_call_iv = float(valid_calls.loc[call_distances.idxmin(), "impliedVolatility"])

        # ATM put: closest strike to current price
        put_distances = (valid_puts["strike"] - current_price).abs()
        atm_put_iv = float(valid_puts.loc[put_distances.idxmin(), "impliedVolatility"])

        return round(atm_put_iv - atm_call_iv, 4)
    except Exception as e:
        logger.debug(f"IV skew calculation failed: {e}")
        return None


# ── Unusual activity detection ───────────────────────────────────────────────

def _find_unusual(df, option_type: str) -> list[dict]:
    """Find contracts where volume > 3x open interest."""
    unusual = []
    try:
        for _, row in df.iterrows():
            vol = row.get("volume") or 0
            oi = row.get("openInterest") or 0
            if vol > 0 and oi > 0 and vol > _UNUSUAL_VOL_MULTIPLIER * oi:
                unusual.append({
                    "contract": row.get("contractSymbol", ""),
                    "type": option_type,
                    "strike": float(row["strike"]),
                    "volume": int(vol),
                    "open_interest": int(oi),
                    "vol_oi_ratio": round(vol / oi, 1),
                    "implied_volatility": round(float(row.get("impliedVolatility", 0)), 4),
                })
    except Exception as e:
        logger.debug(f"Unusual activity scan failed: {e}")
    return unusual


def _find_large_bets(df, option_type: str) -> list[dict]:
    """Find contracts with volume > 1000 AND notional > $100K."""
    large = []
    try:
        for _, row in df.iterrows():
            vol = row.get("volume") or 0
            last_price = row.get("lastPrice") or 0
            if vol < _LARGE_BET_MIN_CONTRACTS:
                continue
            dollar_volume = vol * last_price * 100  # each contract = 100 shares
            if dollar_volume < _LARGE_BET_MIN_DOLLAR:
                continue
            large.append({
                "contract": row.get("contractSymbol", ""),
                "type": option_type,
                "strike": float(row["strike"]),
                "volume": int(vol),
                "last_price": round(float(last_price), 2),
                "dollar_volume": round(dollar_volume, 0),
                "open_interest": int(row.get("openInterest") or 0),
                "implied_volatility": round(float(row.get("impliedVolatility", 0)), 4),
            })
    except Exception as e:
        logger.debug(f"Large bet scan failed: {e}")
    return large


# ── Signal synthesis ─────────────────────────────────────────────────────────

def _synthesize_signal(
    pc_ratio: float | None,
    pc_oi_ratio: float | None,
    unusual_calls: list[dict],
    unusual_puts: list[dict],
    large_call_bets: list[dict],
    large_put_bets: list[dict],
    iv_skew: float | None,
) -> tuple[str, float, str]:
    """
    Combine all options signals into a single direction + confidence score.

    Returns (signal, confidence, smart_money_direction).

    Scoring approach: accumulate bullish/bearish points from each independent
    signal, then map the net score to a label. Confidence reflects how many
    signals agree.
    """
    bull_points = 0.0
    bear_points = 0.0
    signal_count = 0

    # 1. Put/Call volume ratio (strongest crowd-level signal)
    if pc_ratio is not None:
        signal_count += 1
        if pc_ratio < _PC_VERY_BULLISH:
            bull_points += 2.0
        elif pc_ratio < _PC_BULLISH:
            bull_points += 1.0
        elif pc_ratio > _PC_VERY_BEARISH:
            bear_points += 2.0
        elif pc_ratio > _PC_BEARISH:
            bear_points += 1.0

    # 2. Put/Call OI ratio (slower-moving, confirms the volume signal)
    if pc_oi_ratio is not None:
        signal_count += 1
        if pc_oi_ratio < 0.6:
            bull_points += 1.0
        elif pc_oi_ratio < 0.8:
            bull_points += 0.5
        elif pc_oi_ratio > 1.5:
            bear_points += 1.0
        elif pc_oi_ratio > 1.2:
            bear_points += 0.5

    # 3. Unusual activity imbalance (institutional footprint)
    total_unusual_call_vol = sum(u["volume"] for u in unusual_calls)
    total_unusual_put_vol = sum(u["volume"] for u in unusual_puts)
    if total_unusual_call_vol > 0 or total_unusual_put_vol > 0:
        signal_count += 1
        total = total_unusual_call_vol + total_unusual_put_vol
        if total > 0:
            call_share = total_unusual_call_vol / total
            if call_share > 0.7:
                bull_points += 1.5
            elif call_share > 0.55:
                bull_points += 0.5
            elif call_share < 0.3:
                bear_points += 1.5
            elif call_share < 0.45:
                bear_points += 0.5

    # 4. Large directional bets (whale conviction)
    large_call_dollars = sum(b["dollar_volume"] for b in large_call_bets)
    large_put_dollars = sum(b["dollar_volume"] for b in large_put_bets)
    if large_call_dollars > 0 or large_put_dollars > 0:
        signal_count += 1
        total_dollars = large_call_dollars + large_put_dollars
        if total_dollars > 0:
            call_dollar_share = large_call_dollars / total_dollars
            if call_dollar_share > 0.7:
                bull_points += 2.0
            elif call_dollar_share > 0.55:
                bull_points += 1.0
            elif call_dollar_share < 0.3:
                bear_points += 2.0
            elif call_dollar_share < 0.45:
                bear_points += 1.0

    # 5. IV skew (market's risk pricing)
    if iv_skew is not None:
        signal_count += 1
        if iv_skew > 0.08:
            bear_points += 1.0   # puts much more expensive — downside fear
        elif iv_skew > 0.03:
            bear_points += 0.5
        elif iv_skew < -0.05:
            bull_points += 1.0   # calls more expensive — upside demand
        elif iv_skew < -0.02:
            bull_points += 0.5

    # Net score and signal mapping
    net = bull_points - bear_points

    if net >= 3.0:
        signal = "strongly_bullish"
    elif net >= 1.5:
        signal = "bullish"
    elif net <= -3.0:
        signal = "strongly_bearish"
    elif net <= -1.5:
        signal = "bearish"
    else:
        signal = "neutral"

    # Confidence: how many signals fired and how strongly they agree
    max_possible = signal_count * 2.0 if signal_count > 0 else 1.0
    raw_confidence = abs(net) / max_possible if max_possible > 0 else 0.0
    confidence = round(min(raw_confidence, 1.0), 2)

    # Smart money direction (based on unusual activity + large bets, not P/C ratio)
    unusual_bull = total_unusual_call_vol + large_call_dollars
    unusual_bear = total_unusual_put_vol + large_put_dollars
    if unusual_bull == 0 and unusual_bear == 0:
        smart_money = "no_signal"
    elif unusual_bull > unusual_bear * 2:
        smart_money = "buying_calls"
    elif unusual_bear > unusual_bull * 2:
        smart_money = "buying_puts"
    else:
        smart_money = "mixed"

    return signal, confidence, smart_money


# ── Main entry point ─────────────────────────────────────────────────────────

def get_options_flow(symbol: str) -> dict:
    """
    Analyze options flow for a single symbol to detect smart money positioning.

    Fetches the nearest 2 expiration dates and computes put/call ratios,
    unusual volume, max pain, IV skew, and large directional bets.

    Returns a summary dict with signal, confidence, and supporting data.
    Results cached for 1 hour.
    """
    now = time.time()

    # Cache hit
    if symbol in _cache:
        ts, result = _cache[symbol]
        if now - ts < _CACHE_TTL:
            out = dict(result)
            out["cached"] = True
            return out

    try:
        ticker = yf.Ticker(symbol)
        expirations = ticker.options  # list of date strings

        if not expirations:
            logger.info(f"{symbol}: no options chain available")
            return _neutral_default(symbol, error="No options chain available")

        # Grab nearest 2 expirations (near-term has highest signal value)
        dates_to_scan = expirations[:2]

        # Get current price for ATM calculations
        info = ticker.info or {}
        current_price = info.get("currentPrice") or info.get("regularMarketPrice")
        if current_price is None:
            hist = drop_missing_closes(ticker.history(period="2d"))
            if not hist.empty:
                current_price = float(hist["Close"].iloc[-1])

        # Aggregate across expirations
        total_call_vol = 0
        total_put_vol = 0
        total_call_oi = 0
        total_put_oi = 0
        all_unusual_calls: list[dict] = []
        all_unusual_puts: list[dict] = []
        all_large_bets: list[dict] = []
        max_pain_nearest: float | None = None
        iv_skew_nearest: float | None = None

        for i, exp_date in enumerate(dates_to_scan):
            try:
                chain = ticker.option_chain(exp_date)
                calls = chain.calls
                puts = chain.puts

                if calls.empty and puts.empty:
                    continue

                # Volume and OI totals
                c_vol = int(calls["volume"].fillna(0).sum())
                p_vol = int(puts["volume"].fillna(0).sum())
                c_oi = int(calls["openInterest"].fillna(0).sum())
                p_oi = int(puts["openInterest"].fillna(0).sum())

                total_call_vol += c_vol
                total_put_vol += p_vol
                total_call_oi += c_oi
                total_put_oi += p_oi

                # Unusual activity
                all_unusual_calls.extend(_find_unusual(calls, "call"))
                all_unusual_puts.extend(_find_unusual(puts, "put"))

                # Large bets
                all_large_bets.extend(_find_large_bets(calls, "call"))
                all_large_bets.extend(_find_large_bets(puts, "put"))

                # Max pain and IV skew from nearest expiration only
                if i == 0:
                    max_pain_nearest = _compute_max_pain(calls, puts)
                    iv_skew_nearest = _compute_iv_skew(calls, puts, current_price)

            except Exception as e:
                logger.debug(f"{symbol} options chain {exp_date} failed: {e}")
                continue

        # Compute ratios
        pc_ratio = round(total_put_vol / total_call_vol, 3) if total_call_vol > 0 else None
        pc_oi_ratio = round(total_put_oi / total_call_oi, 3) if total_call_oi > 0 else None

        # Separate large bets by type for synthesis
        large_call_bets = [b for b in all_large_bets if b["type"] == "call"]
        large_put_bets = [b for b in all_large_bets if b["type"] == "put"]

        # Synthesize signal
        signal, confidence, smart_money = _synthesize_signal(
            pc_ratio=pc_ratio,
            pc_oi_ratio=pc_oi_ratio,
            unusual_calls=all_unusual_calls,
            unusual_puts=all_unusual_puts,
            large_call_bets=large_call_bets,
            large_put_bets=large_put_bets,
            iv_skew=iv_skew_nearest,
        )

        # Build unusual activity summary (top items by vol/OI ratio)
        all_unusual = all_unusual_calls + all_unusual_puts
        all_unusual.sort(key=lambda x: x["vol_oi_ratio"], reverse=True)

        # Notable bets: top 3 by dollar volume
        all_large_bets.sort(key=lambda x: x["dollar_volume"], reverse=True)
        notable_bets = all_large_bets[:3]

        result: dict[str, Any] = {
            "symbol": symbol,
            "signal": signal,
            "confidence": confidence,
            "put_call_ratio": pc_ratio,
            "put_call_oi_ratio": pc_oi_ratio,
            "unusual_activity": all_unusual[:10],  # top 10 by vol/OI ratio
            "smart_money_direction": smart_money,
            "max_pain_price": max_pain_nearest,
            "iv_skew": iv_skew_nearest,
            "notable_bets": notable_bets,
            "expirations_analyzed": len(dates_to_scan),
            "total_call_volume": total_call_vol,
            "total_put_volume": total_put_vol,
            "current_price": round(float(current_price), 2) if current_price else None,
            "cached": False,
        }

        _cache[symbol] = (now, result)
        logger.info(
            f"{symbol}: signal={signal} conf={confidence} P/C={pc_ratio} "
            f"smart_money={smart_money} max_pain={max_pain_nearest} "
            f"unusual={len(all_unusual)} large_bets={len(all_large_bets)}"
        )
        return result

    except Exception as e:
        logger.warning(f"Options flow analysis failed for {symbol}: {e}")
        return _neutral_default(symbol, error=str(e))


# ── Multi-symbol scanner ─────────────────────────────────────────────────────

def scan_options_unusual(symbols: list[str]) -> list[dict]:
    """
    Scan multiple symbols for unusual options activity.

    Returns only symbols with signal != "neutral", sorted by confidence
    descending. Useful for the trading agent to quickly find actionable
    options flow across the watchlist.
    """
    results = []
    for symbol in symbols:
        try:
            flow = get_options_flow(symbol)
            if flow.get("signal") != "neutral":
                results.append(flow)
        except Exception as e:
            logger.debug(f"Options scan skipped {symbol}: {e}")
            continue

    results.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    logger.info(
        f"Options scan: {len(results)}/{len(symbols)} symbols with non-neutral signal"
    )
    return results
