"""
Continuous Analysis Agent — runs 24/7, scanning markets and building
pre-computed trading signals so the trading agent can ACT immediately
instead of spending session time researching.

Runs independently of the trading sessions:
  - Every 10 min during market hours (09:30-16:00 ET)
  - Every 30 min outside market hours
  - Web intelligence scan every 30 min
  - Writes actionable signals to data/signals.json

The trading agent reads signals.json at session start and has a
ready-made strategy instead of starting from scratch.
"""

import json
import logging
import math
import os
import sys
import time
from datetime import datetime

import pytz
import yfinance as yf

# Ensure project root is importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.crypto_signals import base_score
from tools.price_data import drop_missing_closes
from tools.market_data import get_stock_price, get_technical_indicators
from tools.stock_screener import build_dynamic_watchlist, get_sp500_constituents
from tools.web_intelligence import scan_emerging_stocks, get_social_buzz, scan_breakthrough_news
from tools.macro_data import get_macro_snapshot, get_fear_greed_index
from tools.fundamental_health import get_fundamental_health
from tools.risk_manager import get_cycle_positioning_score
from tools.local_llm import analyze_stock as llm_analyze, analyze_sentiment as llm_sentiment, is_available as llm_available, MODEL as LLM_MODEL
from tools.insider_tracker import get_insider_activity
from tools.options_flow import get_options_flow
from tools.sector_rotation import get_sector_rotation, is_sector_favorable
from tools.earnings_revisions import get_estimate_momentum

logger = logging.getLogger("analysis_agent")

ET = pytz.timezone("America/New_York")

_DATA_DIR = os.path.join(_ROOT, "data")
_SIGNALS_FILE = os.path.join(_DATA_DIR, "signals.json")

# ── Signal categories ─────────────────────────────────────────────────────

SIGNAL_CAPITULATION = "capitulation_buy"   # RSI < 25, mega cap
SIGNAL_OVERSOLD = "oversold_buy"           # RSI < 35
SIGNAL_MOMENTUM = "momentum_buy"           # trending up with volume
SIGNAL_EARNINGS_PLAY = "pre_earnings"      # earnings within 7 days + beat history
SIGNAL_WEB_INTEL = "web_discovery"         # found via SEC/Reddit/Finviz/GitHub
SIGNAL_OVERBOUGHT = "overbought_sell"      # RSI > 75
SIGNAL_STOPLOSS = "stop_loss_sell"         # unrealized loss > threshold


def _is_market_hours() -> bool:
    """Check if US stock market is currently open."""
    now = datetime.now(ET)
    if now.weekday() >= 5:  # weekend
        return False
    hour = now.hour
    minute = now.minute
    # 09:30 - 16:00 ET
    if hour < 9 or (hour == 9 and minute < 30):
        return False
    if hour >= 16:
        return False
    return True


def _get_market_cap(symbol: str) -> float:
    """Quick market cap lookup."""
    try:
        info = yf.Ticker(symbol).fast_info
        return getattr(info, "market_cap", 0) or 0
    except Exception:
        return 0


# ── Historical pattern analysis (5-10yr lookback) ────────────────────────

def analyze_historical_patterns(symbol: str, years: int = 5) -> dict:
    """
    Deep historical analysis for a single stock. Pure Python, no Claude API.

    Looks at 5-10 years of data to find:
    - Long-term trend (SMA-200 slope)
    - Drawdown history (max drawdown, recovery time)
    - Seasonal patterns (best/worst months)
    - Current price relative to 5yr range
    - Volatility regime (high/low relative to historical)
    - Mean reversion score (how far from long-term mean)

    Returns dict with pattern signals or empty dict on failure.
    """
    try:
        import numpy as np
        yf_sym = symbol.replace("/", "-")
        df = drop_missing_closes(yf.download(yf_sym, period=f"{years}y", progress=False, auto_adjust=True))
        if df.empty or len(df) < 200:
            return {}

        # Handle MultiIndex columns
        import pandas as pd
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        close = df["Close"].squeeze()

        # 1. Long-term trend: SMA-200 slope (annualized)
        sma200 = close.rolling(200).mean().dropna()
        if len(sma200) >= 50:
            slope = (sma200.iloc[-1] - sma200.iloc[-50]) / sma200.iloc[-50]
            trend = "strong_up" if slope > 0.10 else "up" if slope > 0.02 else "flat" if slope > -0.02 else "down" if slope > -0.10 else "strong_down"
        else:
            slope = 0
            trend = "unknown"

        # 2. Drawdown analysis
        rolling_max = close.cummax()
        drawdown = (close - rolling_max) / rolling_max
        max_drawdown = float(drawdown.min())
        current_drawdown = float(drawdown.iloc[-1])

        # 3. Seasonal patterns (average monthly returns)
        monthly = close.resample("ME").last().pct_change().dropna()
        if len(monthly) >= 12:
            seasonal = monthly.groupby(monthly.index.month).mean()
            best_month = int(seasonal.idxmax())
            worst_month = int(seasonal.idxmin())
            current_month = datetime.now(ET).month
            seasonal_bias = float(seasonal.get(current_month, 0))
        else:
            best_month = worst_month = 0
            seasonal_bias = 0

        # 4. Price relative to 5yr range
        hi_5y = float(close.max())
        lo_5y = float(close.min())
        current = float(close.iloc[-1])
        range_pct = (current - lo_5y) / (hi_5y - lo_5y) if hi_5y != lo_5y else 0.5

        # 5. Volatility regime: current 30d vol vs historical median
        returns = close.pct_change().dropna()
        vol_30d = float(returns.tail(30).std() * (252 ** 0.5))  # annualized
        vol_median = float(returns.rolling(30).std().median() * (252 ** 0.5))
        vol_regime = "high" if vol_30d > vol_median * 1.3 else "low" if vol_30d < vol_median * 0.7 else "normal"

        # 6. Mean reversion score: Z-score of current price vs 1yr mean
        if len(close) >= 252:
            mean_1y = float(close.tail(252).mean())
            std_1y = float(close.tail(252).std())
            z_score = (current - mean_1y) / std_1y if std_1y > 0 else 0
        else:
            z_score = 0

        # 7. Year-over-year returns
        yoy_returns = {}
        for y in range(1, min(years, 6)):
            offset = y * 252
            if len(close) > offset:
                past_price = float(close.iloc[-offset])
                yoy_returns[f"{y}yr"] = round((current - past_price) / past_price * 100, 1)

        return {
            "symbol": symbol,
            "years_analyzed": years,
            "data_points": len(close),
            "trend": trend,
            "sma200_slope": round(slope * 100, 2),
            "max_drawdown_pct": round(max_drawdown * 100, 1),
            "current_drawdown_pct": round(current_drawdown * 100, 1),
            "range_position_pct": round(range_pct * 100, 1),
            "hi_5y": round(hi_5y, 2),
            "lo_5y": round(lo_5y, 2),
            "current_price": round(current, 2),
            "vol_30d_annual": round(vol_30d * 100, 1),
            "vol_regime": vol_regime,
            "z_score_1y": round(z_score, 2),
            "seasonal_bias": round(seasonal_bias * 100, 2),
            "best_month": best_month,
            "worst_month": worst_month,
            "yoy_returns": yoy_returns,
        }

    except Exception as e:
        logger.debug(f"Historical analysis failed for {symbol}: {e}")
        return {}


def _historical_signal(pattern: dict) -> tuple[str, float, str]:
    """
    Convert historical pattern analysis into a trading signal.

    Returns (action, conviction_boost, reason) or ("hold", 0, "") if no signal.
    """
    if not pattern:
        return ("hold", 0, "")

    symbol = pattern["symbol"]
    signals = []
    boost = 0

    # Deep value: trading near 5yr low + uptrend intact
    if pattern["range_position_pct"] < 20 and pattern["trend"] in ("up", "strong_up"):
        signals.append("near 5yr low but uptrend intact")
        boost += 0.1

    # Mean reversion: Z-score < -1.5 (oversold relative to 1yr mean)
    if pattern["z_score_1y"] < -1.5:
        signals.append(f"Z-score {pattern['z_score_1y']} (deeply below 1yr mean)")
        boost += 0.08

    # Seasonal tailwind
    if pattern["seasonal_bias"] > 1.0:
        signals.append(f"seasonal tailwind ({pattern['seasonal_bias']:+.1f}% avg this month)")
        boost += 0.05

    # Low vol regime = breakout potential
    if pattern["vol_regime"] == "low":
        signals.append("low volatility regime (breakout potential)")
        boost += 0.03

    # Penalty: trading near 5yr high + extended
    if pattern["range_position_pct"] > 90:
        signals.append(f"near 5yr high ({pattern['range_position_pct']:.0f}% of range)")
        boost -= 0.1

    # Penalty: in major drawdown with downtrend
    if pattern["current_drawdown_pct"] < -30 and pattern["trend"] in ("down", "strong_down"):
        signals.append(f"in {pattern['current_drawdown_pct']:.0f}% drawdown + downtrend")
        boost -= 0.15

    if not signals:
        return ("hold", 0, "")

    action = "buy" if boost > 0.05 else "watch" if boost >= 0 else "caution"
    reason = f"Historical ({pattern['years_analyzed']}yr): {'; '.join(signals)}"
    return (action, round(boost, 3), reason)


# ── Technical scanner ─────────────────────────────────────────────────────

def scan_technicals(symbols: list[str]) -> list[dict]:
    """
    Scan a list of symbols for technical signals.
    Returns actionable signals (not raw data).
    """
    signals = []

    for symbol in symbols:
        try:
            # Skip crypto (different analysis)
            if "/USD" in symbol or symbol.endswith("USD") and len(symbol) > 5:
                continue

            tech = get_technical_indicators(symbol, period="3mo")
            price_data = get_stock_price(symbol)

            if not tech or not price_data:
                continue

            rsi = tech.get("rsi_14")
            price = price_data.get("price", 0)
            sma20 = tech.get("sma_20")
            sma50 = tech.get("sma_50")
            macd = tech.get("macd")
            macd_signal = tech.get("macd_signal")
            pe = price_data.get("pe_ratio")
            volume = price_data.get("volume", 0)

            if rsi is None or price == 0:
                continue

            entry = {
                "symbol": symbol,
                "price": price,
                "rsi": round(rsi, 1),
                "sma20": sma20,
                "sma50": sma50,
                "macd": macd,
                "macd_signal": macd_signal,
                "pe_ratio": pe,
                "volume": volume,
                "signals": [],
                "conviction": 0.0,
                "action": "hold",
                "reasons": [],
            }

            # ── TIER 1: Capitulation buy ──
            if rsi < 25:
                mcap = _get_market_cap(symbol)
                if mcap > 50e9:  # mega/large cap
                    entry["signals"].append(SIGNAL_CAPITULATION)
                    entry["action"] = "strong_buy"
                    entry["conviction"] = 0.4
                    entry["reasons"].append(
                        f"CAPITULATION: RSI {rsi:.1f} (extreme oversold), "
                        f"${mcap/1e9:.0f}B market cap — buy the fear"
                    )
                else:
                    entry["signals"].append(SIGNAL_OVERSOLD)
                    entry["action"] = "buy"
                    entry["conviction"] = 0.25
                    entry["reasons"].append(
                        f"Extreme oversold RSI {rsi:.1f} (small/mid cap — lower conviction)"
                    )

            # ── TIER 2: Oversold buy ──
            elif rsi < 35:
                above_sma20 = sma20 and price > sma20
                near_sma50 = sma50 and abs(price - sma50) / sma50 < 0.10
                macd_improving = macd and macd_signal and macd > macd_signal

                if above_sma20 or near_sma50 or macd_improving:
                    entry["signals"].append(SIGNAL_OVERSOLD)
                    entry["action"] = "buy"
                    entry["conviction"] = 0.3
                    reasons = [f"Oversold RSI {rsi:.1f}"]
                    if above_sma20:
                        reasons.append("above SMA-20 (short-term turning up)")
                    if near_sma50:
                        pct = (price - sma50) / sma50 * 100
                        reasons.append(f"{pct:+.1f}% from SMA-50")
                    if macd_improving:
                        reasons.append("MACD bullish crossover")
                    entry["reasons"].append(", ".join(reasons))
                else:
                    entry["signals"].append(SIGNAL_OVERSOLD)
                    entry["action"] = "watch"
                    entry["conviction"] = 0.15
                    entry["reasons"].append(
                        f"Oversold RSI {rsi:.1f} but below both SMAs — watch for reversal"
                    )

            # ── TIER 3: Trend buy ──
            elif 35 <= rsi <= 60 and sma50 and price > sma50:
                macd_bullish = macd and macd_signal and macd > macd_signal
                if macd_bullish:
                    entry["signals"].append(SIGNAL_MOMENTUM)
                    entry["action"] = "buy"
                    entry["conviction"] = 0.25
                    entry["reasons"].append(
                        f"Uptrend: RSI {rsi:.1f}, above SMA-50, bullish MACD"
                    )

            # ── Overbought sell ──
            elif rsi > 75:
                entry["signals"].append(SIGNAL_OVERBOUGHT)
                entry["action"] = "sell" if rsi > 80 else "partial_sell"
                entry["conviction"] = 0.5 if rsi > 80 else 0.3
                entry["reasons"].append(
                    f"OVERBOUGHT: RSI {rsi:.1f} — {'full exit' if rsi > 80 else 'take 50% profit'}"
                )

            if entry["signals"]:
                signals.append(entry)

        except Exception as e:
            logger.debug(f"Technical scan failed for {symbol}: {e}")

    return signals


# ── Crypto scanner ────────────────────────────────────────────────────────

def scan_crypto(symbols: list[str], macro: dict) -> list[dict]:
    """Find crypto that meets a buy rule. The score is checked again on live data before buying."""
    signals = []
    for symbol in symbols:
        if "/USD" not in symbol:
            continue
        tech = get_technical_indicators(symbol)
        conviction, reason = base_score(symbol, tech, macro.get("regime", "unknown"), macro.get("vix"))
        if conviction:
            signals.append({
                "symbol": symbol,
                "price": tech.get("current_price"),
                "rsi": tech.get("rsi_14"),
                "signals": [SIGNAL_CAPITULATION if tech["rsi_14"] < 25 else SIGNAL_OVERSOLD],
                "conviction": conviction,
                "action": "buy",
                "reasons": [reason],
            })
    return signals


# ── Earnings scanner ──────────────────────────────────────────────────────

def scan_earnings_signals(symbols: list[str]) -> list[dict]:
    """
    Find pre-earnings buy opportunities: earnings in 1-7 days, estimates beaten in at
    least 3 of the last 4 quarters, a positive average surprise, and RSI below 70.
    """
    from tools.earnings_calendar import get_earnings_calendar

    signals = []
    for symbol in symbols[:50]:  # limit to avoid API hammering
        if "/USD" in symbol:
            continue
        try:
            cal = get_earnings_calendar(symbol)
            days = cal.get("days_until_earnings")
            beat_rate = cal.get("beat_rate_pct")
            avg_surprise = cal.get("avg_surprise_pct")
            if days is None or beat_rate is None or avg_surprise is None:
                continue
            if not (0 < days <= 7 and beat_rate >= 75 and avg_surprise > 0):
                continue

            tech = get_technical_indicators(symbol)
            rsi = tech.get("rsi_14")
            if rsi is None or rsi >= 70:  # never chase an overbought stock into earnings
                continue

            signals.append({
                "symbol": symbol,
                "price": tech.get("current_price"),
                "rsi": round(rsi, 1),
                "sma20": tech.get("sma_20"),
                "sma50": tech.get("sma_50"),
                "macd": tech.get("macd"),
                "macd_signal": tech.get("macd_signal"),
                "signals": [SIGNAL_EARNINGS_PLAY],
                "action": "buy",
                "conviction": 0.25,
                "reasons": [
                    f"Earnings in {days} days, {beat_rate:.0f}% beat rate, "
                    f"avg surprise +{avg_surprise:.1f}%"
                ],
                "earnings_date": cal.get("next_earnings_date"),
                "days_until_earnings": days,
                "beat_rate": beat_rate,
            })
        except Exception as e:
            logger.warning(f"Earnings scan failed for {symbol}: {e}")

    return signals


# ── Web intelligence scanner ──────────────────────────────────────────────

def scan_web_signals() -> list[dict]:
    """Run web intelligence and convert to actionable signals."""
    signals = []
    try:
        emerging = scan_emerging_stocks()
        for s in emerging[:20]:
            score = s.get("score", 0)
            if score < 0.15:
                continue

            if score >= 0.5:
                conviction = 0.3
                action = "buy"
            elif score >= 0.3:
                conviction = 0.2
                action = "buy"
            else:
                conviction = 0.1
                action = "watch"

            signals.append({
                "symbol": s["symbol"],
                "signals": [SIGNAL_WEB_INTEL],
                "action": action,
                "conviction": conviction,
                "reasons": [
                    f"Web intel score {score:.2f} — sources: {', '.join(s.get('sources', []))} — "
                    f"signals: {'; '.join(s.get('signals', [])[:3])}"
                ],
                "web_score": score,
                "web_sources": s.get("sources", []),
            })
    except Exception as e:
        logger.warning(f"Web intelligence scan failed: {e}")

    # Social buzz
    try:
        buzz = get_social_buzz()
        for b in buzz[:10]:
            if b.get("buzz_score", 0) >= 0.3 and b.get("sentiment") == "bullish":
                signals.append({
                    "symbol": b["symbol"],
                    "signals": [SIGNAL_WEB_INTEL],
                    "action": "watch",
                    "conviction": 0.15,
                    "reasons": [
                        f"Reddit buzz: {b['mentions']} mentions, {b['upvotes']} upvotes, "
                        f"sentiment={b['sentiment']}, subs={b.get('subreddits', [])}"
                    ],
                })
    except Exception as e:
        logger.warning(f"Social buzz scan failed: {e}")

    return signals


# ── Macro regime scanner ──────────────────────────────────────────────────

def scan_macro() -> dict:
    """Get current macro regime and key indicators."""
    try:
        macro = get_macro_snapshot()
        fg = get_fear_greed_index()
        return {
            "regime": macro.get("market_regime", "unknown"),
            # None when unavailable: a 0 would read as a real value
            "vix": macro.get("vix"),
            "sp500_change": macro.get("sp500_daily_change_pct"),
            "ten_year_yield": macro.get("treasury_10y_yield"),
            "fear_greed": fg.get("score", 50),
            "fear_greed_label": fg.get("label", "neutral"),
            "scanned_at": datetime.now(ET).isoformat(),
        }
    except Exception as e:
        logger.warning(f"Macro scan failed: {e}")
        return {"regime": "unknown", "scanned_at": datetime.now(ET).isoformat()}


# ── Master orchestrator ───────────────────────────────────────────────────

def run_analysis_cycle() -> dict:
    """
    Run one full analysis cycle. Scans all sources, merges signals,
    and writes actionable strategy to data/signals.json.
    """
    now = datetime.now(ET)
    logger.info(f"Analysis cycle starting — {now.strftime('%Y-%m-%d %H:%M %Z')}")

    # 1. Build watchlist (cached, fast after first call)
    try:
        wl = build_dynamic_watchlist(include_earnings=True, include_themes=True)
        all_symbols = wl["all"]
        stock_symbols = wl["stocks"]
    except Exception as e:
        logger.error(f"Watchlist build failed: {e}")
        all_symbols = []
        stock_symbols = []

    # 2. Macro regime + cycle positioning
    macro = scan_macro()
    logger.info(f"Macro: regime={macro.get('regime')}, VIX={macro.get('vix')}, "
                f"F&G={macro.get('fear_greed')}")

    cycle = get_cycle_positioning_score()
    cycle_mult = cycle.get("conviction_multiplier", 1.0)
    logger.info(f"Cycle: score={cycle.get('score')}, zone={cycle.get('zone')}, "
                f"multiplier={cycle_mult}x")

    # 3. Technical scan (main watchlist)
    # Full scan every 5 min, reuse cached signals on 1-min quick cycles
    existing = _read_existing_signals()
    last_full = existing.get("last_full_scan", "")
    full_scan_age = 999
    if last_full:
        try:
            last_full_dt = datetime.fromisoformat(last_full)
            full_scan_age = (now - last_full_dt.astimezone(ET)).total_seconds() / 60
        except Exception:
            pass

    if full_scan_age >= 5 or not existing.get("all_signals"):
        # Full technical scan
        tech_signals = scan_technicals(all_symbols) + scan_crypto(all_symbols, macro)
        logger.info(f"Technical scan (FULL): {len(tech_signals)} signals from {len(all_symbols)} symbols")
        is_full_scan = True
    else:
        # Quick cycle — reuse previous tech signals, they're < 5 min old
        tech_signals = existing.get("all_signals", [])
        logger.info(f"Technical scan (quick): reusing {len(tech_signals)} signals ({full_scan_age:.1f}m old)")
        is_full_scan = False

    # 4. Earnings scan (only on full scans — earnings don't change every minute)
    earnings_signals = []
    if is_full_scan:
        earnings_signals = scan_earnings_signals(stock_symbols)
        logger.info(f"Earnings scan: {len(earnings_signals)} pre-earnings plays")
    else:
        earnings_signals = [s for s in existing.get("all_signals", [])
                           if "pre_earnings" in s.get("signals", [])]

    # 5. Web intelligence (less frequent — every other cycle)
    web_signals = []
    existing = _read_existing_signals()
    last_web = existing.get("last_web_scan", "")
    web_age_minutes = 999
    if last_web:
        try:
            last_web_dt = datetime.fromisoformat(last_web)
            web_age_minutes = (now - last_web_dt.astimezone(ET)).total_seconds() / 60
        except Exception:
            pass

    if web_age_minutes >= 2:
        web_signals = scan_web_signals()
        logger.info(f"Web intel scan: {len(web_signals)} discoveries")
        last_web_scan = now.isoformat()
    else:
        web_signals = existing.get("web_intel", [])
        last_web_scan = last_web
        logger.info(f"Web intel: using cached ({web_age_minutes:.0f}m old)")

    # 6. Merge all signals — deduplicate by symbol, keep highest conviction
    merged = {}
    for sig in tech_signals + earnings_signals + web_signals:
        sym = sig["symbol"]
        if sym not in merged or sig.get("conviction", 0) > merged[sym].get("conviction", 0):
            merged[sym] = sig
        else:
            # Merge signals and reasons from lower-priority into existing
            existing_entry = merged[sym]
            for s in sig.get("signals", []):
                if s not in existing_entry["signals"]:
                    existing_entry["signals"].append(s)
            existing_entry["reasons"].extend(sig.get("reasons", []))
            # Boost conviction for multi-signal convergence
            if len(existing_entry["signals"]) >= 2:
                existing_entry["conviction"] = min(
                    existing_entry["conviction"] + 0.1, 0.5
                )

    # 7. FUNDAMENTAL HEALTH CHECK — grade every buy/strong_buy signal
    #    Only run on actionable signals (not watches/sells) to avoid wasting API calls.
    #    Results are cached 24h so this is fast after the first scan of the day.
    health_checked = 0
    for sym, sig in merged.items():
        if sig["action"] not in ("buy", "strong_buy"):
            continue
        if "/USD" in sym:  # crypto handled separately
            continue
        try:
            health = get_fundamental_health(sym)
            grade = health.get("grade", "C")
            rules = health.get("trading_rules", {})

            sig["health_grade"] = grade
            sig["health_score"] = health.get("score", 50)
            sig["health_label"] = health.get("label", "UNKNOWN")
            sig["health_rules"] = rules
            sig["health_pillars"] = health.get("pillars", {})
            sig["health_strategic_boost"] = health.get("grade_upgraded", False)
            sig["health_base_grade"] = health.get("base_grade", grade)

            # Grade D/F: block the buy
            if not rules.get("buy_allowed", True):
                sig["action"] = "watch"
                sig["conviction"] = 0.05
                sig["reasons"].append(
                    f"BLOCKED by fundamentals: grade {grade} ({health.get('label')}) "
                    f"— score {health.get('score')}/100. Cheap ≠ good."
                )
                logger.info(f"{sym}: buy BLOCKED — health grade {grade}")

            # Grade C: cap conviction, add caution note
            elif grade == "C":
                cap = rules.get("conviction_cap", 0.25)
                if sig["conviction"] > cap:
                    sig["conviction"] = cap
                sig["reasons"].append(
                    f"Fundamentals CAUTION: grade C ({health.get('score')}/100) "
                    f"— capped at {cap:.0%} conviction, 5% stop-loss"
                )

            # Grade A/B: stamp approval, may boost
            else:
                boost_note = ""
                if health.get("grade_upgraded"):
                    boost_note = (
                        f" [STRATEGIC BOOST {health.get('base_grade')}->{grade}: "
                        f"{'; '.join(health.get('strategic', {}).get('details', [])[:2])}]"
                    )
                sig["reasons"].append(
                    f"Fundamentals {grade} ({health.get('label')}): "
                    f"score {health.get('score')}/100 — "
                    f"{'hold through panic' if rules.get('hold_through_panic') else 'normal rules'}"
                    f"{boost_note}"
                )

            health_checked += 1
        except Exception as e:
            logger.debug(f"Health check skipped for {sym}: {e}")

    logger.info(f"Fundamental health: checked {health_checked} buy signals")

    # 8. EDGE SIGNALS — insider transactions, options flow, sector rotation, earnings revisions
    #    These layers add signal convergence that most retail bots don't have.
    #    Only run on full scans (not every 1-min incremental update).
    edge_enriched = 0
    sector_data = None
    if not is_full_scan:
        logger.debug("Edge enrichment skipped (incremental scan)")
    if is_full_scan:
        # 8a. Sector rotation — run once, use for all signals
        try:
            sector_data = get_sector_rotation()
            logger.info(
                f"Sector rotation: phase={sector_data.get('rotation_phase', '?')}, "
                f"top={sector_data.get('top_sector', '?')}, "
                f"avoid={sector_data.get('avoid_sector', '?')}"
            )
        except Exception as e:
            logger.debug(f"Sector rotation scan failed: {e}")

        # 8b. Enrich each buy signal with edge data
        buy_sigs = [s for s in merged.values() if s["action"] in ("buy", "strong_buy")]
        logger.info(f"Edge enrichment: {len(buy_sigs)} buy/strong_buy signals to enrich")
        for sig in buy_sigs:
            sym = sig["symbol"]
            if "/USD" in sym:  # skip crypto
                continue
            try:
                # Insider transactions
                try:
                    insider = get_insider_activity(sym)
                    sig["insider_signal"] = insider.get("insider_signal", "neutral")
                    sig["insider_confidence"] = insider.get("insider_confidence", 0)
                    if insider.get("insider_signal") in ("buy", "strong_buy"):
                        sig["reasons"].append(
                            f"INSIDER BUYING: {insider.get('net_buys', 0)} insiders bought "
                            f"${insider.get('total_buy_value', 0):,.0f} in last 90d "
                            f"(conf={insider.get('insider_confidence', 0):.2f})"
                        )
                        # Boost conviction for insider buying
                        sig["conviction"] = min(sig["conviction"] * 1.15, 0.5)
                    elif insider.get("insider_signal") in ("sell", "strong_sell"):
                        sig["reasons"].append(
                            f"INSIDER SELLING: {insider.get('net_sells', 0)} insiders sold "
                            f"${insider.get('total_sell_value', 0):,.0f} — caution"
                        )
                        sig["conviction"] = sig["conviction"] * 0.8
                except Exception:
                    pass

                # Options flow
                try:
                    opts = get_options_flow(sym)
                    sig["options_signal"] = opts.get("signal", "neutral")
                    sig["options_confidence"] = opts.get("confidence", 0)
                    if opts.get("signal") in ("strongly_bullish", "bullish"):
                        sig["reasons"].append(
                            f"OPTIONS FLOW {opts['signal'].upper()}: "
                            f"P/C={opts.get('put_call_ratio', '?'):.2f}, "
                            f"smart money {opts.get('smart_money_direction', '?')}"
                        )
                        sig["conviction"] = min(sig["conviction"] * 1.1, 0.5)
                    elif opts.get("signal") in ("strongly_bearish", "bearish"):
                        sig["reasons"].append(
                            f"OPTIONS FLOW {opts['signal'].upper()}: "
                            f"P/C={opts.get('put_call_ratio', '?'):.2f} — smart money bearish"
                        )
                        sig["conviction"] = sig["conviction"] * 0.85
                except Exception:
                    pass

                # Sector rotation
                try:
                    if sector_data:
                        sector_check = is_sector_favorable(sym)
                        sig["sector_favorable"] = sector_check.get("favorable", True)
                        sig["sector_status"] = sector_check.get("status", "neutral")
                        if sector_check.get("favorable"):
                            sig["reasons"].append(
                                f"SECTOR TAILWIND: {sector_check.get('sector', '?')} "
                                f"has {sector_check.get('status', '?')} — wind at your back"
                            )
                        elif sector_check.get("status") in ("outflow", "turning_down"):
                            sig["reasons"].append(
                                f"SECTOR HEADWIND: {sector_check.get('sector', '?')} "
                                f"has {sector_check.get('status', '?')} — swimming upstream"
                            )
                            sig["conviction"] = sig["conviction"] * 0.9
                except Exception:
                    pass

                # Earnings estimate revisions
                try:
                    revisions = get_estimate_momentum(sym)
                    sig["revision_signal"] = revisions.get("signal", "neutral")
                    sig["revision_confidence"] = revisions.get("confidence", 0)
                    if revisions.get("signal") in ("strong_positive", "positive"):
                        sig["reasons"].append(
                            f"ESTIMATES RISING: {revisions.get('summary', 'analysts upgrading')}"
                        )
                        sig["conviction"] = min(sig["conviction"] * 1.1, 0.5)
                    elif revisions.get("signal") in ("strong_negative", "negative"):
                        sig["reasons"].append(
                            f"ESTIMATES FALLING: {revisions.get('summary', 'analysts downgrading')}"
                        )
                        sig["conviction"] = sig["conviction"] * 0.85
                except Exception:
                    pass

                edge_enriched += 1
            except Exception as e:
                logger.debug(f"Edge enrichment failed for {sym}: {e}")

        logger.info(f"Edge signals: enriched {edge_enriched} buy signals (insider/options/sector/revisions)")

    # 8c. Historical pattern analysis (5yr lookback) — only on full scans
    #     Adds long-term context: drawdown history, seasonal bias, mean reversion.
    hist_analyzed = 0
    if is_full_scan:
        buy_sigs = [s for s in merged.values() if s["action"] in ("buy", "strong_buy")]
        for sig in buy_sigs[:20]:
            sym = sig["symbol"]
            if "/USD" in sym:
                continue
            try:
                pattern = analyze_historical_patterns(sym, years=5)
                if pattern:
                    sig["historical"] = pattern
                    action, boost, reason = _historical_signal(pattern)
                    if reason:
                        sig["reasons"].append(reason)
                    if boost != 0:
                        old_conv = sig["conviction"]
                        sig["conviction"] = round(min(max(old_conv + boost, 0.05), 0.5), 3)
                    hist_analyzed += 1
            except Exception as e:
                logger.debug(f"Historical analysis failed for {sym}: {e}")

        logger.info(f"Historical patterns: analyzed {hist_analyzed} stocks (5yr lookback)")

    # 9. LOCAL LLM DEEP ANALYSIS (GPU) — only on top buy signals, only on full scans
    #    Runs after every other score change, so it reviews the final top 15 and
    #    nothing can raise a score it has cut.
    #    Runs a local Ollama model for nuanced analysis Python rules can't do:
    #    value trap detection, moat assessment, news sentiment, second opinions.
    llm_analyzed = 0
    if is_full_scan and llm_available():
        # Only analyze actionable buy signals (top 15 by conviction)
        buy_signals = sorted(
            [s for s in merged.values() if s["action"] in ("buy", "strong_buy")],
            key=lambda x: x.get("conviction", 0),
            reverse=True,
        )[:15]

        for sig in buy_signals:
            sym = sig["symbol"]
            if "/USD" in sym:  # skip crypto for LLM analysis
                continue
            try:
                technicals = {
                    "price": sig.get("price", 0),
                    "rsi": sig.get("rsi", 0),
                    "macd": sig.get("macd"),
                    "macd_signal": sig.get("macd_signal"),
                    "sma20": sig.get("sma20"),
                    "sma50": sig.get("sma50"),
                }
                # Get news headlines for the stock
                try:
                    from tools.market_data import get_news_headlines
                    news_items = get_news_headlines(sym)
                    # A failed fetch returns an item with no title: that means "no news", not a blank headline
                    news_headlines = [n["title"] for n in news_items if n.get("title")][:5]
                except Exception:
                    news_headlines = []

                health = {"pillars": sig.get("health_pillars", {})}
                llm_result = llm_analyze(
                    symbol=sym,
                    fundamentals=health,
                    technicals=technicals,
                    news=news_headlines,
                    health_grade=sig.get("health_grade", "B"),
                    health_score=sig.get("health_score", 50),
                )

                if llm_result:
                    sig["llm_verdict"] = llm_result.get("verdict", "HOLD")
                    sig["llm_confidence"] = llm_result.get("confidence", 0.5)
                    sig["llm_reasoning"] = llm_result.get("reasoning", "")
                    sig["llm_value_trap"] = llm_result.get("is_value_trap", False)
                    sig["llm_moat_intact"] = llm_result.get("moat_intact", True)
                    sig["llm_news_sentiment"] = llm_result.get("news_sentiment", "neutral")
                    sig["llm_catalysts"] = llm_result.get("catalysts", [])
                    sig["llm_risks"] = llm_result.get("risks", [])

                    # VALUE TRAP DETECTION: if LLM says it's a trap, downgrade
                    if llm_result.get("is_value_trap") and not llm_result.get("moat_intact"):
                        old_action = sig["action"]
                        sig["action"] = "watch"
                        sig["conviction"] = 0.05
                        sig["reasons"].append(
                            f"GPU LLM: VALUE TRAP detected — {llm_result.get('reasoning', '')}. "
                            f"Downgraded from {old_action} to watch."
                        )
                        logger.info(f"{sym}: LLM flagged as VALUE TRAP")

                    # LLM DISAGREES: if verdict is SELL/AVOID/STRONG_SELL, reduce conviction
                    elif llm_result.get("verdict") in ("SELL", "AVOID", "STRONG_SELL"):
                        sig["conviction"] = max(sig["conviction"] * 0.5, 0.05)
                        sig["reasons"].append(
                            f"GPU LLM caution ({llm_result['verdict']}): "
                            f"{llm_result.get('reasoning', '')} — conviction halved"
                        )
                        logger.info(f"{sym}: LLM disagrees — {llm_result['verdict']}")

                    # LLM AGREES: add insight to reasons
                    else:
                        sentiment = llm_result.get("news_sentiment", "neutral")
                        catalysts = ", ".join(llm_result.get("catalysts", [])[:2])
                        sig["reasons"].append(
                            f"GPU LLM: {llm_result['verdict']} (conf={llm_result.get('confidence', 0):.2f})"
                            f"{f' | catalysts: {catalysts}' if catalysts else ''}"
                            f" | news: {sentiment} | moat: {'intact' if llm_result.get('moat_intact') else 'ERODING'}"
                        )

                    llm_analyzed += 1
            except Exception as e:
                logger.debug(f"LLM analysis skipped for {sym}: {e}")

        logger.info(f"GPU LLM analysis: {llm_analyzed} stocks analyzed")
    elif is_full_scan:
        logger.info("GPU LLM: Ollama not available — skipping deep analysis")

    # 10. Sort by conviction descending
    all_signals = sorted(merged.values(), key=lambda x: x.get("conviction", 0), reverse=True)

    # 11. Categorize
    strong_buys = [s for s in all_signals if s["action"] == "strong_buy"]
    buys = [s for s in all_signals if s["action"] == "buy"]
    watches = [s for s in all_signals if s["action"] == "watch"]
    sells = [s for s in all_signals if s["action"] in ("sell", "partial_sell")]

    # Convictions are saved BEFORE the cycle multiplier. The trading agent applies
    # it once, using the live score at trade time. Applying it here as well would
    # square it (0.7x -> 0.49x in greed, 1.5x -> 2.25x in extreme fear).

    # 12. Build strategy output
    strategy = {
        "generated_at": now.isoformat(),
        "market_hours": _is_market_hours(),
        "macro": macro,
        "cycle": cycle,
        "gpu_llm": {
            "available": llm_available(),
            "analyzed": llm_analyzed,
            "model": LLM_MODEL,
        },
        "edge_signals": {
            "enriched": edge_enriched,
            "sector_rotation": {
                "phase": sector_data.get("rotation_phase", "unknown") if sector_data else "not_scanned",
                "top_sector": sector_data.get("top_sector", "?") if sector_data else "?",
                "avoid_sector": sector_data.get("avoid_sector", "?") if sector_data else "?",
                "inflows": [s.get("sector", s) if isinstance(s, dict) else s for s in (sector_data.get("inflows", []) if sector_data else [])],
                "outflows": [s.get("sector", s) if isinstance(s, dict) else s for s in (sector_data.get("outflows", []) if sector_data else [])],
            } if sector_data else {"phase": "not_scanned"},
        },
        "summary": {
            "strong_buys": len(strong_buys),
            "buys": len(buys),
            "watches": len(watches),
            "sells": len(sells),
            "total_signals": len(all_signals),
            "llm_analyzed": llm_analyzed,
            "edge_enriched": edge_enriched,
            "historical_analyzed": hist_analyzed,
        },
        "strong_buys": strong_buys,
        "buys": buys,
        "watches": watches,
        "sells": sells,
        "all_signals": all_signals,
        "web_intel": web_signals,
        "last_web_scan": last_web_scan,
        "watchlist_size": len(all_symbols),
        "last_full_scan": now.isoformat() if is_full_scan else existing.get("last_full_scan", now.isoformat()),
    }

    # 13. Write to disk
    _write_signals(strategy)

    logger.info(
        f"Analysis complete: {len(strong_buys)} strong buys, {len(buys)} buys, "
        f"{len(watches)} watches, {len(sells)} sells"
    )

    return strategy


def _read_existing_signals() -> dict:
    """Read existing signals file."""
    try:
        if os.path.exists(_SIGNALS_FILE):
            with open(_SIGNALS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def _write_signals(data: dict) -> None:
    """Write signals to disk."""
    os.makedirs(_DATA_DIR, exist_ok=True)
    try:
        with open(_SIGNALS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to write signals: {e}")


# ── Continuous loop ───────────────────────────────────────────────────────

def run_continuous(market_interval: int = 60, off_hours_interval: int = 600):
    """
    Run the analysis agent in a continuous loop.

    Parameters
    ----------
    market_interval : int
        Seconds between cycles during market hours (default: 60 = 1 min)
    off_hours_interval : int
        Seconds between cycles outside market hours (default: 600 = 10 min)
    """
    logger.info("=" * 60)
    logger.info("Continuous Analysis Agent starting")
    logger.info(f"Market hours interval: {market_interval}s | Off-hours: {off_hours_interval}s")
    logger.info("=" * 60)

    gpu_ready = llm_available()
    print("\n" + "=" * 60)
    print("  Analysis Agent — Continuous Market Scanner")
    print(f"  Market hours: scan every {market_interval // 60} min")
    print(f"  Off-hours:    scan every {off_hours_interval // 60} min")
    print(f"  GPU LLM:      {LLM_MODEL if gpu_ready else 'NOT AVAILABLE'}")
    print(f"  Output:       data/signals.json")
    print(f"  Started:      {datetime.now(ET).strftime('%Y-%m-%d %H:%M %Z')}")
    print("=" * 60 + "\n")

    cycle_count = 0
    while True:
        try:
            cycle_count += 1
            now = datetime.now(ET)
            market_open = _is_market_hours()

            print(
                f"[Analysis] Cycle #{cycle_count} — "
                f"{now.strftime('%H:%M ET')} — "
                f"{'MARKET OPEN' if market_open else 'off-hours'}"
            )

            strategy = run_analysis_cycle()

            summary = strategy["summary"]
            llm_count = summary.get("llm_analyzed", 0)
            llm_tag = f" | GPU LLM: {llm_count} analyzed" if llm_count > 0 else ""
            print(
                f"[Analysis] Signals: "
                f"{summary['strong_buys']} strong buys, "
                f"{summary['buys']} buys, "
                f"{summary['watches']} watches, "
                f"{summary['sells']} sells{llm_tag}"
            )

            # Print top signals
            for sig in strategy.get("strong_buys", [])[:3]:
                print(f"  >> STRONG BUY: {sig['symbol']} — {sig['reasons'][0]}")
            for sig in strategy.get("buys", [])[:5]:
                print(f"  >  BUY: {sig['symbol']} conv={sig['conviction']:.2f} — {sig['reasons'][0][:80]}")

            interval = market_interval if market_open else off_hours_interval
            next_time = now.strftime('%H:%M')
            print(f"[Analysis] Next scan in {interval // 60} min\n")

            time.sleep(interval)

        except KeyboardInterrupt:
            logger.info("Analysis agent stopped by user")
            print("\n[Analysis] Stopped.\n")
            break
        except Exception as e:
            logger.error(f"Analysis cycle error: {e}", exc_info=True)
            print(f"[Analysis] Error: {e} — retrying in 60s")
            time.sleep(60)


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
        handlers=[
            logging.FileHandler("logs/analysis.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    run_continuous()
