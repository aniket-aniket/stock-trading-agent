"""Sector rotation detector — identifies where institutional money is flowing
TO and FROM across market sectors using relative strength and momentum analysis.

Tracks 12 sector ETFs against SPY as benchmark and classifies each sector:
  - "inflow"      — money actively rotating IN  (positive momentum + outperforming)
  - "outflow"     — money actively rotating OUT (negative momentum + underperforming)
  - "turning_up"  — rotation starting (was underperforming, now accelerating)
  - "turning_down"— rotation ending  (was outperforming, now decelerating)
  - "neutral"     — no clear rotation signal

Derives an overall rotation phase:
  - "risk_on"   — Tech + Discretionary leading (growth / early-cycle)
  - "risk_off"  — Staples + Utilities + Healthcare leading (defensive)
  - "late_cycle" — Energy + Materials leading (inflation / commodity)
  - "mixed"     — no dominant theme

4-hour cache — sector rotation is a daily/weekly phenomenon, not intraday.
"""

import logging
import time
from typing import Optional

import pandas as pd
import yfinance as yf

from tools.price_data import drop_missing_closes

logger = logging.getLogger("sector_rotation")

# ── Sector ETF universe ─────────────────────────────────────────────────────

SECTOR_ETFS: dict[str, str] = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financials": "XLF",
    "Energy": "XLE",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
    "Semiconductors": "SMH",
}

_BENCHMARK = "SPY"

# ── Cache ────────────────────────────────────────────────────────────────────

_cache: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 14400  # 4 hours

# ── Rotation phase classification buckets ────────────────────────────────────

_RISK_ON_SECTORS = {"Technology", "Consumer Discretionary", "Semiconductors"}
_RISK_OFF_SECTORS = {"Consumer Staples", "Utilities", "Healthcare"}
_LATE_CYCLE_SECTORS = {"Energy", "Materials"}


# ── Internal helpers ─────────────────────────────────────────────────────────

def _download_history(ticker: str, period: str = "3mo") -> Optional[pd.DataFrame]:
    """Download daily OHLCV for a single ticker, returning a flat DataFrame."""
    try:
        df = drop_missing_closes(yf.download(ticker, period=period, progress=False, auto_adjust=True))
        if df.empty:
            return None
        # Flatten MultiIndex columns produced by yfinance batch downloads
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        logger.warning(f"Failed to download {ticker}: {e}")
        return None


def _compute_return(close: pd.Series, days: int) -> Optional[float]:
    """Compute trailing return over `days` trading days from the close series."""
    if close is None or len(close) < days + 1:
        return None
    try:
        current = float(close.iloc[-1])
        prior = float(close.iloc[-(days + 1)])
        if prior == 0:
            return None
        return round((current - prior) / prior * 100, 2)
    except (IndexError, ValueError):
        return None


def _compute_volume_trend(volume: pd.Series) -> Optional[float]:
    """Ratio of 5-day average volume to 20-day average volume.

    > 1.3 indicates increasing institutional interest.
    < 0.7 indicates fading interest.
    """
    if volume is None or len(volume) < 20:
        return None
    try:
        avg_5 = float(volume.iloc[-5:].mean())
        avg_20 = float(volume.iloc[-20:].mean())
        if avg_20 == 0:
            return None
        return round(avg_5 / avg_20, 2)
    except (IndexError, ValueError):
        return None


def _classify_sector(
    relative_strength_1w: float,
    relative_strength_1m: float,
    momentum_shift: float,
) -> str:
    """Classify a sector's rotation status from its relative-strength metrics."""
    if momentum_shift > 0 and relative_strength_1w > 0:
        return "inflow"
    if momentum_shift < 0 and relative_strength_1w < 0:
        return "outflow"
    if relative_strength_1m < 0 and momentum_shift > 0:
        return "turning_up"
    if relative_strength_1m > 0 and momentum_shift < 0:
        return "turning_down"
    return "neutral"


def _determine_rotation_phase(sectors: dict[str, dict]) -> str:
    """Determine the overall market rotation phase based on which sectors lead.

    Counts inflow/turning_up signals across the risk-on, risk-off, and
    late-cycle buckets and picks the dominant theme.
    """
    risk_on_count = 0
    risk_off_count = 0
    late_cycle_count = 0

    for name, data in sectors.items():
        status = data.get("status", "neutral")
        if status not in ("inflow", "turning_up"):
            continue
        if name in _RISK_ON_SECTORS:
            risk_on_count += 1
        if name in _RISK_OFF_SECTORS:
            risk_off_count += 1
        if name in _LATE_CYCLE_SECTORS:
            late_cycle_count += 1

    # Need at least 2 sectors in a bucket to declare a phase
    if risk_on_count >= 2 and risk_on_count > risk_off_count and risk_on_count > late_cycle_count:
        return "risk_on"
    if risk_off_count >= 2 and risk_off_count > risk_on_count and risk_off_count > late_cycle_count:
        return "risk_off"
    if late_cycle_count >= 2 and late_cycle_count >= risk_on_count and late_cycle_count >= risk_off_count:
        return "late_cycle"
    return "mixed"


def _build_recommendation(inflows: list[str], outflows: list[str]) -> str:
    """Build a human-readable overweight/underweight recommendation string."""
    parts = []
    if inflows:
        parts.append(f"Overweight {', '.join(inflows[:3])}")
    if outflows:
        parts.append(f"Underweight {', '.join(outflows[:3])}")
    return ". ".join(parts) + "." if parts else "No clear rotation signal."


# ── Public API ───────────────────────────────────────────────────────────────

def get_sector_rotation() -> dict:
    """Analyze sector rotation across 12 sector ETFs vs SPY benchmark.

    Downloads 3 months of daily data, computes 1-week and 1-month returns,
    relative strength vs SPY, momentum shift (acceleration), and volume trend.

    Returns dict with:
      - rotation_phase: "risk_on" | "risk_off" | "late_cycle" | "mixed"
      - sectors: {name -> metrics dict}
      - inflows: sectors with money flowing in (sorted by momentum_shift desc)
      - outflows: sectors with money flowing out
      - recommendation: human-readable overweight/underweight text
      - top_sector: sector with highest momentum_shift
      - avoid_sector: sector with lowest momentum_shift
    """
    now = time.time()

    # Cache hit
    if "rotation" in _cache:
        ts, result = _cache["rotation"]
        if now - ts < _CACHE_TTL:
            out = dict(result)
            out["cached"] = True
            return out

    # Download benchmark
    spy_df = _download_history(_BENCHMARK)
    if spy_df is None or len(spy_df) < 22:
        logger.error("Cannot download SPY benchmark data")
        return {"error": "SPY benchmark data unavailable", "sectors": {}}

    spy_close = spy_df["Close"].squeeze()
    spy_1w = _compute_return(spy_close, 5)
    spy_1m = _compute_return(spy_close, 21)

    if spy_1w is None or spy_1m is None:
        logger.error("SPY return computation failed — insufficient data")
        return {"error": "SPY return computation failed", "sectors": {}}

    # Analyze each sector
    sectors: dict[str, dict] = {}

    for sector_name, etf_ticker in SECTOR_ETFS.items():
        df = _download_history(etf_ticker)
        if df is None or len(df) < 22:
            logger.warning(f"Skipping {sector_name} ({etf_ticker}) — insufficient data")
            sectors[sector_name] = {
                "etf": etf_ticker,
                "return_1w": None,
                "return_1m": None,
                "relative_strength_1w": None,
                "relative_strength_1m": None,
                "momentum_shift": None,
                "volume_trend": None,
                "status": "neutral",
                "error": "insufficient data",
            }
            continue

        close = df["Close"].squeeze()
        volume = df["Volume"].squeeze()

        ret_1w = _compute_return(close, 5)
        ret_1m = _compute_return(close, 21)

        if ret_1w is None or ret_1m is None:
            logger.warning(f"Skipping {sector_name} ({etf_ticker}) — return computation failed")
            sectors[sector_name] = {
                "etf": etf_ticker,
                "return_1w": ret_1w,
                "return_1m": ret_1m,
                "relative_strength_1w": None,
                "relative_strength_1m": None,
                "momentum_shift": None,
                "volume_trend": None,
                "status": "neutral",
                "error": "return computation failed",
            }
            continue

        rs_1w = round(ret_1w - spy_1w, 2)
        rs_1m = round(ret_1m - spy_1m, 2)
        momentum = round(rs_1w - rs_1m, 2)
        vol_trend = _compute_volume_trend(volume)
        status = _classify_sector(rs_1w, rs_1m, momentum)

        sectors[sector_name] = {
            "etf": etf_ticker,
            "return_1w": ret_1w,
            "return_1m": ret_1m,
            "relative_strength_1w": rs_1w,
            "relative_strength_1m": rs_1m,
            "momentum_shift": momentum,
            "volume_trend": vol_trend,
            "status": status,
        }

    # Build sorted inflow/outflow lists
    inflows = sorted(
        [name for name, d in sectors.items() if d["status"] in ("inflow", "turning_up")],
        key=lambda n: sectors[n].get("momentum_shift") or -999,
        reverse=True,
    )
    outflows = sorted(
        [name for name, d in sectors.items() if d["status"] in ("outflow", "turning_down")],
        key=lambda n: sectors[n].get("momentum_shift") or 999,
    )

    # Top and avoid sectors by momentum_shift
    valid_sectors = {n: d for n, d in sectors.items() if d.get("momentum_shift") is not None}
    if valid_sectors:
        top_sector = max(valid_sectors, key=lambda n: valid_sectors[n]["momentum_shift"])
        avoid_sector = min(valid_sectors, key=lambda n: valid_sectors[n]["momentum_shift"])
    else:
        top_sector = None
        avoid_sector = None

    rotation_phase = _determine_rotation_phase(sectors)
    recommendation = _build_recommendation(inflows, outflows)

    result = {
        "rotation_phase": rotation_phase,
        "spy_return_1w": spy_1w,
        "spy_return_1m": spy_1m,
        "sectors": sectors,
        "inflows": inflows,
        "outflows": outflows,
        "recommendation": recommendation,
        "top_sector": top_sector,
        "avoid_sector": avoid_sector,
        "cached": False,
    }

    _cache["rotation"] = (now, result)
    logger.info(
        f"Sector rotation: phase={rotation_phase} | "
        f"inflows={inflows} | outflows={outflows} | top={top_sector}"
    )
    return result


def get_sector_for_stock(symbol: str) -> Optional[str]:
    """Return the GICS sector name for a stock symbol using yfinance.

    Maps yfinance sector strings to the sector names used in SECTOR_ETFS where
    possible. Returns None if the sector cannot be determined.
    """
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info or {}
        raw_sector = info.get("sector")

        if raw_sector is None:
            logger.warning(f"No sector data for {symbol}")
            return None

        # Direct match against our sector names
        if raw_sector in SECTOR_ETFS:
            return raw_sector

        # Common yfinance sector → our naming map
        _SECTOR_ALIASES: dict[str, str] = {
            "Technology": "Technology",
            "Healthcare": "Healthcare",
            "Financial Services": "Financials",
            "Energy": "Energy",
            "Consumer Cyclical": "Consumer Discretionary",
            "Consumer Defensive": "Consumer Staples",
            "Industrials": "Industrials",
            "Basic Materials": "Materials",
            "Utilities": "Utilities",
            "Real Estate": "Real Estate",
            "Communication Services": "Communication Services",
        }

        mapped = _SECTOR_ALIASES.get(raw_sector)
        if mapped:
            return mapped

        # Fallback: check industry for semiconductor classification
        industry = info.get("industry", "")
        if "semiconductor" in industry.lower():
            return "Semiconductors"

        logger.info(f"{symbol} sector '{raw_sector}' not in rotation map — returning raw")
        return raw_sector

    except Exception as e:
        logger.warning(f"get_sector_for_stock({symbol}) failed: {e}")
        return None


def is_sector_favorable(symbol: str) -> dict:
    """Check whether a stock's sector has favorable rotation (wind at your back).

    Combines get_sector_for_stock() with get_sector_rotation() to produce a
    single favorable/unfavorable verdict for the trading agent.

    Returns dict:
      - sector: str
      - status: "inflow" | "outflow" | "turning_up" | "turning_down" | "neutral"
      - favorable: bool
      - momentum_shift: float
      - recommendation: str (human-readable context for the trade)
    """
    sector = get_sector_for_stock(symbol)
    if sector is None:
        return {
            "symbol": symbol,
            "sector": None,
            "status": "unknown",
            "favorable": True,  # Don't block trades when data is missing
            "momentum_shift": 0.0,
            "recommendation": f"Could not determine sector for {symbol} — no rotation signal available.",
        }

    rotation = get_sector_rotation()
    if "error" in rotation:
        return {
            "symbol": symbol,
            "sector": sector,
            "status": "unknown",
            "favorable": True,
            "momentum_shift": 0.0,
            "recommendation": f"Rotation data unavailable — proceeding without sector signal.",
        }

    sector_data = rotation["sectors"].get(sector)
    if sector_data is None:
        return {
            "symbol": symbol,
            "sector": sector,
            "status": "unknown",
            "favorable": True,
            "momentum_shift": 0.0,
            "recommendation": f"{sector} not tracked in rotation model — no signal.",
        }

    status = sector_data.get("status", "neutral")
    momentum = sector_data.get("momentum_shift", 0.0) or 0.0

    # Favorable: inflow, turning_up, or neutral
    # Unfavorable: outflow, turning_down
    if status == "inflow":
        favorable = True
        rec = (
            f"{sector} has strong money inflow — wind at your back. "
            f"Momentum shift {momentum:+.2f}%."
        )
    elif status == "turning_up":
        favorable = True
        rec = (
            f"{sector} is turning up — early rotation signal. "
            f"Was underperforming, now accelerating. Momentum shift {momentum:+.2f}%."
        )
    elif status == "outflow":
        favorable = False
        rec = (
            f"{sector} has active money outflow — swimming upstream. "
            f"Consider waiting for rotation to stabilize. Momentum shift {momentum:+.2f}%."
        )
    elif status == "turning_down":
        favorable = False
        rec = (
            f"{sector} is turning down — rotation ending. "
            f"Was outperforming, now decelerating. Momentum shift {momentum:+.2f}%."
        )
    else:
        favorable = True
        rec = (
            f"{sector} shows neutral rotation — no strong headwind or tailwind. "
            f"Momentum shift {momentum:+.2f}%."
        )

    return {
        "symbol": symbol,
        "sector": sector,
        "status": status,
        "favorable": favorable,
        "momentum_shift": momentum,
        "recommendation": rec,
    }
