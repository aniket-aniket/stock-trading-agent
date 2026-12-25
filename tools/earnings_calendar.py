"""Earnings calendar tool — fetches upcoming earnings dates and estimates via yfinance."""

import json
import logging
import os
from datetime import datetime, timedelta

import yfinance as yf

logger = logging.getLogger(__name__)


def get_earnings_calendar(symbol: str) -> dict:
    """
    Get upcoming earnings date, analyst EPS/revenue estimates, and recent
    earnings surprise history for a stock symbol.

    Returns a dict with:
      - next_earnings_date
      - eps_estimate, revenue_estimate
      - last 4 quarters of earnings surprises (actual vs estimate)
      - average_surprise_pct (historical beat/miss trend)
    """
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info or {}

        # --- Next earnings date ---
        cal = ticker.calendar
        earnings_date = None
        if isinstance(cal, dict):
            raw = cal.get("Earnings Date")
            if isinstance(raw, list) and raw:
                earnings_date = str(raw[0])
            elif raw is not None:
                earnings_date = str(raw)
        elif hasattr(cal, "iloc"):
            # DataFrame format (older yfinance)
            try:
                earnings_date = str(cal.iloc[0, 0])
            except Exception:
                pass

        # --- Analyst estimates from info ---
        eps_estimate = info.get("earningsEstimate") or info.get("epsForward")
        revenue_estimate = info.get("revenueEstimate") or info.get("revenueForward")

        # --- Earnings history (last 4 quarters of surprises) ---
        earnings_hist = []
        avg_surprise_pct = None
        try:
            eh = ticker.earnings_history
            if eh is not None and hasattr(eh, "iterrows"):
                surprises = []
                for _, row in eh.iterrows():
                    actual = row.get("epsActual")
                    estimate = row.get("epsEstimate") or row.get("epsDifference") and None
                    # surprisePercent is a fraction (0.04 = 4%), despite its name
                    fraction = row.get("surprisePercent")
                    surprise_pct = None if _is_nan(fraction) else round(float(fraction) * 100, 2)
                    quarter_date = str(row.name) if hasattr(row, "name") else None

                    entry = {
                        "quarter": quarter_date,
                        "eps_actual": float(actual) if actual is not None else None,
                        "eps_estimate": float(estimate) if estimate is not None else None,
                        "surprise_pct": surprise_pct,
                    }
                    earnings_hist.append(entry)
                    if surprise_pct is not None:
                        surprises.append(surprise_pct)

                if surprises:
                    avg_surprise_pct = round(sum(surprises) / len(surprises), 2)
        except Exception as e:
            logger.debug(f"earnings_history parse for {symbol}: {e}")

        # --- Fallback: try earnings_dates for the next date ---
        if earnings_date is None:
            try:
                ed = ticker.earnings_dates
                if ed is not None and not ed.empty:
                    future_dates = ed.index[ed.index >= datetime.now()]
                    if len(future_dates) > 0:
                        earnings_date = str(future_dates[0].date())
                    else:
                        # Show the most recent one
                        earnings_date = str(ed.index[0].date()) + " (past)"

                    # Pull EPS estimates from earnings_dates if available
                    if eps_estimate is None:
                        est_col = [c for c in ed.columns if "EPS Estimate" in c]
                        if est_col:
                            val = ed[est_col[0]].dropna()
                            if not val.empty:
                                eps_estimate = float(val.iloc[0])

                    # Build earnings history from earnings_dates too
                    if not earnings_hist:
                        for idx, row in ed.head(8).iterrows():
                            actual_col = [c for c in ed.columns if "Reported EPS" in c]
                            est_col = [c for c in ed.columns if "EPS Estimate" in c]
                            surp_col = [c for c in ed.columns if "Surprise" in c and "%" in c]

                            actual = float(row[actual_col[0]]) if actual_col and not _is_nan(row.get(actual_col[0])) else None
                            estimate = float(row[est_col[0]]) if est_col and not _is_nan(row.get(est_col[0])) else None
                            surprise = float(row[surp_col[0]]) if surp_col and not _is_nan(row.get(surp_col[0])) else None

                            if actual is not None or estimate is not None:
                                earnings_hist.append({
                                    "quarter": str(idx.date()),
                                    "eps_actual": actual,
                                    "eps_estimate": estimate,
                                    "surprise_pct": round(surprise, 2) if surprise is not None else None,  # already a percentage
                                })

                        surprises = [e["surprise_pct"] for e in earnings_hist if e["surprise_pct"] is not None]
                        if surprises:
                            avg_surprise_pct = round(sum(surprises) / len(surprises), 2)

            except Exception as e:
                logger.debug(f"earnings_dates fallback for {symbol}: {e}")

        # --- Days until earnings ---
        days_until = None
        if earnings_date and "(past)" not in str(earnings_date):
            try:
                ed_parsed = datetime.strptime(earnings_date[:10], "%Y-%m-%d")
                days_until = (ed_parsed.date() - datetime.now().date()).days  # tomorrow is 1
            except Exception:
                pass

        return {
            "symbol": symbol,
            "next_earnings_date": earnings_date,
            "days_until_earnings": days_until,
            "eps_estimate": eps_estimate,
            "revenue_estimate": revenue_estimate,
            "earnings_history": earnings_hist[-4:],  # last 4 quarters
            "avg_surprise_pct": avg_surprise_pct,
            "beat_rate": _calc_beat_rate(earnings_hist),
            "beat_rate_pct": _beat_rate_pct(earnings_hist),
        }
    except Exception as e:
        logger.error(f"get_earnings_calendar({symbol}) failed: {e}")
        return {"symbol": symbol, "error": str(e)}


def _is_nan(val) -> bool:
    """Check if a value is NaN."""
    try:
        import math
        return val is None or math.isnan(float(val))
    except (TypeError, ValueError):
        return val is None


def _count_beats(history: list) -> tuple[int, int]:
    """(quarters that beat the EPS estimate, quarters with both numbers)."""
    known = [q for q in history if q.get("eps_actual") is not None and q.get("eps_estimate") is not None]
    return sum(q["eps_actual"] > q["eps_estimate"] for q in known), len(known)


def _beat_rate_pct(history: list) -> float | None:
    """How often the company beat EPS estimates, 0-100. Use this one in code."""
    beats, total = _count_beats(history)
    return beats / total * 100 if total else None


def _calc_beat_rate(history: list) -> str | None:
    """The same as readable text, such as "3/4 (75%)"."""
    beats, total = _count_beats(history)
    return f"{beats}/{total} ({round(beats / total * 100)}%)" if total else None


def scan_upcoming_earnings(days_ahead: int = 14, universe: list | None = None) -> list[dict]:
    """
    Scan a universe of stocks and return those with earnings within `days_ahead` days.

    Returns a list of dicts sorted by earnings date (soonest first), each containing:
      - symbol, next_earnings_date, days_until_earnings, beat_rate, avg_surprise_pct

    This is called at session startup to dynamically build the earnings watchlist
    instead of hardcoding tickers.
    """
    if universe is None:
        # Dynamically get the S&P 500 universe instead of hardcoded list
        try:
            from tools.stock_screener import get_sp500_constituents
            universe = [c["symbol"] for c in get_sp500_constituents()]
            logger.info(f"Earnings scan using {len(universe)} S&P 500 constituents")
        except Exception as e:
            logger.warning(f"Failed to load S&P 500 for earnings scan: {e}")
            universe = []

    upcoming = []
    now = datetime.now()
    cutoff = now + timedelta(days=days_ahead)

    for symbol in universe:
        try:
            ticker = yf.Ticker(symbol)

            # Fast path: try calendar first (one API call)
            earnings_date = None
            cal = ticker.calendar
            if isinstance(cal, dict):
                raw = cal.get("Earnings Date")
                if isinstance(raw, list) and raw:
                    earnings_date = raw[0]
                elif raw is not None:
                    earnings_date = raw

            if earnings_date is None:
                continue

            # Parse date — handles datetime.date, datetime.datetime, and str
            import datetime as dt_module
            if isinstance(earnings_date, dt_module.date) and not isinstance(earnings_date, datetime):
                ed = datetime.combine(earnings_date, datetime.min.time())
            elif isinstance(earnings_date, datetime):
                ed = earnings_date
            elif isinstance(earnings_date, str):
                try:
                    ed = datetime.strptime(earnings_date[:10], "%Y-%m-%d")
                except ValueError:
                    continue
            elif hasattr(earnings_date, "date"):
                ed = datetime.combine(earnings_date.date(), datetime.min.time())
            else:
                continue

            days_until = (ed - now).days
            if days_until < -2 or days_until > days_ahead:
                continue

            # This one's upcoming — get full details
            full = get_earnings_calendar(symbol)
            upcoming.append(full)
            logger.info(f"Earnings scan: {symbol} reports in {days_until} days ({earnings_date})")

        except Exception as e:
            logger.debug(f"Earnings scan skip {symbol}: {e}")
            continue

    # Sort by soonest first
    upcoming.sort(key=lambda x: x.get("days_until_earnings") or 999)
    return upcoming


def get_dynamic_earnings_watchlist(days_ahead: int = 14) -> list[str]:
    """
    Return a list of ticker symbols with earnings in the next `days_ahead` days.
    This is the function called by main.py and scheduler.py to build the watchlist.
    """
    results = scan_upcoming_earnings(days_ahead=days_ahead)
    symbols = [r["symbol"] for r in results if r.get("symbol")]
    logger.info(f"Dynamic earnings watchlist ({len(symbols)} stocks): {symbols}")
    return symbols
