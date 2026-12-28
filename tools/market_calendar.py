"""
Market calendar utility for the stock trading agent.

Determines whether US equity markets are open on a given date.
Hardcodes the 2026 and 2027 NYSE/NASDAQ holidays and skips weekends.
Add each new year from https://www.nyse.com/markets/hours-calendars

Usage:
    from tools.market_calendar import is_trading_day, get_next_trading_day
    if is_trading_day():
        # run session
"""

from datetime import date, datetime, time, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# 2026 US Market Holidays (NYSE/NASDAQ official schedule)
# ---------------------------------------------------------------------------
# Full-day closures only.  Early closes (e.g. day-before-Thanksgiving) are
# noted in comments but NOT listed as holidays — the scheduler handles them
# by simply not scheduling a session after 1 PM on those days.

_HOLIDAYS_2026 = {
    date(2026, 1, 1),   # New Year's Day
    date(2026, 1, 19),  # Martin Luther King Jr. Day
    date(2026, 2, 16),  # Presidents' Day
    date(2026, 4, 3),   # Good Friday
    date(2026, 5, 25),  # Memorial Day
    date(2026, 7, 3),   # Independence Day (observed, falls on Friday)
    date(2026, 9, 7),   # Labor Day
    date(2026, 11, 26), # Thanksgiving Day
    date(2026, 11, 27), # Black Friday (half-day — treated as closed for safety)
    date(2026, 12, 25), # Christmas Day
}


_HOLIDAYS_2027 = {
    date(2027, 1, 1),   # New Year's Day
    date(2027, 1, 18),  # Martin Luther King Jr. Day
    date(2027, 2, 15),  # Presidents' Day
    date(2027, 3, 26),  # Good Friday
    date(2027, 5, 31),  # Memorial Day
    date(2027, 6, 18),  # Juneteenth (observed)
    date(2027, 7, 5),   # Independence Day (observed)
    date(2027, 9, 6),   # Labor Day
    date(2027, 11, 25), # Thanksgiving Day
    date(2027, 11, 26), # Black Friday (half-day, treated as closed for safety)
    date(2027, 12, 24), # Christmas Day (observed)
}


def is_trading_day(check_date: Optional[date] = None) -> bool:
    """
    Return True if US equity markets are open on *check_date*.

    Parameters
    ----------
    check_date : date, optional
        The date to check.  Defaults to today (local clock date).

    Returns
    -------
    bool
        True  → markets are open (weekday, not a holiday)
        False → markets are closed (weekend or holiday)

    Examples
    --------
    >>> from datetime import date
    >>> is_trading_day(date(2026, 1, 1))   # New Year's Day
    False
    >>> is_trading_day(date(2026, 1, 2))   # First trading day of 2026
    True
    >>> is_trading_day(date(2026, 1, 3))   # Saturday
    False
    """
    if check_date is None:
        check_date = date.today()

    # Weekends (Monday=0 … Sunday=6)
    if check_date.weekday() >= 5:
        return False

    # Holidays
    if check_date in _HOLIDAYS_2026 | _HOLIDAYS_2027:
        return False

    return True


def is_market_open(now_et: datetime) -> bool:
    """True during regular trading hours. *now_et* must be US Eastern time."""
    return is_trading_day(now_et.date()) and time(9, 30) <= now_et.time() < time(16, 0)


def get_next_trading_day(from_date: Optional[date] = None) -> date:
    """
    Return the next trading day strictly after *from_date*.

    Parameters
    ----------
    from_date : date, optional
        Start of the search window.  Defaults to today.

    Returns
    -------
    date
        The next calendar date that is a trading day.
    """
    if from_date is None:
        from_date = date.today()

    candidate = from_date + timedelta(days=1)
    while not is_trading_day(candidate):
        candidate += timedelta(days=1)
    return candidate


def get_holidays_2026() -> set:
    """Return the set of 2026 market holiday dates (read-only copy)."""
    return set(_HOLIDAYS_2026)
