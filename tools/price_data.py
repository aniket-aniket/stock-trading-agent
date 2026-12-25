"""Clean-up for price history returned by yfinance."""

import pandas as pd


def drop_missing_closes(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """
    Drop rows that have no closing price.

    Yahoo sometimes returns the current day's bar with NaN prices. A single
    trailing NaN turns RSI, moving averages and "latest price" into NaN, and
    since every comparison with NaN is False, signals silently disappear.

    Wrap every yf.download() / Ticker.history() call with this. For
    multi-ticker frames a row is kept if at least one ticker has a close.
    """
    if df is None or df.empty or "Close" not in df.columns.get_level_values(0):
        return df
    close = df["Close"]
    has_close = close.notna().any(axis=1) if isinstance(close, pd.DataFrame) else close.notna()
    return df[has_close]
