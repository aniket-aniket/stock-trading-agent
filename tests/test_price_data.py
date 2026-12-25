"""Regression tests: Yahoo returning today's bar with NaN prices. No network."""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.price_data import drop_missing_closes


def bars(n=80, missing_last=True, multi=False):
    """Daily bars whose last row has volume but no prices, as Yahoo returned on 2026-12-24."""
    idx = pd.bdate_range(end="2026-12-24", periods=n)
    close = 100 + np.sin(np.arange(n) / 3) * 5 + np.arange(n) * 0.1
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                       "Volume": np.full(n, 1_000)}, index=idx)
    if missing_last:
        df.loc[idx[-1], ["Open", "High", "Low", "Close"]] = np.nan
    if multi:
        df.columns = pd.MultiIndex.from_product([df.columns, ["TEST"]])
    return df


@pytest.mark.parametrize("multi", [False, True])
def test_drops_only_rows_without_close(multi):
    df = bars(multi=multi)
    pd.testing.assert_frame_equal(drop_missing_closes(df), df.iloc[:-1])


def test_complete_data_is_unchanged():
    df = bars(missing_last=False)
    pd.testing.assert_frame_equal(drop_missing_closes(df), df)


def test_multi_ticker_row_kept_if_any_close():
    idx = pd.bdate_range(end="2026-12-24", periods=2)
    df = pd.DataFrame([[1.0, 2.0], [np.nan, 3.0]], index=idx,
                      columns=pd.MultiIndex.from_product([["Close"], ["A", "B"]]))
    assert len(drop_missing_closes(df)) == 2


def test_none_and_empty_pass_through():
    assert drop_missing_closes(None) is None
    assert drop_missing_closes(pd.DataFrame()).empty


@pytest.fixture
def yahoo_missing_last_bar(monkeypatch):
    import yfinance as yf

    class FakeTicker:
        info = {}

        def __init__(self, symbol):
            pass

        def history(self, **kwargs):
            return bars(n=2)

    monkeypatch.setattr(yf, "download", lambda *a, **k: bars(n=400, multi=True))
    monkeypatch.setattr(yf, "Ticker", FakeTicker)


def test_technical_indicators_are_numbers(yahoo_missing_last_bar):
    from tools.market_data import get_technical_indicators
    result = get_technical_indicators("TEST")
    for key in ("rsi_14", "sma_20", "sma_50", "macd", "macd_signal", "current_price"):
        assert math.isfinite(result[key]), key


def test_quote_falls_back_to_last_real_close(yahoo_missing_last_bar):
    from tools.market_data import get_stock_price
    assert get_stock_price("TEST")["price"] == pytest.approx(bars(n=2)["Close"].iloc[0], abs=1e-3)


def test_macro_helpers_return_numbers(yahoo_missing_last_bar):
    from tools import macro_data
    assert math.isfinite(macro_data._safe_price("^VIX"))
    assert math.isfinite(macro_data._daily_change_pct("^GSPC"))


def test_historical_patterns_are_numbers(yahoo_missing_last_bar):
    from agents.analysis_agent import analyze_historical_patterns
    result = analyze_historical_patterns("TEST")
    for key in ("current_price", "z_score_1y", "range_position_pct", "current_drawdown_pct"):
        assert math.isfinite(result[key]), key


def test_sector_history_has_no_missing_close(yahoo_missing_last_bar):
    from tools.sector_rotation import _download_history
    assert _download_history("XLK")["Close"].notna().all()
