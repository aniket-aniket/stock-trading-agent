"""Earnings surprises must be real percentages: beating $1.00 with $1.04 is 4, not 0.04 or 400."""

from types import SimpleNamespace

import pandas as pd
import pytest

from tools import earnings_calendar
from tools.earnings_revisions import _compute_earnings_surprise_trend

# The same quarters as Yahoo returns them: fractions here, percentages there.
HISTORY = pd.DataFrame(
    {"epsActual": [1.04, 0.98], "epsEstimate": [1.0, 1.0], "surprisePercent": [0.04, -0.02]},
    index=["2026-06-30", "2026-09-30"])
DATES = pd.DataFrame(
    {"EPS Estimate": [1.0, 1.0], "Reported EPS": [1.04, 0.98], "Surprise(%)": [4.0, -2.0]},
    index=pd.to_datetime(["2026-07-20", "2026-10-20"]))


@pytest.mark.parametrize("ticker", [
    {"calendar": {"Earnings Date": ["2027-01-20"]}, "earnings_history": HISTORY},  # normal route
    {"calendar": {}, "earnings_history": None, "earnings_dates": DATES},  # backup route
])
def test_calendar_shows_real_percentages(monkeypatch, ticker):
    monkeypatch.setattr(earnings_calendar.yf, "Ticker", lambda s: SimpleNamespace(info={}, **ticker))
    result = earnings_calendar.get_earnings_calendar("TEST")
    assert [q["surprise_pct"] for q in result["earnings_history"]] == [4.0, -2.0]
    assert result["avg_surprise_pct"] == 1.0


def test_missing_surprise_is_left_out_of_the_average(monkeypatch):
    history = HISTORY.assign(surprisePercent=[0.04, float("nan")])
    monkeypatch.setattr(earnings_calendar.yf, "Ticker", lambda s: SimpleNamespace(
        info={}, calendar={"Earnings Date": ["2027-01-20"]}, earnings_history=history))
    assert earnings_calendar.get_earnings_calendar("TEST")["avg_surprise_pct"] == 4.0


def test_trend_shows_real_percentages():
    result = _compute_earnings_surprise_trend(SimpleNamespace(earnings_dates=DATES))
    assert result["avg_surprise_pct"] == 1.0
    assert (result["beats"], result["misses"]) == (1, 1)
