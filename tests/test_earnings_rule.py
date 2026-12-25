"""The "buy before earnings" rule. It never ran before: it compared "4/4 (100%)" with 75."""

import logging
from datetime import datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from agents import analysis_agent as aa
from tools import earnings_calendar


@pytest.fixture
def scan(monkeypatch):
    """Run the rule through the real earnings calendar on a made-up company."""
    def run(days=3, beats=4, surprise=0.05, rsi=55):
        actual = [1.05] * beats + [0.95] * (4 - beats)
        history = pd.DataFrame({"epsActual": actual, "epsEstimate": [1.0] * 4, "surprisePercent": [surprise] * 4})
        report = (datetime.now() + timedelta(days=days)).date()
        monkeypatch.setattr(earnings_calendar.yf, "Ticker", lambda s: SimpleNamespace(
            info={}, calendar={"Earnings Date": [report]}, earnings_history=history))
        monkeypatch.setattr(aa, "get_technical_indicators", lambda s: {"rsi_14": rsi, "current_price": 100.0})
        return aa.scan_earnings_signals(["TEST"])
    return run


def test_good_candidate_is_suggested(scan):
    [signal] = scan()
    assert (signal["action"], signal["conviction"], signal["price"], signal["rsi"]) == ("buy", 0.25, 100.0, 55)
    assert signal["reasons"] == ["Earnings in 3 days, 100% beat rate, avg surprise +5.0%"]
    assert signal["earnings_date"] == str((datetime.now() + timedelta(days=3)).date())


@pytest.mark.parametrize("case,suggested", [
    ({"days": 1}, True), ({"days": 7}, True), ({"days": 0}, False), ({"days": 8}, False), ({"days": -1}, False),
    ({"beats": 3}, True), ({"beats": 2}, False),
    ({"surprise": 0.001}, True), ({"surprise": -0.02}, False), ({"surprise": float("nan")}, False),
    ({"rsi": 69.9}, True), ({"rsi": 70}, False), ({"rsi": 85}, False), ({"rsi": None}, False),
])
def test_limits(scan, case, suggested):
    assert bool(scan(**case)) is suggested


def test_one_failure_is_reported_and_does_not_stop_the_scan(monkeypatch, caplog):
    good = {"days_until_earnings": 3, "beat_rate_pct": 100.0, "avg_surprise_pct": 5.0}
    monkeypatch.setattr(earnings_calendar, "get_earnings_calendar", lambda s: {"BAD": None, "GOOD": good}[s])
    monkeypatch.setattr(aa, "get_technical_indicators", lambda s: {"rsi_14": 50})
    with caplog.at_level(logging.WARNING):
        assert [s["symbol"] for s in aa.scan_earnings_signals(["BAD", "GOOD"])] == ["GOOD"]
    assert "BAD" in caplog.text
