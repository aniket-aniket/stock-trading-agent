"""RSI follows the standard (Wilder) formula. No network."""

import pandas as pd
import pytest

from tools import market_data
from tools.market_data import wilder_rsi

# Widely published worked example of Wilder's 14-day RSI
PRICES = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28,
          46.28, 46.00, 46.03, 46.41, 46.22, 45.64]


@pytest.mark.parametrize("days,expected", [(15, 70.46), (16, 66.25), (17, 66.48), (18, 69.35), (19, 66.29), (20, 57.92)])
def test_matches_the_published_example(days, expected):
    assert wilder_rsi(pd.Series(PRICES[:days])) == pytest.approx(expected, abs=0.01)


# GEV, 31 Dec 2026: sold as "rose too fast" while falling, because the drop of 10 Dec left the 14 days
GEV = [731.4, 739.5, 741.5, 691.8, 684.9, 703.6, 706.2, 767.1, 805.2, 817.7, 822.2, 799.2, 814.8, 813.7,
       816.1, 809.3, 807.0, 796.7]


def test_rsi_never_rises_on_a_day_the_price_falls():
    for end in range(16, len(GEV) + 1):
        if GEV[end - 1] < GEV[end - 2]:
            assert wilder_rsi(pd.Series(GEV[:end])) < wilder_rsi(pd.Series(GEV[:end - 1]))


@pytest.mark.parametrize("prices,expected", [
    (range(1, 40), 100), (range(40, 1, -1), 0), ([5] * 40, 50),
])
def test_one_way_and_flat_prices(prices, expected):
    assert wilder_rsi(pd.Series(prices, dtype=float)) == expected


def test_indicators_use_it(monkeypatch):
    close = pd.Series([100.0] * 42 + GEV, index=pd.date_range("2026-10-01", periods=60))
    monkeypatch.setattr(market_data.yf, "download", lambda *a, **k: pd.DataFrame({"Close": close}))
    assert market_data.get_technical_indicators("GEV")["rsi_14"] == round(wilder_rsi(close), 2)
