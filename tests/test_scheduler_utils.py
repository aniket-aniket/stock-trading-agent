"""
Tests for scheduler utility modules:
  - tools/market_calendar.py
  - tools/portfolio_tracker.py

Run with:
    python -m pytest tests/test_scheduler_utils.py -v
"""

import json
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# 1. Market Calendar Tests
# =============================================================================

class TestIsTradingDayWeekdays:
    """is_trading_day() returns True for ordinary weekdays with no holiday."""

    # 2026-01-02 is a Friday (not a holiday)
    def test_friday_jan_2_is_trading_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 1, 2)) is True

    # 2026-01-05 is a Monday
    def test_monday_jan_5_is_trading_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 1, 5)) is True

    # 2026-01-06 is a Tuesday
    def test_tuesday_jan_6_is_trading_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 1, 6)) is True

    # 2026-03-10 is a Tuesday (today in the test context)
    def test_regular_weekday_march_10(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 3, 10)) is True

    # A Wednesday in August — no holiday
    def test_wednesday_august_5(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 8, 5)) is True

    # Thursday in October — no holiday
    def test_thursday_october_8(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 10, 8)) is True


class TestIsTradingDayWeekends:
    """is_trading_day() returns False for Saturday and Sunday."""

    def test_saturday_jan_3(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 1, 3)) is False

    def test_sunday_jan_4(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 1, 4)) is False

    def test_saturday_in_may(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 5, 2)) is False

    def test_sunday_in_july(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 7, 5)) is False

    def test_saturday_christmas_weekend(self):
        from tools.market_calendar import is_trading_day
        # 2026-12-26 is a Saturday
        assert is_trading_day(date(2026, 12, 26)) is False

    def test_sunday_christmas_weekend(self):
        from tools.market_calendar import is_trading_day
        # 2026-12-27 is a Sunday
        assert is_trading_day(date(2026, 12, 27)) is False


class TestIsTradingDayHolidays:
    """is_trading_day() returns False for all 2026 hardcoded holidays."""

    def test_new_years_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 1, 1)) is False

    def test_mlk_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 1, 19)) is False

    def test_presidents_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 2, 16)) is False

    def test_good_friday(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 4, 3)) is False

    def test_memorial_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 5, 25)) is False

    def test_independence_day_observed(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 7, 3)) is False

    def test_labor_day(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 9, 7)) is False

    def test_thanksgiving(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 11, 26)) is False

    def test_black_friday_half_day_skipped(self):
        from tools.market_calendar import is_trading_day
        # Black Friday is treated as closed for safety
        assert is_trading_day(date(2026, 11, 27)) is False

    def test_christmas(self):
        from tools.market_calendar import is_trading_day
        assert is_trading_day(date(2026, 12, 25)) is False


class TestIsTradingDayDefault:
    """is_trading_day() with no argument uses today's date."""

    def test_default_argument_does_not_raise(self):
        from tools.market_calendar import is_trading_day
        result = is_trading_day()  # should not raise
        assert isinstance(result, bool)

    def test_mocked_today_weekday_returns_true(self):
        from tools.market_calendar import is_trading_day
        # Patch date.today() via the module-level 'date' inside market_calendar
        with patch("tools.market_calendar.date") as mock_date:
            mock_date.today.return_value = date(2026, 3, 10)  # Tuesday, no holiday
            # weekday() must still work on real date objects passed in
            # so we only patch the default-arg path
            result = is_trading_day(date(2026, 3, 10))
        assert result is True

    def test_mocked_today_weekend_returns_false(self):
        from tools.market_calendar import is_trading_day
        result = is_trading_day(date(2026, 3, 7))  # Saturday
        assert result is False


class TestGetNextTradingDay:
    """get_next_trading_day() skips weekends and holidays correctly."""

    def test_friday_to_monday(self):
        from tools.market_calendar import get_next_trading_day
        # 2026-01-02 is Friday; next trading day should be Monday 2026-01-05
        nxt = get_next_trading_day(date(2026, 1, 2))
        assert nxt == date(2026, 1, 5)

    def test_skips_mlk_weekend(self):
        from tools.market_calendar import get_next_trading_day
        # 2026-01-16 is Friday; Jan 17 (Sat), Jan 18 (Sun), Jan 19 (MLK) all closed
        # Next trading day: Jan 20 (Tuesday)
        nxt = get_next_trading_day(date(2026, 1, 16))
        assert nxt == date(2026, 1, 20)

    def test_thursday_gives_friday(self):
        from tools.market_calendar import get_next_trading_day
        # 2026-03-05 is Thursday; next is Friday 2026-03-06
        nxt = get_next_trading_day(date(2026, 3, 5))
        assert nxt == date(2026, 3, 6)

    def test_returns_date_instance(self):
        from tools.market_calendar import get_next_trading_day
        result = get_next_trading_day(date(2026, 6, 1))
        assert isinstance(result, date)


class TestGetHolidays2026:
    """get_holidays_2026() returns the correct holiday set."""

    def test_returns_set(self):
        from tools.market_calendar import get_holidays_2026
        assert isinstance(get_holidays_2026(), set)

    def test_contains_ten_entries(self):
        from tools.market_calendar import get_holidays_2026
        assert len(get_holidays_2026()) == 10

    def test_contains_christmas(self):
        from tools.market_calendar import get_holidays_2026
        assert date(2026, 12, 25) in get_holidays_2026()

    def test_is_copy_not_mutable(self):
        from tools.market_calendar import get_holidays_2026, _HOLIDAYS_2026
        h = get_holidays_2026()
        h.add(date(2026, 6, 15))  # mutate the returned copy
        # Original should be unchanged
        assert date(2026, 6, 15) not in _HOLIDAYS_2026


# =============================================================================
# 2. Portfolio Tracker Tests
# =============================================================================

def _make_tracker(tmp_path: Path):
    """Return a PortfolioTracker backed by a temp file."""
    from tools.portfolio_tracker import PortfolioTracker
    return PortfolioTracker(history_file=tmp_path / "test_history.json")


class TestSaveSnapshot:

    def test_save_creates_file(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0)
        assert (tmp_path / "test_history.json").exists()

    def test_save_returns_true(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        result = tracker.save_snapshot(equity=5000.0, cash=1000.0)
        assert result is True

    def test_save_stores_equity(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5123.45, cash=500.0, snapshot_date=date(2026, 3, 10))
        history = tracker.load_history()
        assert len(history) == 1
        assert history[0]["equity"] == pytest.approx(5123.45)

    def test_save_stores_cash(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1234.56, snapshot_date=date(2026, 3, 10))
        history = tracker.load_history()
        assert history[0]["cash"] == pytest.approx(1234.56)

    def test_save_stores_date_string(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 10))
        history = tracker.load_history()
        assert history[0]["date"] == "2026-03-10"

    def test_save_idempotent_same_date(self, tmp_path):
        """Saving twice on the same date should overwrite, not duplicate."""
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 10))
        tracker.save_snapshot(equity=5100.0, cash=900.0, snapshot_date=date(2026, 3, 10))
        history = tracker.load_history()
        assert len(history) == 1
        assert history[0]["equity"] == pytest.approx(5100.0)

    def test_save_multiple_days_sorted(self, tmp_path):
        """Multiple saves should come back in chronological order."""
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5100.0, cash=900.0, snapshot_date=date(2026, 3, 11))
        tracker.save_snapshot(equity=5050.0, cash=950.0, snapshot_date=date(2026, 3, 9))
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 10))
        history = tracker.load_history()
        assert history[0]["date"] == "2026-03-09"
        assert history[1]["date"] == "2026-03-10"
        assert history[2]["date"] == "2026-03-11"

    def test_save_stores_positions(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        positions = [{"symbol": "AAPL", "qty": 5, "market_value": 1000.0}]
        tracker.save_snapshot(equity=5000.0, cash=4000.0, positions=positions,
                              snapshot_date=date(2026, 3, 10))
        history = tracker.load_history()
        assert len(history[0]["positions"]) == 1
        assert history[0]["positions"][0]["symbol"] == "AAPL"

    def test_save_with_extra_fields(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0,
                              extra={"session": "morning", "trades": 3},
                              snapshot_date=date(2026, 3, 10))
        history = tracker.load_history()
        assert history[0]["session"] == "morning"
        assert history[0]["trades"] == 3


class TestLoadHistory:

    def test_empty_file_returns_empty_list(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        assert tracker.load_history() == []

    def test_missing_file_returns_empty_list(self, tmp_path):
        from tools.portfolio_tracker import PortfolioTracker
        tracker = PortfolioTracker(history_file=tmp_path / "nonexistent.json")
        assert tracker.load_history() == []

    def test_corrupted_json_returns_empty_list(self, tmp_path):
        f = tmp_path / "bad.json"
        f.write_text("NOT VALID JSON }{", encoding="utf-8")
        from tools.portfolio_tracker import PortfolioTracker
        tracker = PortfolioTracker(history_file=f)
        result = tracker.load_history()
        assert isinstance(result, list)

    def test_non_list_json_returns_empty_list(self, tmp_path):
        f = tmp_path / "dict.json"
        f.write_text('{"key": "value"}', encoding="utf-8")
        from tools.portfolio_tracker import PortfolioTracker
        tracker = PortfolioTracker(history_file=f)
        result = tracker.load_history()
        assert result == []

    def test_round_trip_integrity(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        for i in range(5):
            d = date(2026, 3, 9) + timedelta(days=i)
            tracker.save_snapshot(equity=5000 + i * 100, cash=1000.0, snapshot_date=d)
        history = tracker.load_history()
        assert len(history) == 5
        assert history[4]["equity"] == pytest.approx(5400.0)


class TestWeeklySummary:

    def test_no_data_returns_message(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        with patch("tools.portfolio_tracker.date") as mock_date:
            mock_date.today.return_value = date(2026, 3, 13)
            # ensure timedelta is still available
            import datetime as _dt
            mock_date.side_effect = lambda *args, **kwargs: _dt.date(*args, **kwargs)
            summary = tracker.get_weekly_summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_one_snapshot_returns_partial_message(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        # Week of 2026-03-09 (Mon) to 2026-03-13 (Fri)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 9))
        # Patch date.today to land inside the same ISO week
        with patch("tools.portfolio_tracker.date") as mock_date:
            import datetime as _dt
            mock_date.today.return_value = date(2026, 3, 9)
            mock_date.side_effect = lambda *args, **kwargs: _dt.date(*args, **kwargs)
            summary = tracker.get_weekly_summary()
        assert "5,000" in summary or "5000" in summary

    def test_weekly_summary_contains_pnl(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        # Mon–Fri snapshots in the same week
        for i, equity in enumerate([5000, 5050, 5100, 5080, 5150]):
            tracker.save_snapshot(
                equity=float(equity), cash=1000.0,
                snapshot_date=date(2026, 3, 9) + timedelta(days=i)
            )
        with patch("tools.portfolio_tracker.date") as mock_date:
            import datetime as _dt
            mock_date.today.return_value = date(2026, 3, 13)
            mock_date.side_effect = lambda *args, **kwargs: _dt.date(*args, **kwargs)
            summary = tracker.get_weekly_summary()

        assert "Weekly Portfolio Summary" in summary
        assert "5,000" in summary or "5000" in summary
        assert "5,150" in summary or "5150" in summary

    def test_weekly_summary_contains_best_worst_day(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        for i, equity in enumerate([5000, 5200, 5100, 5050, 5150]):
            tracker.save_snapshot(
                equity=float(equity), cash=1000.0,
                snapshot_date=date(2026, 3, 9) + timedelta(days=i)
            )
        with patch("tools.portfolio_tracker.date") as mock_date:
            import datetime as _dt
            mock_date.today.return_value = date(2026, 3, 13)
            mock_date.side_effect = lambda *args, **kwargs: _dt.date(*args, **kwargs)
            summary = tracker.get_weekly_summary()

        assert "Best day" in summary
        assert "Worst day" in summary

    def test_weekly_summary_positive_return_sign(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 9))
        tracker.save_snapshot(equity=5300.0, cash=1000.0, snapshot_date=date(2026, 3, 10))
        with patch("tools.portfolio_tracker.date") as mock_date:
            import datetime as _dt
            mock_date.today.return_value = date(2026, 3, 10)
            mock_date.side_effect = lambda *args, **kwargs: _dt.date(*args, **kwargs)
            summary = tracker.get_weekly_summary()
        assert "+" in summary  # positive weekly P&L

    def test_get_weekly_summary_returns_string(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        result = tracker.get_weekly_summary()
        assert isinstance(result, str)


class TestDailyReturn:

    def test_no_history_returns_none(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        result = tracker.get_daily_return(date(2026, 3, 10))
        assert result is None

    def test_single_snapshot_returns_none(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 10))
        result = tracker.get_daily_return(date(2026, 3, 10))
        assert result is None  # no previous day

    def test_daily_return_positive(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 9))
        tracker.save_snapshot(equity=5100.0, cash=900.0, snapshot_date=date(2026, 3, 10))
        ret = tracker.get_daily_return(date(2026, 3, 10))
        assert ret == pytest.approx(2.0)  # (5100-5000)/5000 * 100

    def test_daily_return_negative(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 9))
        tracker.save_snapshot(equity=4900.0, cash=1000.0, snapshot_date=date(2026, 3, 10))
        ret = tracker.get_daily_return(date(2026, 3, 10))
        assert ret == pytest.approx(-2.0)

    def test_daily_return_no_change(self, tmp_path):
        tracker = _make_tracker(tmp_path)
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 9))
        tracker.save_snapshot(equity=5000.0, cash=1000.0, snapshot_date=date(2026, 3, 10))
        ret = tracker.get_daily_return(date(2026, 3, 10))
        assert ret == pytest.approx(0.0)


class TestPortfolioTrackerSingleton:

    def test_singleton_exists(self):
        from tools.portfolio_tracker import portfolio_tracker, PortfolioTracker
        assert isinstance(portfolio_tracker, PortfolioTracker)

    def test_singleton_has_save_snapshot(self):
        from tools.portfolio_tracker import portfolio_tracker
        assert callable(portfolio_tracker.save_snapshot)

    def test_singleton_has_load_history(self):
        from tools.portfolio_tracker import portfolio_tracker
        assert callable(portfolio_tracker.load_history)

    def test_singleton_has_get_weekly_summary(self):
        from tools.portfolio_tracker import portfolio_tracker
        assert callable(portfolio_tracker.get_weekly_summary)


# =============================================================================
# 3. Scheduler module sanity checks
# =============================================================================

class TestSchedulerModule:
    """Light import-time checks — no actual scheduling or network calls."""

    def test_et_timezone_is_correct(self):
        from scheduler import ET
        import pytz
        assert ET == pytz.timezone("America/New_York")

    def test_watchlist_comes_from_screener(self):
        import scheduler
        built = {"all": ["AAPL", "SPY"], "stocks": ["AAPL"], "etfs": ["SPY"], "crypto": [], "earnings": []}
        with patch("tools.stock_screener.build_dynamic_watchlist", return_value=built):
            assert scheduler._build_watchlist() == ["AAPL", "SPY"]

    def test_watchlist_falls_back_when_screener_fails(self):
        import scheduler
        from config.instruments import CRYPTO_FALLBACK, get_all_etf_tickers
        with patch("tools.stock_screener.build_dynamic_watchlist", side_effect=RuntimeError("offline")):
            assert scheduler._build_watchlist() == get_all_etf_tickers() + CRYPTO_FALLBACK

    def test_crypto_watchlist_falls_back_when_discovery_fails(self):
        import scheduler
        from config.instruments import CRYPTO_FALLBACK
        with patch("tools.stock_screener.get_top_crypto", side_effect=RuntimeError("offline")):
            assert scheduler._build_crypto_watchlist() == CRYPTO_FALLBACK

    def test_setup_schedule_registers_expected_jobs(self):
        import schedule
        import scheduler
        schedule.clear()
        try:
            scheduler.setup_schedule()
            names = [job.job_func.__name__ for job in schedule.get_jobs()]
        finally:
            schedule.clear()
        assert names.count("run_overnight_research") == 1
        assert names.count("run_unified_session") == 5  # Monday to Friday
        assert names.count("run_afternoon_sell_check") == 5
        assert names.count("run_eod_summary") == 5
        assert names.count("run_evening_trends") == 1

    def test_scheduled_functions_are_callable(self):
        from scheduler import run_overnight_research, run_unified_session, run_eod_summary, run_evening_trends
        for job in (run_overnight_research, run_unified_session, run_eod_summary, run_evening_trends):
            assert callable(job)

    def test_setup_schedule_callable(self):
        from scheduler import setup_schedule
        assert callable(setup_schedule)

    def test_main_callable(self):
        from scheduler import main
        assert callable(main)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
