"""Checks that conftest.py keeps tests away from real accounts, messages and files."""

import os
import socket

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_mock_broker_and_no_credentials():
    from config import settings
    from tools import broker
    from tools.notifier import notifier
    assert broker.is_mock_mode()
    assert isinstance(broker.get_broker(), broker.MockBroker)
    assert notifier.active_channels() == []
    assert not settings.GEMINI_API_KEY


def test_state_files_are_temporary(_isolated_files):
    import scheduler
    from tools import local_portfolio, risk_manager
    from tools.portfolio_tracker import portfolio_tracker
    for path in (local_portfolio._STATE_FILE, risk_manager._HWM_PATH,
                 portfolio_tracker._history_file, scheduler._PID_FILE):
        assert str(path).startswith(str(_isolated_files)), path


@pytest.mark.parametrize("name", ["data/portfolio_state.json", "logs/scheduler.log",
                                  "scheduler.pid", ".env"])
def test_writing_real_files_is_blocked(name, isolation_violations):
    with pytest.raises(PermissionError):
        open(os.path.join(ROOT, name), "a")
    assert len(isolation_violations) == 1
    isolation_violations.clear()


def test_replacing_real_file_is_blocked(tmp_path, isolation_violations):
    source = tmp_path / "x.json"
    source.write_text("{}")
    with pytest.raises(PermissionError):
        os.replace(source, os.path.join(ROOT, "data", "portfolio_state.json"))
    isolation_violations.clear()


@pytest.mark.parametrize("host", ["paper-api.alpaca.markets", "api.alpaca.markets",
                                  "api.telegram.org", "api.pushover.net", "smtp.gmail.com"])
def test_real_services_are_blocked(host, isolation_violations):
    with pytest.raises(ConnectionError):
        socket.create_connection((host, 443), timeout=1)
    assert len(isolation_violations) == 1
    isolation_violations.clear()
