"""Keys and tokens must never reach the log files."""

import io
import logging
from types import SimpleNamespace

import pytest

from tools import notifier
from tools.safe_logging import SafeFormatter

TOKEN = "123456789:AAFakeTokenForTestsOnly_xyz"


@pytest.fixture
def log(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(SafeFormatter("%(name)s %(message)s"))
    logger = logging.getLogger("test_safe_logging")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    yield logger, stream
    logger.removeHandler(handler)


def test_token_in_an_address_is_hidden(log):
    logger, stream = log
    logger.debug('%s "POST /bot%s/sendMessage HTTP/1.1" %s', "https://api.telegram.org:443", TOKEN, 200)
    assert TOKEN not in stream.getvalue()
    assert "/bot[hidden]/sendMessage" in stream.getvalue()


def test_token_in_an_error_is_hidden(log):
    logger, stream = log
    try:
        raise ConnectionError(f"/bot{TOKEN}/sendMessage timed out")
    except ConnectionError:
        logger.exception("failed")
    assert TOKEN not in stream.getvalue() and "timed out" in stream.getvalue()


def test_ordinary_text_is_unchanged(log):
    logger, stream = log
    logger.info("BUY 10 HD @ $332.24")
    assert stream.getvalue() == "test_safe_logging BUY 10 HD @ $332.24\n"


def test_failed_telegram_message_does_not_reveal_the_token(monkeypatch, caplog):
    """main.py has no log setup of its own, so the notifier must hide the token itself."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)

    def post(url, **kwargs):
        raise ConnectionError(f"Max retries exceeded with url: {url}")
    monkeypatch.setattr(notifier, "_requests", lambda: SimpleNamespace(post=post))
    assert notifier._send_telegram(TOKEN, "1", "hello") is False
    assert "Telegram notification failed" in caplog.text and TOKEN not in caplog.text


def test_scheduler_uses_the_safe_formatter():
    with open("scheduler.py", encoding="utf-8") as f:
        source = f.read()
    assert "SafeFormatter(" in source and "logging.Formatter(" not in source
