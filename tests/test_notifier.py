"""
Tests for tools/notifier.py

Covers:
- Channel detection based on env vars
- Message formatting for all four event types
- Unconfigured channels are silently skipped (no error raised)
- Actual HTTP calls are mocked so no real credentials are needed
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Clear all notification env vars before importing the module under test
for _var in (
    "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
    "EMAIL_FROM", "EMAIL_PASSWORD", "EMAIL_TO",
    "PUSHOVER_USER_KEY", "PUSHOVER_API_TOKEN",
):
    os.environ.pop(_var, None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_notifier(**env_overrides):
    """
    Return a fresh Notifier instance with the given env vars set.
    Any vars not in env_overrides are unset.
    """
    from tools.notifier import Notifier

    base = {
        "TELEGRAM_BOT_TOKEN": "",
        "TELEGRAM_CHAT_ID": "",
        "EMAIL_FROM": "",
        "EMAIL_PASSWORD": "",
        "EMAIL_TO": "",
        "PUSHOVER_USER_KEY": "",
        "PUSHOVER_API_TOKEN": "",
    }
    base.update(env_overrides)

    with patch.dict(os.environ, base, clear=False):
        return Notifier()


# ---------------------------------------------------------------------------
# 1. Channel detection tests
# ---------------------------------------------------------------------------

class TestChannelDetection:

    def test_no_channels_configured_by_default(self):
        n = make_notifier()
        assert n.active_channels() == []

    def test_telegram_detected_when_both_vars_set(self):
        n = make_notifier(TELEGRAM_BOT_TOKEN="tok123", TELEGRAM_CHAT_ID="chat456")
        assert n.telegram_configured() is True
        assert "telegram" in n.active_channels()

    def test_telegram_not_detected_when_token_missing(self):
        n = make_notifier(TELEGRAM_CHAT_ID="chat456")
        assert n.telegram_configured() is False

    def test_telegram_not_detected_when_chat_id_missing(self):
        n = make_notifier(TELEGRAM_BOT_TOKEN="tok123")
        assert n.telegram_configured() is False

    def test_email_detected_when_all_three_vars_set(self):
        n = make_notifier(
            EMAIL_FROM="from@gmail.com",
            EMAIL_PASSWORD="apppass",
            EMAIL_TO="to@example.com",
        )
        assert n.email_configured() is True
        assert "email" in n.active_channels()

    def test_email_not_detected_when_password_missing(self):
        n = make_notifier(EMAIL_FROM="from@gmail.com", EMAIL_TO="to@example.com")
        assert n.email_configured() is False

    def test_pushover_detected_when_both_vars_set(self):
        n = make_notifier(PUSHOVER_USER_KEY="ukey", PUSHOVER_API_TOKEN="atoken")
        assert n.pushover_configured() is True
        assert "pushover" in n.active_channels()

    def test_pushover_not_detected_when_api_token_missing(self):
        n = make_notifier(PUSHOVER_USER_KEY="ukey")
        assert n.pushover_configured() is False

    def test_all_three_channels_detected_simultaneously(self):
        n = make_notifier(
            TELEGRAM_BOT_TOKEN="tok",
            TELEGRAM_CHAT_ID="cid",
            EMAIL_FROM="f@g.com",
            EMAIL_PASSWORD="p",
            EMAIL_TO="t@g.com",
            PUSHOVER_USER_KEY="uk",
            PUSHOVER_API_TOKEN="at",
        )
        channels = n.active_channels()
        assert set(channels) == {"telegram", "email", "pushover"}

    def test_active_channels_returns_list(self):
        n = make_notifier()
        assert isinstance(n.active_channels(), list)


# ---------------------------------------------------------------------------
# 2. Message formatting tests (no real HTTP calls)
# ---------------------------------------------------------------------------

class TestMessageFormatting:
    """
    Test that the correct text is assembled without making network calls.
    We capture the body passed to _dispatch by patching it.
    """

    def _capture_dispatch(self, notifier_instance):
        """Patch _dispatch on a notifier and return the call recorder."""
        mock = MagicMock(return_value={})
        notifier_instance._dispatch = mock
        return mock

    def test_send_trade_buy_contains_symbol(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_trade(side="buy", symbol="AAPL", qty=3, price=261.0,
                     portfolio_equity=5000.0, cash_remaining=4217.0)
        _, body = m.call_args[0]
        assert "AAPL" in body

    def test_send_trade_buy_contains_buy_label(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_trade(side="buy", symbol="AAPL", qty=3, price=261.0,
                     portfolio_equity=5000.0)
        _, body = m.call_args[0]
        assert "BUY" in body

    def test_send_trade_buy_contains_price(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_trade(side="buy", symbol="AAPL", qty=3, price=261.0,
                     portfolio_equity=5000.0)
        _, body = m.call_args[0]
        assert "261" in body

    def test_send_trade_buy_contains_cash_remaining(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_trade(side="buy", symbol="AAPL", qty=3, price=261.0,
                     portfolio_equity=5000.0, cash_remaining=4217.0)
        _, body = m.call_args[0]
        assert "4,217" in body or "4217" in body

    def test_send_trade_sell_contains_sell_label(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_trade(side="sell", symbol="AAPL", qty=3, price=270.0,
                     portfolio_equity=5027.0, pnl=27.0, pnl_pct=3.4)
        _, body = m.call_args[0]
        assert "SELL" in body

    def test_send_trade_sell_contains_pnl(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_trade(side="sell", symbol="AAPL", qty=3, price=270.0,
                     portfolio_equity=5027.0, pnl=27.0, pnl_pct=3.4)
        _, body = m.call_args[0]
        assert "27" in body

    def test_send_trade_sell_subject_contains_sell(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_trade(side="sell", symbol="MSFT", qty=2, price=300.0,
                     portfolio_equity=5000.0)
        subject, _ = m.call_args[0]
        assert "SELL" in subject
        assert "MSFT" in subject

    def test_send_risk_alert_contains_halt(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_risk_alert(daily_loss_pct=2.1, daily_loss_limit_pct=2.0)
        _, body = m.call_args[0]
        assert "Halted" in body or "HALT" in body.upper()

    def test_send_risk_alert_contains_percentages(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_risk_alert(daily_loss_pct=2.1, daily_loss_limit_pct=2.0)
        _, body = m.call_args[0]
        assert "2.1" in body
        assert "2.0" in body

    def test_send_session_summary_contains_date(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_session_summary(date="2026-03-10", total_trades=4,
                               buys=3, sells=1, net_pnl=42.5, portfolio_value=5042.5)
        _, body = m.call_args[0]
        assert "2026-03-10" in body

    def test_send_session_summary_contains_trade_count(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_session_summary(date="2026-03-10", total_trades=4,
                               buys=3, sells=1, net_pnl=42.5, portfolio_value=5042.5)
        _, body = m.call_args[0]
        assert "4" in body

    def test_send_session_summary_contains_pnl(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_session_summary(date="2026-03-10", total_trades=4,
                               buys=3, sells=1, net_pnl=42.5, portfolio_value=5042.5)
        _, body = m.call_args[0]
        assert "42" in body

    def test_send_session_summary_uses_today_when_date_omitted(self):
        from datetime import datetime
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_session_summary(total_trades=0, buys=0, sells=0)
        _, body = m.call_args[0]
        today = datetime.now().strftime("%Y-%m-%d")
        assert today in body

    def test_send_price_alert_contains_symbol(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_price_alert(symbol="NVDA", current_price=900.0, signal="buy",
                           reason="RSI < 35")
        _, body = m.call_args[0]
        assert "NVDA" in body

    def test_send_price_alert_contains_signal(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_price_alert(symbol="NVDA", current_price=900.0, signal="sell")
        _, body = m.call_args[0]
        assert "SELL" in body

    def test_send_price_alert_contains_reason(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_price_alert(symbol="NVDA", current_price=900.0, signal="buy",
                           reason="RSI < 35")
        _, body = m.call_args[0]
        assert "RSI" in body

    def test_send_test_message_contains_test_text(self):
        n = make_notifier()
        m = self._capture_dispatch(n)
        n.send_test()
        _, body = m.call_args[0]
        assert "test" in body.lower() or "Test" in body


# ---------------------------------------------------------------------------
# 3. Unconfigured channels silently skipped (no exception raised)
# ---------------------------------------------------------------------------

class TestUnconfiguredChannelsSilent:

    def test_send_trade_no_channels_does_not_raise(self):
        n = make_notifier()  # no channels configured
        result = n.send_trade(side="buy", symbol="AAPL", qty=1, price=100.0,
                              portfolio_equity=5000.0)
        assert result == {}  # empty dict — nothing was attempted

    def test_send_risk_alert_no_channels_does_not_raise(self):
        n = make_notifier()
        result = n.send_risk_alert(daily_loss_pct=2.5, daily_loss_limit_pct=2.0)
        assert result == {}

    def test_send_session_summary_no_channels_does_not_raise(self):
        n = make_notifier()
        result = n.send_session_summary()
        assert result == {}

    def test_send_price_alert_no_channels_does_not_raise(self):
        n = make_notifier()
        result = n.send_price_alert(symbol="TSLA", current_price=200.0, signal="buy")
        assert result == {}

    def test_send_test_no_channels_does_not_raise(self):
        n = make_notifier()
        result = n.send_test()
        assert result == {}


# ---------------------------------------------------------------------------
# 4. Mocked HTTP calls — channels configured, responses mocked
# ---------------------------------------------------------------------------

class TestMockedHTTPCalls:

    def _telegram_notifier(self):
        return make_notifier(TELEGRAM_BOT_TOKEN="tok", TELEGRAM_CHAT_ID="cid")

    def _pushover_notifier(self):
        return make_notifier(PUSHOVER_USER_KEY="uk", PUSHOVER_API_TOKEN="at")

    def test_telegram_success_returns_true(self):
        n = self._telegram_notifier()
        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.return_value = mock_resp
            result = n.send_test()

        assert result.get("telegram") is True

    def test_telegram_http_error_returns_false(self):
        n = self._telegram_notifier()
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.text = "Unauthorized"

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.return_value = mock_resp
            result = n.send_test()

        assert result.get("telegram") is False

    def test_telegram_network_exception_returns_false(self):
        n = self._telegram_notifier()

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.side_effect = ConnectionError("no network")
            result = n.send_test()

        assert result.get("telegram") is False

    def test_pushover_success_returns_true(self):
        n = self._pushover_notifier()
        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.return_value = mock_resp
            result = n.send_test()

        assert result.get("pushover") is True

    def test_pushover_http_error_returns_false(self):
        n = self._pushover_notifier()
        mock_resp = MagicMock()
        mock_resp.status_code = 400
        mock_resp.text = "bad request"

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.return_value = mock_resp
            result = n.send_test()

        assert result.get("pushover") is False

    def test_pushover_network_exception_returns_false(self):
        n = self._pushover_notifier()

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.side_effect = TimeoutError("timeout")
            result = n.send_test()

        assert result.get("pushover") is False

    def test_email_success_returns_true(self):
        n = make_notifier(
            EMAIL_FROM="f@g.com", EMAIL_PASSWORD="p", EMAIL_TO="t@g.com"
        )
        with patch("smtplib.SMTP") as mock_smtp_cls:
            mock_smtp = MagicMock()
            mock_smtp_cls.return_value.__enter__ = lambda s: mock_smtp
            mock_smtp_cls.return_value.__exit__ = MagicMock(return_value=False)
            result = n.send_test()

        assert result.get("email") is True

    def test_email_smtp_exception_returns_false(self):
        n = make_notifier(
            EMAIL_FROM="f@g.com", EMAIL_PASSWORD="p", EMAIL_TO="t@g.com"
        )
        with patch("smtplib.SMTP", side_effect=OSError("SMTP error")):
            result = n.send_test()

        assert result.get("email") is False

    def test_only_configured_channels_appear_in_result(self):
        """If only Telegram is set, result should only have 'telegram' key."""
        n = self._telegram_notifier()
        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.return_value = mock_resp
            result = n.send_test()

        assert set(result.keys()) == {"telegram"}

    def test_send_trade_dispatches_to_configured_channel(self):
        n = self._telegram_notifier()
        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.return_value = mock_resp
            result = n.send_trade(side="buy", symbol="AAPL", qty=2, price=200.0,
                                  portfolio_equity=5000.0)

        assert "telegram" in result
        assert result["telegram"] is True

    def test_send_risk_alert_dispatches_to_configured_channel(self):
        n = self._pushover_notifier()
        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch("tools.notifier._requests") as mock_requests_fn:
            mock_requests_fn.return_value.post.return_value = mock_resp
            result = n.send_risk_alert(daily_loss_pct=2.5, daily_loss_limit_pct=2.0)

        assert result.get("pushover") is True


# ---------------------------------------------------------------------------
# 5. Module-level singleton is a Notifier instance
# ---------------------------------------------------------------------------

class TestModuleSingleton:

    def test_notifier_singleton_exists(self):
        from tools.notifier import notifier
        from tools.notifier import Notifier
        assert isinstance(notifier, Notifier)

    def test_singleton_has_all_send_methods(self):
        from tools.notifier import notifier
        assert callable(notifier.send_trade)
        assert callable(notifier.send_risk_alert)
        assert callable(notifier.send_session_summary)
        assert callable(notifier.send_price_alert)
        assert callable(notifier.send_test)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
