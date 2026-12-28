"""
Unified notification system for the stock trading agent.

Supports three channels — all are optional. The notifier auto-detects which
channels are configured (via env vars) and sends to every active one.

Channels
--------
- Telegram Bot  : free, recommended. Get a token from @BotFather.
- Email (Gmail) : uses SMTP with an App Password.
- Pushover      : push-notification app ($5 one-time purchase on pushover.net).

Design contract
---------------
- NEVER raise an exception. All failures are caught, logged, and silently skipped.
- Every public send_* method returns a dict: {channel: bool, ...} so callers
  can see which channels succeeded.
"""

import logging
import smtplib
import os
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

from tools.safe_logging import hide_secrets

# ---------------------------------------------------------------------------
# Scheduler PID — stamped on every outgoing message so the user can verify
# which scheduler instance sent it.  Read from scheduler.pid at call time
# (not import time) so it always reflects the current running process.
# ---------------------------------------------------------------------------
_PID_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scheduler.pid")


def _get_scheduler_pid() -> str:
    """Read the current scheduler PID from disk. Returns 'unknown' on failure."""
    try:
        with open(_PID_FILE, "r") as f:
            return f.read().strip()
    except Exception:
        return "unknown"

# Ensure .env is loaded before reading credentials — the Notifier singleton
# is constructed at module level, so load_dotenv() must happen before that.
load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy import of requests so the module can be imported even when 'requests'
# is not installed (tests can still patch the channels individually).
# ---------------------------------------------------------------------------

def _requests():
    import requests as _r
    return _r


# ---------------------------------------------------------------------------
# Individual channel helpers
# ---------------------------------------------------------------------------

def _send_telegram(token: str, chat_id: str, text: str) -> bool:
    """POST a message to the Telegram Bot API. Returns True on success."""
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        resp = _requests().post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        if resp.status_code == 200:
            logger.info("Telegram notification sent")
            return True
        logger.warning(f"Telegram returned HTTP {resp.status_code}: {resp.text[:200]}")
        return False
    except Exception as exc:
        logger.warning(hide_secrets(f"Telegram notification failed: {exc}"))  # the address holds the token
        return False


def _send_email(from_addr: str, password: str, to_addr: str,
                subject: str, body: str) -> bool:
    """Send an email via Gmail SMTP (TLS on port 587). Returns True on success."""
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = from_addr
        msg["To"] = to_addr
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(from_addr, password)
            smtp.sendmail(from_addr, to_addr, msg.as_string())

        logger.info("Email notification sent")
        return True
    except Exception as exc:
        logger.warning(f"Email notification failed: {exc}")
        return False


def _send_pushover(user_key: str, api_token: str, title: str, message: str) -> bool:
    """POST a message to the Pushover API. Returns True on success."""
    try:
        resp = _requests().post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": api_token,
                "user": user_key,
                "title": title,
                "message": message,
            },
            timeout=10,
        )
        if resp.status_code == 200:
            logger.info("Pushover notification sent")
            return True
        logger.warning(f"Pushover returned HTTP {resp.status_code}: {resp.text[:200]}")
        return False
    except Exception as exc:
        logger.warning(f"Pushover notification failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Notifier class
# ---------------------------------------------------------------------------

class Notifier:
    """
    Unified multi-channel notifier.

    Reads configuration from environment variables at construction time.
    Call any of the send_* methods to dispatch to all configured channels.
    """

    def __init__(self):
        # Telegram
        self.telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

        # Email
        self.email_from = os.getenv("EMAIL_FROM", "").strip()
        self.email_password = os.getenv("EMAIL_PASSWORD", "").strip()
        self.email_to = os.getenv("EMAIL_TO", "").strip()

        # Pushover
        self.pushover_user_key = os.getenv("PUSHOVER_USER_KEY", "").strip()
        self.pushover_api_token = os.getenv("PUSHOVER_API_TOKEN", "").strip()

    # ------------------------------------------------------------------
    # Channel detection
    # ------------------------------------------------------------------

    def telegram_configured(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)

    def email_configured(self) -> bool:
        return bool(self.email_from and self.email_password and self.email_to)

    def pushover_configured(self) -> bool:
        return bool(self.pushover_user_key and self.pushover_api_token)

    def active_channels(self) -> list:
        """Return list of channel names that have credentials configured."""
        channels = []
        if self.telegram_configured():
            channels.append("telegram")
        if self.email_configured():
            channels.append("email")
        if self.pushover_configured():
            channels.append("pushover")
        return channels

    # ------------------------------------------------------------------
    # Internal dispatcher
    # ------------------------------------------------------------------

    def _dispatch(self, subject: str, body: str) -> dict:
        """
        Send *body* to all configured channels.

        Parameters
        ----------
        subject : str
            Short title/subject line used by email and Pushover.
        body : str
            Full message text (plain text, may contain emoji).

        Returns
        -------
        dict
            {channel_name: True/False} for every channel that was attempted.
            Channels that are not configured are not present in the result.
        """
        # Stamp every outgoing message with the scheduler PID
        pid = _get_scheduler_pid()
        pid_tag = f"\n\n🔖 Scheduler PID: {pid}"
        body = body + pid_tag

        results = {}

        if self.telegram_configured():
            results["telegram"] = _send_telegram(
                self.telegram_token, self.telegram_chat_id, body
            )

        if self.email_configured():
            results["email"] = _send_email(
                self.email_from, self.email_password, self.email_to,
                subject, body
            )

        if self.pushover_configured():
            results["pushover"] = _send_pushover(
                self.pushover_user_key, self.pushover_api_token, subject, body
            )

        if not results:
            logger.debug("No notification channels configured — skipping notification")

        return results

    # ------------------------------------------------------------------
    # Public send methods
    # ------------------------------------------------------------------

    def send_trade(
        self,
        side: str,           # "buy" | "sell"
        symbol: str,
        qty: float,
        price: float,
        portfolio_equity: float,
        cash_remaining: float = None,
        pnl: float = None,
        pnl_pct: float = None,
    ) -> dict:
        """
        Notify that a trade was executed.

        For BUY orders supply cash_remaining.
        For SELL orders supply pnl and pnl_pct.
        """
        try:
            side_upper = side.upper()
            cost = qty * price

            if side_upper == "BUY":
                icon = "\U0001f7e2"  # green circle
                lines = [
                    f"{icon} BUY EXECUTED",
                    f"Symbol: {symbol}",
                    f"Qty: {qty:g} shares @ ${price:,.2f}",
                    f"Cost: ${cost:,.2f}",
                    f"Portfolio equity: ${portfolio_equity:,.2f}",
                ]
                if cash_remaining is not None:
                    lines.append(f"Cash remaining: ${cash_remaining:,.2f}")
                subject = f"BUY {symbol} x{qty:g} @ ${price:,.2f}"

            else:
                icon = "\U0001f534"  # red circle
                pnl_str = ""
                if pnl is not None:
                    sign = "+" if pnl >= 0 else ""
                    pnl_str = f"{sign}${pnl:,.2f}"
                    if pnl_pct is not None:
                        pnl_str += f" ({sign}{pnl_pct:.1f}%)"

                lines = [
                    f"{icon} SELL EXECUTED",
                    f"Symbol: {symbol}",
                    f"Qty: {qty:g} shares @ ${price:,.2f}",
                    f"Proceeds: ${cost:,.2f}",
                ]
                if pnl_str:
                    lines.append(f"P&L: {pnl_str}")
                lines.append(f"Portfolio equity: ${portfolio_equity:,.2f}")
                subject = f"SELL {symbol} x{qty:g} @ ${price:,.2f}"

            body = "\n".join(lines)
            return self._dispatch(subject, body)

        except Exception as exc:
            logger.error(f"send_trade formatting error: {exc}")
            return {}

    def send_risk_alert(
        self,
        daily_loss_pct: float,
        daily_loss_limit_pct: float,
    ) -> dict:
        """Notify that the daily loss limit has been breached and trading is halted."""
        try:
            subject = "RISK ALERT — Trading Halted"
            body = (
                "\u26a0\ufe0f RISK ALERT \u2014 Trading Halted\n"
                f"Daily loss: {daily_loss_pct:.1f}% (limit: {daily_loss_limit_pct:.1f}%)\n"
                "All orders cancelled."
            )
            return self._dispatch(subject, body)
        except Exception as exc:
            logger.error(f"send_risk_alert formatting error: {exc}")
            return {}

    def send_session_summary(
        self,
        date: str = None,
        total_trades: int = 0,
        buys: int = 0,
        sells: int = 0,
        net_pnl: float = 0.0,
        portfolio_value: float = 0.0,
    ) -> dict:
        """Notify at the end of a trading session with a summary."""
        try:
            if date is None:
                date = datetime.now().strftime("%Y-%m-%d")

            sign = "+" if net_pnl >= 0 else ""
            subject = f"Trading Session Complete — {date}"
            body = (
                "\U0001f4ca Trading Session Complete\n"
                f"Date: {date}\n"
                f"Trades: {total_trades} ({buys} buys, {sells} sells)\n"
                f"Net P&L: {sign}${net_pnl:,.2f}\n"
                f"Portfolio: ${portfolio_value:,.2f}"
            )
            return self._dispatch(subject, body)
        except Exception as exc:
            logger.error(f"send_session_summary formatting error: {exc}")
            return {}

    def send_price_alert(
        self,
        symbol: str,
        current_price: float,
        signal: str,          # "buy" | "sell"
        reason: str = "",
    ) -> dict:
        """Notify when a stock hits a buy/sell signal threshold."""
        try:
            signal_upper = signal.upper()
            icon = "\U0001f514"  # bell
            subject = f"Price Alert: {symbol} — {signal_upper} signal"
            body_parts = [
                f"{icon} Price Alert: {symbol}",
                f"Signal: {signal_upper}",
                f"Price: ${current_price:,.2f}",
            ]
            if reason:
                body_parts.append(f"Reason: {reason}")
            body = "\n".join(body_parts)
            return self._dispatch(subject, body)
        except Exception as exc:
            logger.error(f"send_price_alert formatting error: {exc}")
            return {}

    def send_morning_briefing(
        self,
        date: str,
        equity: float,
        cash: float,
        positions: list,
        top_picks: list,
        macro_regime: str = "unknown",
        cycle_zone: str = "unknown",
        research_summary: str = "",
    ) -> dict:
        """
        Send pre-market briefing with today's trade plan.

        Sent after overnight research completes (~02:00 ET) and again
        right before morning trade (~09:30 ET) so the user knows
        exactly what the agent plans to do.
        """
        try:
            # Format positions
            pos_lines = []
            for p in positions[:10]:
                sym = p.get("symbol", "?")
                pnl_pct = p.get("unrealized_pnl_pct", 0) * 100
                sign = "+" if pnl_pct >= 0 else ""
                pos_lines.append(f"  {sym}: {sign}{pnl_pct:.1f}%")
            pos_str = "\n".join(pos_lines) if pos_lines else "  (none)"

            # Format top picks
            pick_lines = []
            for i, pick in enumerate(top_picks[:5], 1):
                sym = pick.get("symbol", "?")
                conv = pick.get("conviction", 0)
                action = pick.get("action", "?")
                grade = pick.get("health_grade", "?")
                reasons = pick.get("reasons") or [""]
                reason = reasons[0][:80] if reasons else ""
                pick_lines.append(
                    f"  {i}. {sym} — {action.upper()} conv={conv:.2f} grade={grade}\n     {reason}"
                )
            picks_str = "\n".join(pick_lines) if pick_lines else "  No strong signals today — may hold cash"

            subject = f"Morning Plan — {date}"
            body = (
                f"Morning Trading Plan — {date}\n"
                f"{'=' * 40}\n"
                f"\n"
                f"PORTFOLIO STATUS:\n"
                f"  Equity: ${equity:,.2f}\n"
                f"  Cash:   ${cash:,.2f}\n"
                f"  Positions: {len(positions)}\n"
                f"\n"
                f"CURRENT POSITIONS:\n"
                f"{pos_str}\n"
                f"\n"
                f"MARKET CONTEXT:\n"
                f"  Regime: {macro_regime}\n"
                f"  Cycle: {cycle_zone}\n"
                f"\n"
                f"TODAY'S TRADE PLAN (top picks from overnight research):\n"
                f"{picks_str}\n"
                f"\n"
                f"The agent will execute ONE trade at 09:35 ET.\n"
                f"You'll get a notification when the trade is placed."
            )
            if research_summary:
                body += f"\n\nRESEARCH NOTES:\n{research_summary}"

            return self._dispatch(subject, body)
        except Exception as exc:
            logger.error(f"send_morning_briefing formatting error: {exc}")
            return {}

    def send_emerging_trends(self, report: str) -> dict:
        """
        Send evening emerging trends report via all configured channels.
        Called after the daily emerging trends scan completes.
        """
        try:
            date = datetime.now().strftime("%Y-%m-%d")
            subject = f"Emerging Trends — {date}"
            return self._dispatch(subject, report)
        except Exception as exc:
            logger.error(f"send_emerging_trends error: {exc}")
            return {}

    def send_test(self) -> dict:
        """Send a test message to all configured channels."""
        try:
            subject = "Trading Agent — Notification Test"
            body = (
                "\u2705 Notification test from your stock trading agent.\n"
                f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                "If you see this, your notification channel is working!"
            )
            return self._dispatch(subject, body)
        except Exception as exc:
            logger.error(f"send_test formatting error: {exc}")
            return {}


# ---------------------------------------------------------------------------
# Module-level singleton — import and use directly:
#   from tools.notifier import notifier
#   notifier.send_trade(...)
# ---------------------------------------------------------------------------

notifier = Notifier()
