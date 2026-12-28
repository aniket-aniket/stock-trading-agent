"""
Once-a-day trading scheduler.

Architecture (all times Eastern):
  02:00  Overnight research — deep Python analysis, NO Gemini API cost.
         Historical patterns (5-10yr), fundamentals, technicals, web intel.
         Writes best pick to data/signals.json.
  09:35  Morning trade      — single Gemini API session, one best trade.
  09:50  Post-trade monitor  — quick check (one Gemini call max).
  15:30  Sell check         — sells only, same rules in code (no Gemini).
  15:50  End-of-day         — save snapshot, send summary (no Gemini).
  09:40  Crypto (1x/day)    — single crypto trade (one Gemini call).

Goal: minimize Gemini API spend by doing all heavy research in pure
Python overnight, then executing one high-conviction trade at open.

Usage:
    python scheduler.py
    python scheduler.py --sell-all-on 2027-01-12    # sell everything that day, then stop

Press Ctrl+C to stop.
"""

import argparse
import atexit
import logging
import logging.handlers
import os
import signal
import sys
import time
from datetime import date, datetime
from datetime import time as clock

import pytz
import schedule

# ---------------------------------------------------------------------------
# Ensure project root is importable regardless of cwd
# ---------------------------------------------------------------------------
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---------------------------------------------------------------------------
# Safe stdout/stderr — on Windows, background processes lose their console
# handles when the launching terminal closes.  Broken handles cause print()
# to block or raise, which freezes the scheduler.  Redirect to a log file
# if the handles are broken, so print() always succeeds.
# ---------------------------------------------------------------------------
os.makedirs("logs", exist_ok=True)
os.makedirs("data", exist_ok=True)

# On Windows, hidden-console processes block on print() when the
# console output buffer fills up (nobody reads it).  Redirect stdout
# and stderr to a rotating log file so print() NEVER blocks.
_console_path = os.path.join(_ROOT, "logs", "scheduler_console.log")
try:
    _console_file = open(_console_path, "a", encoding="utf-8")
    sys.stdout = _console_file
    sys.stderr = _console_file
except Exception:
    # If we can't open the file, discard output entirely — never block
    sys.stdout = open(os.devnull, "w")
    sys.stderr = sys.stdout

from tools.safe_logging import SafeFormatter

# The debug log records web addresses, and Telegram puts the bot token in them
_log_formatter = SafeFormatter("%(asctime)s %(levelname)-8s [%(name)s] %(message)s")

# Rotating log: 50 MB per file, keep 5 backups (250 MB max)
_file_handler = logging.handlers.RotatingFileHandler(
    "logs/scheduler.log", maxBytes=50_000_000, backupCount=5, encoding="utf-8"
)
_file_handler.setFormatter(_log_formatter)
_file_handler.setLevel(logging.DEBUG)

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(_log_formatter)
_console_handler.setLevel(logging.INFO)

logging.basicConfig(level=logging.DEBUG, handlers=[_file_handler, _console_handler])
logger = logging.getLogger("scheduler")

# ---------------------------------------------------------------------------
# PID file — lets watchdog detect if scheduler is alive
# ---------------------------------------------------------------------------
_PID_FILE = os.path.join(_ROOT, "scheduler.pid")


def _write_pid():
    """Write current PID to disk so the watchdog can monitor us."""
    with open(_PID_FILE, "w") as f:
        f.write(str(os.getpid()))
    logger.info(f"PID file written: {_PID_FILE} (PID {os.getpid()})")


def _remove_pid():
    """Remove PID file on clean exit."""
    try:
        os.remove(_PID_FILE)
        logger.info("PID file removed (clean shutdown)")
    except OSError:
        pass


# Write PID immediately at module load (before any work)
_write_pid()
atexit.register(_remove_pid)

# Handle SIGTERM/SIGBREAK gracefully so atexit still fires
def _signal_handler(signum, frame):
    logger.info(f"Received signal {signum} — shutting down")
    sys.exit(128 + signum)  # not 0: that means everything was sold and the run is finished

if sys.platform == "win32":
    signal.signal(signal.SIGBREAK, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)

# ---------------------------------------------------------------------------
# Timezone
# ---------------------------------------------------------------------------
ET = pytz.timezone("America/New_York")

# ---------------------------------------------------------------------------
# Watchlist — built dynamically each session via stock screener
# No hardcoded tickers. See tools/stock_screener.py for discovery logic.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Lazy imports — keep startup fast and allow demo mode without API keys
# ---------------------------------------------------------------------------

def _get_notifier():
    from tools.notifier import notifier
    return notifier


def _get_portfolio_tracker():
    from tools.portfolio_tracker import portfolio_tracker
    return portfolio_tracker


def _get_broker():
    from tools.broker import get_portfolio
    return get_portfolio


def _build_watchlist():
    """Build the full watchlist dynamically via stock screener."""
    from tools.stock_screener import build_dynamic_watchlist
    try:
        result = build_dynamic_watchlist(include_earnings=True)
        watchlist = result["all"]
        logger.info(
            f"Dynamic watchlist: {len(watchlist)} symbols "
            f"({len(result['stocks'])} stocks, {len(result['etfs'])} ETFs, "
            f"{len(result['crypto'])} crypto, {len(result['earnings'])} earnings, "
            f"{len(result.get('web_intel', []))} web intel)"
        )
        return watchlist
    except Exception as exc:
        logger.error(f"Watchlist build failed: {exc}")
        # Minimal fallback — just ETFs and crypto from config
        from config.instruments import get_all_etf_tickers, CRYPTO_FALLBACK
        fallback = get_all_etf_tickers() + CRYPTO_FALLBACK
        logger.warning(f"Using fallback watchlist ({len(fallback)} symbols)")
        return fallback


def _build_crypto_watchlist():
    """Build crypto-only watchlist dynamically."""
    from tools.stock_screener import get_top_crypto
    try:
        return get_top_crypto(limit=10)
    except Exception as exc:
        logger.warning(f"Crypto discovery failed: {exc}")
        from config.instruments import CRYPTO_FALLBACK
        return CRYPTO_FALLBACK


def _run_stock_agent(watchlist, starting_equity):
    from agents.stock_trading_agent import run_stock_trading_session
    run_stock_trading_session(watchlist=watchlist, starting_equity=starting_equity)


def _run_crypto_agent(watchlist, starting_equity):
    from agents.crypto_trading_agent import run_crypto_trading_session
    run_crypto_trading_session(watchlist=watchlist, starting_equity=starting_equity)


def _run_portfolio_review(starting_equity):
    from agents.portfolio_manager_agent import run_portfolio_review
    run_portfolio_review(starting_equity=starting_equity)


def _run_unified_agent(watchlist, crypto_watchlist, starting_equity):
    from agents.unified_trading_agent import run_unified_trading_session
    run_unified_trading_session(
        watchlist=watchlist,
        crypto_watchlist=crypto_watchlist,
        starting_equity=starting_equity,
    )


def _get_equity_from_local_state():
    """Get equity from local portfolio state (no broker API call)."""
    try:
        from tools.local_portfolio import load_state
        state = load_state()
        if state.get("last_updated"):
            positions_value = sum(
                p["qty"] * p.get("current_price", p["avg_entry"])
                for p in state.get("positions", {}).values()
            )
            equity = state.get("cash", 0) + positions_value
            if equity > 100:
                return equity
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Market calendar check
# ---------------------------------------------------------------------------

def _is_trading_day_today() -> bool:
    """Return True if today is a US market trading day."""
    from tools.market_calendar import is_trading_day
    from datetime import date
    today_et = datetime.now(ET).date()
    return is_trading_day(today_et)


# ---------------------------------------------------------------------------
# Scheduled job wrappers — every job is wrapped in try/except so a crash
# in one session never takes down the scheduler.
# ---------------------------------------------------------------------------

# Set by --sell-all-on: no new buys from this date, and everything is sold that afternoon
_sell_all_on: date | None = None
_SELL_TIME = clock(15, 30)


def _winding_down() -> bool:
    return _sell_all_on is not None and datetime.now(ET).date() >= _sell_all_on


def run_crypto_session() -> None:
    """DEPRECATED — crypto now handled by unified agent. Kept for schedule compat."""
    logger.info("run_crypto_session called but crypto is now handled by unified agent — skipping")


def run_unified_session() -> None:
    """
    09:35 ET — Unified trading session. ONE Gemini API session for everything.

    Handles stocks, ETFs, crypto, and portfolio review in a single session.
    Multiple trades allowed across all asset classes.
    Portfolio state read from local file (no extra API calls).
    """
    try:
        now_et = datetime.now(ET)
        date_str = now_et.strftime("%Y-%m-%d")
        logger.info("=" * 60)
        logger.info(f"UNIFIED SESSION starting — {now_et.strftime('%Y-%m-%d %H:%M %Z')}")
        logger.info("=" * 60)

        if _winding_down():
            logger.info("Final day: everything is sold this afternoon, so no trading session")
            return

        # Only trade on weekdays when market is open
        is_stock_day = _is_trading_day_today()
        is_weekday = now_et.weekday() < 5  # Mon-Fri = 0-4

        if not is_weekday:
            logger.info(f"Weekend ({date_str}, {now_et.strftime('%A')}) — skipping unified session entirely")
            print(f"\n[Scheduler] Weekend — no trading.\n")
            return

        if not is_stock_day:
            logger.info(f"Market holiday ({date_str}) — skipping unified session")
            print(f"\n[Scheduler] Market holiday — no trading.\n")
            return

        print(f"\n[Scheduler] === UNIFIED SESSION {date_str} ===\n")

        try:
            # Build watchlists
            watchlist = _build_watchlist()
            crypto_watchlist = _build_crypto_watchlist()

            if not watchlist and not crypto_watchlist:
                logger.warning("Both watchlists empty — skipping session")
                return

            # Get equity from local state first (free), fall back to broker
            starting_equity = _get_equity_from_local_state()
            if starting_equity is None:
                get_portfolio = _get_broker()
                portfolio = get_portfolio()
                starting_equity = portfolio.get("equity", 100000.0)

            logger.info(
                f"Starting equity: ${starting_equity:,.2f} | "
                f"Stocks: {len(watchlist)} | Crypto: {len(crypto_watchlist)}"
            )

            # Single unified session (ONE Claude API call)
            _run_unified_agent(watchlist, crypto_watchlist, starting_equity)
            logger.info("Unified session completed successfully")

        except Exception as exc:
            logger.error(f"Unified session error: {exc}", exc_info=True)

    except Exception as exc:
        logger.critical(f"Unhandled error in run_unified_session: {exc}", exc_info=True)


# ── Once-a-day trading ────────────────────────────────────────────────────
# One high-conviction trade per day. All research done overnight in Python.
#   02:00 ET  Overnight research — deep analysis, NO Claude API
#   09:35 ET  Morning trade      — single Claude call, one best trade
#   09:50 ET  Post-trade monitor — quick portfolio check (one Claude call)
# ---------------------------------------------------------------------------


def run_overnight_research() -> None:
    """
    02:00 ET — Deep overnight research. Pure Python, ZERO Claude API cost.

    Runs the analysis agent in deep mode: historical patterns (5-10yr),
    full fundamental analysis on all watchlist stocks, web intelligence,
    insider/options/sector/revision edge signals. Writes the single best
    pick (and backup alternatives) to data/signals.json so the morning
    trading session has everything pre-digested.
    """
    try:
        now_et = datetime.now(ET)
        date_str = now_et.strftime("%Y-%m-%d")
        logger.info("=" * 60)
        logger.info(f"OVERNIGHT RESEARCH starting — {now_et.strftime('%Y-%m-%d %H:%M %Z')}")
        logger.info("=" * 60)

        if _winding_down():
            logger.info("Final day: no more buying, so no research")
            return

        # Research runs every night regardless of trading day — the
        # analysis can still look at futures, crypto, pre-market data.
        # The morning session will skip if market is closed.
        print(f"\n[Scheduler] === OVERNIGHT RESEARCH {date_str} 02:00 ET ===\n")

        try:
            from agents.analysis_agent import run_analysis_cycle
            strategy = run_analysis_cycle()
            summary = strategy.get("summary", {})
            logger.info(
                f"Overnight research complete: "
                f"{summary.get('strong_buys', 0)} strong buys, "
                f"{summary.get('buys', 0)} buys, "
                f"{summary.get('sells', 0)} sells"
            )
            print(
                f"[Scheduler] Research complete: "
                f"{summary.get('strong_buys', 0)} strong buys, "
                f"{summary.get('buys', 0)} buys — "
                f"signals written to data/signals.json"
            )

            # Send detailed morning briefing — keeps user in the loop
            try:
                notifier = _get_notifier()
                get_portfolio = _get_broker()
                portfolio = get_portfolio()
                equity = portfolio.get("equity", 100000.0)
                cash = portfolio.get("cash", 0.0)
                positions = portfolio.get("positions", [])

                top_picks = strategy.get("strong_buys", []) + strategy.get("buys", [])
                macro = strategy.get("macro", {})
                cycle = strategy.get("cycle", {})

                # Research notes: sells, edge signals
                notes_parts = []
                sells = strategy.get("sells", [])
                if sells:
                    notes_parts.append(
                        f"SELL SIGNALS: {', '.join(s['symbol'] for s in sells[:5])}"
                    )
                edge = strategy.get("edge_signals", {})
                sr = edge.get("sector_rotation", {})
                if sr.get("phase") not in ("not_scanned", None):
                    notes_parts.append(
                        f"Sector rotation: {sr.get('phase', '?')} "
                        f"(top: {sr.get('top_sector', '?')}, avoid: {sr.get('avoid_sector', '?')})"
                    )
                hist_count = summary.get("historical_analyzed", 0)
                if hist_count:
                    notes_parts.append(f"Historical patterns analyzed: {hist_count} stocks (5yr)")

                notifier.send_morning_briefing(
                    date=date_str,
                    equity=equity,
                    cash=cash,
                    positions=positions,
                    top_picks=top_picks[:5],
                    macro_regime=macro.get("regime", "unknown"),
                    cycle_zone=cycle.get("zone", "unknown"),
                    research_summary="\n".join(notes_parts) if notes_parts else "",
                )
                logger.info("Morning briefing notification sent")
            except Exception as exc:
                logger.warning(f"Morning briefing notification failed: {exc}")

        except Exception as exc:
            logger.error(f"Overnight research error: {exc}", exc_info=True)

    except Exception as exc:
        logger.critical(f"Unhandled error in run_overnight_research: {exc}", exc_info=True)


def run_morning_trade() -> None:
    """
    09:35 ET — Unified trading session. Delegates to run_unified_session.

    Kept as a wrapper for backward compatibility with existing schedule entries.
    """
    run_unified_session()


def run_post_trade_monitor() -> None:
    """DEPRECATED — portfolio review now handled by unified agent. Kept for compat."""
    logger.info("run_post_trade_monitor called but review is now in unified session — skipping")


def run_afternoon_sell_check() -> None:
    """15:30 ET: apply the sell rules again before the close. Sells only, no Gemini."""
    try:
        from tools.market_calendar import is_market_open
        if _winding_down():
            return  # finish_sell_all handles the final day
        if not is_market_open(datetime.now(ET)):
            logger.info("Market closed, skipping the sell check")
            return
        from agents.sell_check import run_sell_check
        sells = run_sell_check()
        logger.info(f"Afternoon sell check complete: {len(sells)} sells")
    except Exception as exc:
        logger.error(f"Afternoon sell check error: {exc}", exc_info=True)


def finish_sell_all() -> bool:
    """
    On the --sell-all-on date from 15:30 ET, sell everything. True once nothing is held.

    Called every 30 seconds, so a failed or slow sell is tried again. If the computer was
    off that afternoon, it sells as soon as the market is next open.
    """
    now = datetime.now(ET)
    if not _winding_down() or (now.date() == _sell_all_on and now.time() < _SELL_TIME):
        return False
    try:
        from tools.market_calendar import is_market_open
        if is_market_open(now):
            from agents.sell_check import sell_everything
            held = sell_everything()
        else:
            held = [p["symbol"] for p in _get_broker()()["positions"]]
        if held:
            logger.info(f"Final sell-out: still holding {', '.join(held)}")
            return False
        portfolio = _get_broker()()
        logger.info(f"Final sell-out complete: equity ${portfolio['equity']:,.2f}")
        _get_notifier()._dispatch(
            "Everything sold",
            f"Everything sold. The run is finished.\nFinal equity: ${portfolio['equity']:,.2f}",
        )
        return True
    except Exception as exc:
        logger.error(f"Final sell-out error, trying again: {exc}", exc_info=True)
        return False


def run_eod_summary() -> None:
    """
    15:50 ET — End-of-day summary.

    Saves a daily snapshot to portfolio_tracker and sends a summary notification.
    """
    try:
        now_et = datetime.now(ET)
        date_str = now_et.strftime("%Y-%m-%d")
        logger.info(f"EOD SUMMARY — {now_et.strftime('%Y-%m-%d %H:%M %Z')}")

        if not _is_trading_day_today():
            logger.info(f"Market closed today ({date_str}) — skipping EOD summary")
            return

        print(f"\n[Scheduler] === END-OF-DAY SUMMARY {date_str} 15:50 ET ===\n")

        try:
            get_portfolio = _get_broker()
            portfolio = get_portfolio()
            equity = portfolio.get("equity", 0.0)
            cash = portfolio.get("cash", 0.0)
            positions = portfolio.get("positions", [])

            # Persist snapshot
            tracker = _get_portfolio_tracker()
            tracker.save_snapshot(
                equity=equity,
                cash=cash,
                positions=positions,
            )
            logger.info(f"Daily snapshot saved: equity=${equity:,.2f}")

            # Get daily return
            try:
                daily_ret = tracker.get_daily_return()
                daily_ret_str = (
                    f"{'+' if daily_ret >= 0 else ''}{daily_ret:.2f}%"
                    if daily_ret is not None
                    else "N/A (first day)"
                )
            except Exception:
                daily_ret_str = "N/A"

            # Get weekly summary text
            try:
                weekly_summary = tracker.get_weekly_summary()
            except Exception as exc:
                weekly_summary = f"Weekly summary unavailable: {exc}"

            # Build notification
            notifier = _get_notifier()
            subject = f"EOD Summary — {date_str}"
            body = (
                f"\U0001f4ca End-of-Day Summary\n"
                f"Date: {date_str}\n"
                f"Market close: 16:00 ET\n"
                f"Portfolio equity: ${equity:,.2f}\n"
                f"Cash:             ${cash:,.2f}\n"
                f"Open positions:   {len(positions)}\n"
                f"Daily return:     {daily_ret_str}\n"
                f"\n{weekly_summary}"
            )
            notifier._dispatch(subject, body)
            logger.info("EOD summary notification sent")

        except Exception as exc:
            logger.error(f"EOD summary error: {exc}", exc_info=True)

    except Exception as exc:
        logger.critical(f"Unhandled error in run_eod_summary: {exc}", exc_info=True)


def run_evening_trends() -> None:
    """
    18:00 ET — Evening emerging trends scan. Pure Python + local LLM.

    Scans Reddit, GitHub, arXiv, Finviz for the "next big thing" —
    emerging technology themes, breakthrough sectors, novel buzzwords.
    Sends findings via Telegram. ZERO Claude API cost.
    """
    try:
        now_et = datetime.now(ET)
        date_str = now_et.strftime("%Y-%m-%d")
        logger.info("=" * 60)
        logger.info(f"EMERGING TRENDS SCAN — {now_et.strftime('%Y-%m-%d %H:%M %Z')}")
        logger.info("=" * 60)

        print(f"\n[Scheduler] === EMERGING TRENDS SCAN {date_str} 18:00 ET ===\n")

        try:
            from tools.emerging_trends import scan_emerging_trends, format_telegram_report
            result = scan_emerging_trends()

            top_themes = [
                t for t in result.get("themes", [])
                if t["composite_score"] > 0
            ]
            logger.info(
                f"Trends scan complete: {len(top_themes)} active themes, "
                f"{len(result.get('new_buzzwords', []))} new buzzwords, "
                f"{result.get('elapsed_seconds', 0):.0f}s elapsed"
            )

            # Send Telegram notification
            try:
                report = format_telegram_report(result)
                notifier = _get_notifier()
                notifier.send_emerging_trends(report)
                logger.info("Emerging trends notification sent")
            except Exception as exc:
                logger.warning(f"Trends notification failed: {exc}")

        except Exception as exc:
            logger.error(f"Emerging trends scan error: {exc}", exc_info=True)

    except Exception as exc:
        logger.critical(f"Unhandled error in run_evening_trends: {exc}", exc_info=True)


# ---------------------------------------------------------------------------
# Schedule setup
# ---------------------------------------------------------------------------

def setup_schedule() -> None:
    """
    Register daily jobs — unified trading to minimize API cost.

    Schedule (ET):
      02:00  Overnight research  — deep Python analysis, NO Gemini API
      09:35  Unified session     — ONE Gemini session: stocks + crypto + portfolio review
      15:30  Afternoon sell check — sells only, rules in code (no Gemini)
      15:50  End-of-day summary  — snapshot + notification (no Gemini)

    Total Gemini API sessions per day: ~1 (down from 3, originally 15+).
    Portfolio state tracked locally — no API calls to check positions.
    """
    # Clear any previously registered jobs to prevent duplicates
    schedule.clear()

    # Determine UTC offset for ET right now (handles DST automatically)
    now_utc = datetime.now(pytz.utc)
    now_et = now_utc.astimezone(ET)
    utc_offset_hours = now_et.utcoffset().total_seconds() / 3600  # e.g. -5 or -4

    def _et_to_local(et_hh: int, et_mm: int) -> str:
        """
        Convert an ET wall-clock time to a local HH:MM string for schedule.
        If local timezone == ET, returns the same time.

        IMPORTANT: time.daylight is a STATIC flag meaning "this zone supports DST"
        (always 1 for Pacific/Mountain/Central/Eastern). It does NOT indicate whether
        DST is currently active.  We must check time.localtime().tm_isdst instead.
        Previous bug: always used altzone when daylight=1, causing 1-hour offset in
        winter when DST is inactive (trades scheduled 1 hour late Nov-Mar).
        """
        import time as _time
        is_dst_now = bool(_time.localtime().tm_isdst)
        local_utc_offset = -_time.altzone / 3600 if is_dst_now else -_time.timezone / 3600
        delta_hours = local_utc_offset - utc_offset_hours
        local_hh = (et_hh + int(delta_hours)) % 24
        local_mm = (et_mm + int((delta_hours % 1) * 60)) % 60
        return f"{local_hh:02d}:{local_mm:02d}"

    # IMPORTANT: schedule.every().monday returns a mutable Job object.
    # Reusing the same object for multiple .at().do() calls OVERWRITES
    # the previous config.  Create FRESH objects for each schedule slot.
    def _fresh_weekdays():
        return [
            schedule.every().monday,
            schedule.every().tuesday,
            schedule.every().wednesday,
            schedule.every().thursday,
            schedule.every().friday,
        ]

    # ── Overnight research (02:00 ET, every day including weekends) ──
    research_time = _et_to_local(2, 0)
    schedule.every().day.at(research_time).do(run_overnight_research)

    # ── Unified session (09:35 ET, weekdays only — stocks + crypto + review) ──
    trade_time = _et_to_local(9, 35)
    for day in _fresh_weekdays():
        day.at(trade_time).do(run_unified_session)

    # ── Afternoon sell check (15:30 ET, weekdays only, sells only, no Gemini call) ──
    sell_time = _et_to_local(15, 30)
    for day in _fresh_weekdays():
        day.at(sell_time).do(run_afternoon_sell_check)

    # ── EOD summary (15:50 ET, weekdays only — no Gemini call) ──
    eod_time = _et_to_local(15, 50)
    for day in _fresh_weekdays():
        day.at(eod_time).do(run_eod_summary)

    # ── Evening emerging trends scan (18:00 ET, every day — no Gemini call) ──
    trends_time = _et_to_local(18, 0)
    schedule.every().day.at(trends_time).do(run_evening_trends)

    all_jobs = schedule.get_jobs()
    job_funcs = [j.job_func.__name__ if hasattr(j.job_func, '__name__') else str(j.job_func) for j in all_jobs]
    logger.info(f"Registered {len(all_jobs)} jobs: {', '.join(sorted(set(job_funcs)))}")

    logger.info(
        f"Schedule configured (local times — ET offset {utc_offset_hours:+.0f}h from UTC):\n"
        f"  {research_time} local  (02:00 ET) — Overnight research (NO Gemini)\n"
        f"  {trade_time} local  (09:35 ET) — Unified session: stocks+crypto+review (1 Gemini session)\n"
        f"  {sell_time} local  (15:30 ET) — Afternoon sell check (sells only, no Gemini)\n"
        f"  {eod_time} local  (15:50 ET) — EOD summary (no Gemini)\n"
        f"  {trends_time} local  (18:00 ET) — Emerging trends scan + Telegram (no Gemini)\n"
        f"  Portfolio state: local file (no API calls for positions)\n"
        f"  Trading: weekdays only (Mon-Fri), holidays auto-skipped"
    )

    print(
        f"\n[Scheduler] Jobs scheduled (local clock):\n"
        f"  {research_time}  Overnight Research  (02:00 ET) — deep analysis, NO Gemini API\n"
        f"  {trade_time}  Unified Session     (09:35 ET) — stocks+crypto+review, 1 Gemini session\n"
        f"  {sell_time}  Sell Check          (15:30 ET) — sells only, no Gemini\n"
        f"  {eod_time}  EOD Summary         (15:50 ET) — snapshot + notification\n"
        f"  {trends_time}  Emerging Trends     (18:00 ET) — next big thing scan + Telegram\n"
        f"  Total registered jobs: {len(all_jobs)}\n"
        f"  Gemini API sessions/day: ~1 (down from 3, originally 15+)\n"
        f"  Portfolio: local state file (zero API calls for positions)\n"
    )


# ---------------------------------------------------------------------------
# Next-run helper — printed periodically so the user sees what's coming
# ---------------------------------------------------------------------------

def _print_next_job() -> None:
    """Print the next scheduled job time to the console."""
    next_run = schedule.next_run()
    if next_run:
        now = datetime.now()
        delta = next_run - now
        hours, remainder = divmod(int(delta.total_seconds()), 3600)
        minutes = remainder // 60
        print(
            f"[Scheduler] Next job at {next_run.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(in {hours}h {minutes}m) | {datetime.now().strftime('%H:%M:%S')} now"
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """
    Start the weekly trading scheduler.

    Sends a startup notification, registers all jobs, then enters an
    infinite loop that runs pending jobs and sleeps for 30 seconds between
    polls.  Press Ctrl+C to exit cleanly.
    """
    global _sell_all_on
    parser = argparse.ArgumentParser(description="Daily trading scheduler")
    parser.add_argument("--sell-all-on", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="sell everything on this date (15:30 ET), then stop")
    _sell_all_on = parser.parse_args(argv).sell_all_on

    logger.info("=" * 60)
    logger.info("Stock Trading Agent — Unified Scheduler starting up")
    logger.info(f"Python: {sys.version.split()[0]} | PID: {os.getpid()}")
    logger.info(f"Mode: unified session (stocks+crypto+review), 1 Gemini session/day")
    logger.info("=" * 60)

    print("\n" + "=" * 60)
    print("  Stock Trading Agent — Unified Scheduler")
    print(f"  Mode    : unified (stocks+crypto+review in 1 session)")
    print(f"  Research: overnight (02:00 ET, no Gemini API)")
    print(f"  Trade   : unified (09:35 ET, 1 Gemini session)")
    print(f"  Portfolio: local state (no API calls for positions)")
    print(f"  Started : {datetime.now(ET).strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("  Press Ctrl+C to stop")
    print("=" * 60 + "\n")

    # Startup notification
    try:
        notifier = _get_notifier()
        channels = notifier.active_channels()
        channel_str = ", ".join(channels) if channels else "none configured"
        subject = "Trading Scheduler Started (Unified)"
        body = (
            f"Unified Trading Scheduler Started\n"
            f"Time: {datetime.now(ET).strftime('%Y-%m-%d %H:%M %Z')}\n"
            f"Schedule:\n"
            f"  02:00 ET — Overnight research (NO Gemini API)\n"
            f"  09:35 ET — Unified session: stocks+crypto+review (1 Gemini session)\n"
            f"  15:30 ET — Sell check (sells only)\n"
            f"  15:50 ET — EOD summary (no Gemini)\n"
            f"Gemini API sessions/day: ~1 (down from 3, originally 15+)\n"
            f"Portfolio state: local file (zero API calls for positions)\n"
            f"Multiple trades: allowed per session\n"
            f"Notification channels: {channel_str}\n"
            + (f"Everything will be sold on {_sell_all_on}, then the scheduler stops."
               if _sell_all_on else "The scheduler will run until Ctrl+C is pressed.")
        )
        notifier._dispatch(subject, body)
        logger.info(f"Startup notification dispatched — channels: {channel_str}")
    except Exception as exc:
        logger.warning(f"Startup notification failed: {exc}")

    # Register jobs
    setup_schedule()

    # Show what's today
    today_et = datetime.now(ET)
    from tools.market_calendar import is_trading_day
    trading_today = is_trading_day(today_et.date())
    print(
        f"[Scheduler] Today is {today_et.strftime('%A %Y-%m-%d')} — "
        f"{'TRADING DAY' if trading_today else 'market CLOSED (weekend/holiday)'}"
    )

    # Print initial next-run
    _print_next_job()

    # No more continuous analysis thread — research runs at 02:00 ET as a scheduled job.
    # This eliminates unnecessary CPU/network usage and keeps the architecture simple.
    logger.info("Analysis runs at 02:00 ET daily (scheduled job, not background thread)")
    print("[Scheduler] Analysis runs at 02:00 ET daily (scheduled, not continuous)\n")

    # Main loop
    heartbeat_counter = 0
    logger.info("Main loop starting — schedule.run_pending() every 30s")
    next_run = schedule.next_run()
    logger.info(f"Next scheduled job: {next_run}")
    try:
        while True:
            try:
                schedule.run_pending()
            except Exception as exc:
                logger.error(f"schedule.run_pending() error: {exc}", exc_info=True)
            if finish_sell_all():
                break
            time.sleep(30)
            heartbeat_counter += 1

            # Log heartbeat every 5 minutes (10 × 30 s)
            if heartbeat_counter % 10 == 0:
                next_run = schedule.next_run()
                logger.info(
                    f"Heartbeat #{heartbeat_counter} — "
                    f"next job: {next_run.strftime('%Y-%m-%d %H:%M') if next_run else 'none'}"
                )
                _print_next_job()

    except KeyboardInterrupt:
        logger.info("Scheduler stopped by user (Ctrl+C)")
        print("\n[Scheduler] Stopped. Goodbye.\n")

        # Shutdown notification
        try:
            notifier = _get_notifier()
            notifier._dispatch(
                "Trading Scheduler Stopped",
                f"\u23f9\ufe0f Weekly Scheduler stopped by user.\n"
                f"Time: {datetime.now(ET).strftime('%Y-%m-%d %H:%M %Z')}",
            )
        except Exception:
            pass

    except Exception as exc:
        logger.critical(f"Scheduler crashed: {exc}", exc_info=True)
        print(f"\n[Scheduler] FATAL ERROR: {exc}\nCheck logs/scheduler.log\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
