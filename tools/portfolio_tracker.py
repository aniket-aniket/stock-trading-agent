"""
Daily portfolio snapshot tracker for the stock trading agent.

Persists daily P&L snapshots to data/portfolio_history.json and exposes
helpers for computing weekly performance metrics and generating formatted
summary strings for notifications.

Usage:
    from tools.portfolio_tracker import portfolio_tracker

    # Save today's end-of-day snapshot
    portfolio_tracker.save_snapshot(equity=5_123.45, cash=1_200.00, positions=[...])

    # Get a formatted weekly summary
    print(portfolio_tracker.get_weekly_summary())
"""

import json
import logging
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Storage path
# ---------------------------------------------------------------------------

_DATA_DIR = Path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
_HISTORY_FILE = _DATA_DIR / "portfolio_history.json"


# ---------------------------------------------------------------------------
# PortfolioTracker class
# ---------------------------------------------------------------------------

class PortfolioTracker:
    """
    Tracks daily portfolio snapshots and computes performance statistics.

    All public methods are exception-safe — they log errors rather than
    raising, so a tracker failure never crashes the scheduler.
    """

    def __init__(self, history_file: Optional[Path] = None):
        self._history_file = Path(history_file) if history_file else _HISTORY_FILE
        self._ensure_data_dir()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_data_dir(self) -> None:
        """Create the data directory if it does not exist."""
        try:
            self._history_file.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.error(f"Cannot create data directory: {exc}")

    def _load_history(self) -> List[Dict[str, Any]]:
        """Load history from disk; return empty list on any error."""
        try:
            if not self._history_file.exists():
                return []
            with open(self._history_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                return data
            logger.warning("portfolio_history.json is not a list — resetting")
            return []
        except Exception as exc:
            logger.error(f"Failed to load portfolio history: {exc}")
            return []

    def _save_history(self, history: List[Dict[str, Any]]) -> bool:
        """Persist *history* to disk. Returns True on success."""
        try:
            self._ensure_data_dir()
            with open(self._history_file, "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2, default=str)
            return True
        except Exception as exc:
            logger.error(f"Failed to save portfolio history: {exc}")
            return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_snapshot(
        self,
        equity: float,
        cash: float,
        positions: Optional[List[Dict]] = None,
        snapshot_date: Optional[date] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Append a daily portfolio snapshot to the history file.

        Parameters
        ----------
        equity : float
            Total portfolio value (cash + market value of positions).
        cash : float
            Uninvested cash balance.
        positions : list of dict, optional
            Open positions as returned by ``get_portfolio()``.
        snapshot_date : date, optional
            The trading date for this snapshot.  Defaults to today.
        extra : dict, optional
            Any additional key-value pairs to store in the snapshot.

        Returns
        -------
        bool
            True if the snapshot was saved successfully.
        """
        try:
            today_str = (snapshot_date or date.today()).isoformat()
            history = self._load_history()

            # Overwrite existing snapshot for the same date (idempotent)
            history = [s for s in history if s.get("date") != today_str]

            snapshot: Dict[str, Any] = {
                "date": today_str,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "equity": round(float(equity), 4),
                "cash": round(float(cash), 4),
                "positions": positions or [],
            }
            if extra:
                snapshot.update(extra)

            history.append(snapshot)

            # Keep the list in chronological order
            history.sort(key=lambda s: s.get("date", ""))

            ok = self._save_history(history)
            if ok:
                logger.info(f"Portfolio snapshot saved for {today_str}: equity=${equity:,.2f}")
            return ok

        except Exception as exc:
            logger.error(f"save_snapshot error: {exc}")
            return False

    def load_history(self) -> List[Dict[str, Any]]:
        """
        Return all saved snapshots in chronological order.

        Returns
        -------
        list of dict
            Each dict has at minimum: ``date``, ``equity``, ``cash``.
        """
        return self._load_history()

    def get_current_week_snapshots(self) -> List[Dict[str, Any]]:
        """
        Return only snapshots from the current ISO calendar week (Mon–Fri).
        """
        today = date.today()
        # Monday of the current week
        week_start = today - __import__("datetime").timedelta(days=today.weekday())
        week_start_str = week_start.isoformat()

        return [
            s for s in self._load_history()
            if s.get("date", "") >= week_start_str
        ]

    def get_weekly_summary(self) -> str:
        """
        Build a human-readable weekly performance summary.

        Returns a multi-line string suitable for a Telegram / email / Pushover
        notification.  If there is insufficient data (fewer than 2 snapshots),
        a graceful message is returned instead.

        Returns
        -------
        str
            Formatted performance text.
        """
        try:
            week_snaps = self.get_current_week_snapshots()

            if not week_snaps:
                return "No trading data available for this week yet."

            if len(week_snaps) == 1:
                s = week_snaps[0]
                return (
                    f"Weekly Summary ({s['date']})\n"
                    f"Portfolio: ${s['equity']:,.2f}\n"
                    f"Cash: ${s['cash']:,.2f}\n"
                    "(Only one day of data so far this week.)"
                )

            first = week_snaps[0]
            last = week_snaps[-1]

            start_equity = first["equity"]
            end_equity = last["equity"]

            # Weekly return
            weekly_pnl = end_equity - start_equity
            weekly_pnl_pct = (weekly_pnl / start_equity * 100) if start_equity else 0.0
            weekly_sign = "+" if weekly_pnl >= 0 else ""

            # Daily returns
            daily_returns = []
            for i in range(1, len(week_snaps)):
                prev = week_snaps[i - 1]["equity"]
                curr = week_snaps[i]["equity"]
                day_pnl = curr - prev
                day_pct = (day_pnl / prev * 100) if prev else 0.0
                daily_returns.append({
                    "date": week_snaps[i]["date"],
                    "pnl": day_pnl,
                    "pct": day_pct,
                })

            best_day = max(daily_returns, key=lambda d: d["pct"])
            worst_day = min(daily_returns, key=lambda d: d["pct"])

            lines = [
                "Weekly Portfolio Summary",
                f"Period: {first['date']} \u2192 {last['date']}",
                f"Start equity:  ${start_equity:,.2f}",
                f"End equity:    ${end_equity:,.2f}",
                f"Weekly P&L:    {weekly_sign}${weekly_pnl:,.2f} ({weekly_sign}{weekly_pnl_pct:.2f}%)",
                "",
                f"Best day:  {best_day['date']}  {'+' if best_day['pct'] >= 0 else ''}{best_day['pct']:.2f}%",
                f"Worst day: {worst_day['date']}  {'+' if worst_day['pct'] >= 0 else ''}{worst_day['pct']:.2f}%",
                "",
                f"Cash on hand: ${last['cash']:,.2f}",
                f"Open positions: {len(last.get('positions', []))}",
            ]

            return "\n".join(lines)

        except Exception as exc:
            logger.error(f"get_weekly_summary error: {exc}")
            return f"Weekly summary unavailable: {exc}"

    def get_daily_return(self, target_date: Optional[date] = None) -> Optional[float]:
        """
        Return the daily return % for *target_date* vs. the previous snapshot.

        Returns None if there is no previous snapshot to compare against.
        """
        try:
            today_str = (target_date or date.today()).isoformat()
            history = self._load_history()

            dated = {s["date"]: s for s in history}
            if today_str not in dated:
                return None

            today_snap = dated[today_str]
            # Find closest snapshot strictly before today
            earlier = [s for s in history if s["date"] < today_str]
            if not earlier:
                return None

            prev_snap = earlier[-1]
            prev_equity = prev_snap["equity"]
            if not prev_equity:
                return None

            return (today_snap["equity"] - prev_equity) / prev_equity * 100

        except Exception as exc:
            logger.error(f"get_daily_return error: {exc}")
            return None


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

portfolio_tracker = PortfolioTracker()
