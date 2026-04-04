"""Always-on Macro Analyst agent — monitors macro conditions every 30 minutes,
saves a brief to data/macro_brief.json, and sets alert flags on critical events."""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

# Fix Windows console encoding for emoji/unicode output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from tools.macro_data import (
    get_macro_snapshot,
    get_fear_greed_index,
    get_futures_snapshot,
    get_world_news,
)

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/trading.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# Equity futures keys used for alert checks
_EQUITY_FUTURES = ["sp500_futures", "nasdaq_futures", "dow_futures", "russell2000_futures"]


class MacroAnalyst:
    BRIEF_PATH = "data/macro_brief.json"
    CHECK_INTERVAL = 1800  # 30 minutes in seconds

    def run_check(self) -> dict:
        """Fetch all macro data, evaluate alert conditions, and persist a brief."""
        logger.info("MacroAnalyst — running check")

        macro = get_macro_snapshot()
        fear_greed = get_fear_greed_index()
        futures = get_futures_snapshot()
        news = get_world_news()

        # ── Alert evaluation ──────────────────────────────────────────────
        alerts = {
            "vix_alert": False,
            "crash_alert": False,
            "extreme_fear_alert": False,
            "futures_alert": False,
        }
        alert_reasons: list[str] = []

        # VIX > 30
        vix = macro.get("vix")
        if vix is not None and vix > 30:
            alerts["vix_alert"] = True
            alert_reasons.append(f"VIX at {vix} (>30 threshold)")

        # S&P 500 daily change < -2%
        sp500_change = macro.get("sp500_daily_change_pct")
        if sp500_change is not None and sp500_change < -2:
            alerts["crash_alert"] = True
            alert_reasons.append(f"S&P 500 daily change {sp500_change}% (<-2% threshold)")

        # Fear/greed score < 20
        fg_score = fear_greed.get("score")
        if fg_score is not None and fg_score < 20:
            alerts["extreme_fear_alert"] = True
            alert_reasons.append(f"Fear/Greed score {fg_score} (<20 Extreme Fear)")

        # Equity futures sentiment bearish AND any equity future down > 2%
        eq_sentiment = futures.get("equity_futures_sentiment")
        if eq_sentiment == "bearish":
            for key in _EQUITY_FUTURES:
                entry = futures.get(key, {})
                change = entry.get("daily_change_pct") if isinstance(entry, dict) else None
                if change is not None and change < -2:
                    alerts["futures_alert"] = True
                    alert_reasons.append(
                        f"Bearish equity futures — {key} down {change}% (>2% decline)"
                    )
                    break  # one match is enough

        has_alert = any(alerts.values())
        recommended_action = "emergency_review" if has_alert else "normal"

        # ── Build brief ───────────────────────────────────────────────────
        brief = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "macro_snapshot": macro,
            "fear_greed": fear_greed,
            "futures": futures,
            "world_news": news,
            "alerts": alerts,
            "has_alert": has_alert,
            "alert_reasons": alert_reasons,
            "recommended_action": recommended_action,
        }

        # Persist
        os.makedirs("data", exist_ok=True)
        with open(self.BRIEF_PATH, "w", encoding="utf-8") as f:
            json.dump(brief, f, indent=2, ensure_ascii=False)

        status = "ALERT" if has_alert else "OK"
        logger.info(f"MacroAnalyst — check complete [{status}] reasons={alert_reasons}")
        print(
            f"[MacroAnalyst] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"check complete [{status}]"
        )
        if alert_reasons:
            for reason in alert_reasons:
                print(f"  >> {reason}")

        return brief

    # ── Class-level helpers ────────────────────────────────────────────────

    @classmethod
    def load_brief(cls) -> dict:
        """Read and return the latest macro brief from disk.

        Returns a safe default if the file is missing or corrupt.
        """
        try:
            with open(cls.BRIEF_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
            logger.warning(f"MacroAnalyst.load_brief() — falling back to default: {e}")
            return {
                "timestamp": None,
                "macro_snapshot": {"market_regime": "unknown"},
                "fear_greed": {"score": 50, "label": "Neutral"},
                "futures": {},
                "world_news": [],
                "alerts": {},
                "has_alert": False,
                "alert_reasons": [],
                "recommended_action": "normal",
            }

    @classmethod
    def is_brief_fresh(cls, max_age_minutes: int = 45) -> bool:
        """Return True if the brief timestamp is within *max_age_minutes*."""
        try:
            with open(cls.BRIEF_PATH, "r", encoding="utf-8") as f:
                brief = json.load(f)
            ts = brief.get("timestamp")
            if ts is None:
                return False
            brief_time = datetime.fromisoformat(ts)
            age = datetime.now(timezone.utc) - brief_time
            return age.total_seconds() <= max_age_minutes * 60
        except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
            return False

    # ── Continuous loop ────────────────────────────────────────────────────

    def run_loop(self) -> None:
        """Run macro checks in an infinite loop, catching all exceptions."""
        logger.info("MacroAnalyst — starting continuous loop")
        print("[MacroAnalyst] Starting continuous macro monitoring "
              f"(interval={self.CHECK_INTERVAL}s)")

        while True:
            try:
                self.run_check()
            except Exception as e:
                logger.exception(f"MacroAnalyst — run_check() failed: {e}")
                print(f"[MacroAnalyst] ERROR: {e} — will retry next cycle")

            time.sleep(self.CHECK_INTERVAL)


if __name__ == "__main__":
    MacroAnalyst().run_loop()
