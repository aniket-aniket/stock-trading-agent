"""Risk management — position sizing, stop-loss, daily loss caps, and cycle-aware aggression.

Key concepts:
  - %R Position Sizing (Van Tharp): risk exactly 1% of equity per trade
  - Trailing stops: lock in profits as price rises (high-water mark persisted to disk)
  - Cycle Positioning Score: single 0-100 number driving aggression level
"""

import json
import logging
import os

from config.settings import MAX_POSITION_SIZE, MAX_DAILY_LOSS, PORTFOLIO_BUDGET

logger = logging.getLogger(__name__)

# ── Risk constants ───────────────────────────────────────────────────────────

RISK_PER_TRADE = 0.01      # 1% of equity risked per trade (Tharp's %R)
TRAILING_STOP_PCT = 0.12   # 12% trailing stop (tightened by grade)
MIN_CONVICTION = 0.15      # weakest signal worth buying, after the cycle multiplier

# ── High-water mark persistence ──────────────────────────────────────────────

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HWM_PATH = os.path.join(_ROOT, "data", "trailing_highs.json")


def _load_hwm() -> dict:
    """Load persisted high-water marks from disk."""
    try:
        if os.path.exists(_HWM_PATH):
            with open(_HWM_PATH, "r") as f:
                return json.load(f)
    except Exception as e:
        logger.debug(f"Could not load trailing highs: {e}")
    return {}


def _save_hwm(hwm: dict) -> None:
    """Persist high-water marks to disk."""
    try:
        os.makedirs(os.path.dirname(_HWM_PATH), exist_ok=True)
        with open(_HWM_PATH, "w") as f:
            json.dump(hwm, f, indent=2)
    except Exception as e:
        logger.debug(f"Could not save trailing highs: {e}")


def clear_trailing_high(symbol: str) -> None:
    """Remove a symbol's high-water mark (call after selling)."""
    hwm = _load_hwm()
    if symbol in hwm:
        del hwm[symbol]
        _save_hwm(hwm)
        logger.info(f"Cleared trailing high for {symbol}")


def forget_trailing_highs_except(held: list[str]) -> None:
    """Drop the highs of sold positions, or a stock bought again lower would sell at once."""
    for symbol in set(_load_hwm()) - set(held):
        clear_trailing_high(symbol)


def check_position_size(symbol: str, qty: float, price: float, portfolio_equity: float) -> dict:
    """Validate that a proposed order doesn't exceed max position size."""
    order_value = qty * price
    position_pct = order_value / portfolio_equity
    allowed = position_pct <= MAX_POSITION_SIZE
    return {
        "allowed": allowed,
        "order_value": round(order_value, 2),
        "position_pct": round(position_pct * 100, 2),
        "max_allowed_pct": MAX_POSITION_SIZE * 100,
        "reason": None if allowed else f"Position {position_pct*100:.1f}% exceeds limit {MAX_POSITION_SIZE*100}%",
    }


def check_daily_loss(starting_equity: float, current_equity: float) -> dict:
    """Check if daily loss limit has been breached."""
    daily_loss_pct = (starting_equity - current_equity) / starting_equity
    breached = daily_loss_pct >= MAX_DAILY_LOSS
    return {
        "breached": breached,
        "daily_loss_pct": round(daily_loss_pct * 100, 2),
        "max_daily_loss_pct": MAX_DAILY_LOSS * 100,
        "action": "HALT_TRADING" if breached else "OK",
    }


def meets_min_conviction(conviction: float | None) -> bool:
    """True if a buy signal is strong enough to act on. Missing or NaN counts as too weak."""
    # Rounded so that e.g. 0.5 x 0.3 is not refused over float error
    return conviction is not None and round(conviction, 6) >= MIN_CONVICTION


def compute_position_size(price: float, portfolio_equity: float, conviction: float = 0.5,
                          fractional: bool = False, stop_loss_pct: float = 7.0,
                          health_grade: str = "B") -> dict:
    """
    Compute position size using Tharp's %R method + conviction scaling.

    Core logic:  risk_dollars = equity * 1%
                 stop_distance = price * (stop_loss_pct / 100)
                 base_qty = risk_dollars / stop_distance
                 final_qty = base_qty * conviction_multiplier

    This means: tighter stop → bigger position, wider stop → smaller position.
    The amount risked is always 1% of equity regardless of stop width.

    Parameters
    ----------
    price : float
        Current price of the asset
    portfolio_equity : float
        Total portfolio equity
    conviction : float
        0.0 to 1.0 — scales the position up/down from the %R base.
        Below MIN_CONVICTION the size is 0.
    fractional : bool
        True for crypto (allows decimal quantities)
    stop_loss_pct : float
        Stop-loss distance in percent (default 7%). Grade A/B=7%, C=5%, D=4%.
    health_grade : str
        Fundamental health grade (A/B/C/D/F) — caps max position size
    """
    # Grade-based position cap
    grade_caps = {
        "A": MAX_POSITION_SIZE,          # 20%
        "B": MAX_POSITION_SIZE * 0.75,   # 15%
        "C": MAX_POSITION_SIZE * 0.40,   # 8%
        "D": 0,
        "F": 0,
    }
    max_pct = grade_caps.get(health_grade, MAX_POSITION_SIZE * 0.75)

    if max_pct <= 0:
        return {
            "recommended_qty": 0,
            "estimated_cost": 0,
            "conviction": conviction,
            "method": "BLOCKED",
            "reason": f"Grade {health_grade} — no new buys allowed",
            "risk_dollars": 0,
            "stop_loss_pct": stop_loss_pct,
            "max_position_pct": 0,
        }

    if not meets_min_conviction(conviction):
        return {
            "recommended_qty": 0,
            "estimated_cost": 0,
            "conviction": conviction,
            "method": "BLOCKED",
            "reason": f"Conviction {conviction} is below the {MIN_CONVICTION} minimum — skip this buy",
            "risk_dollars": 0,
            "stop_loss_pct": stop_loss_pct,
            "max_position_pct": round(max_pct * 100, 1),
        }

    # Tharp's %R: risk exactly 1% of equity
    risk_dollars = portfolio_equity * RISK_PER_TRADE

    # Stop distance in dollars
    stop_distance = price * (stop_loss_pct / 100)
    if stop_distance <= 0:
        stop_distance = price * 0.07  # fallback 7%

    # Base quantity from %R
    base_qty = risk_dollars / stop_distance

    # Scale by conviction (0.5 conviction = half the %R size)
    scaled_qty = base_qty * conviction

    # Hard cap: never exceed grade-based max position size
    max_dollars = portfolio_equity * max_pct
    max_qty = max_dollars / price

    final_qty = min(scaled_qty, max_qty)

    if fractional:
        final_qty = round(final_qty, 6)
    else:
        final_qty = int(final_qty)

    estimated_cost = round(final_qty * price, 2)
    actual_pct = (estimated_cost / portfolio_equity * 100) if portfolio_equity > 0 else 0

    return {
        "recommended_qty": final_qty,
        "estimated_cost": estimated_cost,
        "position_pct": round(actual_pct, 2),
        "conviction": conviction,
        "method": "tharp_pct_r",
        "risk_dollars": round(risk_dollars, 2),
        "stop_loss_pct": stop_loss_pct,
        "stop_price": round(price * (1 - stop_loss_pct / 100), 2),
        "max_position_pct": round(max_pct * 100, 1),
        "health_grade": health_grade,
    }


def compute_trailing_stop(entry_price: float, current_price: float,
                          health_grade: str = "B",
                          symbol: str = None) -> dict:
    """
    Compute trailing stop-loss price based on highest price reached.

    The high-water mark is persisted to disk (data/trailing_highs.json) so it
    survives across trading sessions. This fixes the gap where a stock goes
    $100 → $150 → $120 between sessions — the stop is computed from $150,
    not $120.

    Logic:
      - Grade A/B: 12%/10% trailing stop (let winners run)
      - Grade C: 8% trailing (tighter for weaker businesses)
      - The stop follows price UP but never moves DOWN
      - When current_price hits the trailing stop → SELL

    Parameters
    ----------
    entry_price : float
        Original entry price
    current_price : float
        Current market price
    health_grade : str
        Fundamental grade — tighter stops for weaker grades
    symbol : str, optional
        Ticker symbol — if provided, high-water mark is persisted to disk
    """
    trail_pct = {
        "A": 0.12,   # 12% — strong business, give room to breathe
        "B": 0.10,   # 10%
        "C": 0.08,   # 8% — weaker business, tighter leash
        "D": 0.05,   # 5% — shouldn't be holding, tight exit
        "F": 0.04,   # 4% — exit ASAP
    }
    pct = trail_pct.get(health_grade, 0.10)

    # Load persisted high-water mark (survives across sessions)
    hwm = _load_hwm()
    persisted_high = hwm.get(symbol, entry_price) if symbol else entry_price

    # True high = max of entry, persisted high, and current price
    high = max(entry_price, current_price, persisted_high)

    # Persist the new high if it increased
    if symbol and high > persisted_high:
        hwm[symbol] = round(high, 2)
        _save_hwm(hwm)

    stop_price = high * (1 - pct)

    # Current P/L
    pnl_pct = (current_price - entry_price) / entry_price * 100 if entry_price > 0 else 0

    # Should we sell?
    triggered = current_price <= stop_price

    return {
        "entry_price": round(entry_price, 2),
        "current_price": round(current_price, 2),
        "high_price": round(high, 2),
        "trailing_stop_price": round(stop_price, 2),
        "trailing_stop_pct": round(pct * 100, 1),
        "pnl_pct": round(pnl_pct, 2),
        "triggered": triggered,
        "action": "SELL -- trailing stop hit" if triggered else "HOLD -- above trailing stop",
        "health_grade": health_grade,
    }


def get_cycle_positioning_score() -> dict:
    """
    Compute a single 0-100 Cycle Positioning Score that drives overall aggression.

    Combines:
      - Fear & Greed Index (40% weight) — crowd sentiment
      - VIX level (30% weight) — institutional fear pricing
      - S&P 500 vs SMA-50 (30% weight) — trend context

    Score interpretation:
      0-20  EXTREME FEAR   → max aggression on Grade A/B stocks. Deploy cash hard.
      20-40 FEAR           → above-average aggression. Good buying conditions.
      40-60 NEUTRAL        → standard rules. No special adjustments.
      60-80 GREED          → reduce position sizes. Take some profits.
      80-100 EXTREME GREED → minimal new buys. Tighten all stops. Prepare for correction.

    Returns conviction_multiplier: scales conviction up in fear, down in greed.
    """
    from tools.macro_data import get_fear_greed_index, get_macro_snapshot

    try:
        fg = get_fear_greed_index()
        macro = get_macro_snapshot()

        fg_score = fg.get("score", 50)
        vix = macro.get("vix") or 20

        # VIX component: VIX 10 = 100 (greedy), VIX 40+ = 0 (fearful)
        vix_score = max(0, min(100, int((40 - vix) / 30 * 100)))

        # S&P trend component (from macro)
        sp_change = macro.get("sp500_daily_change_pct") or 0
        # Map: +2% day = 80 (greedy), -2% day = 20 (fearful), 0% = 50
        trend_score = max(0, min(100, int(50 + sp_change * 15)))

        # Weighted composite
        composite = int(fg_score * 0.40 + vix_score * 0.30 + trend_score * 0.30)
        composite = max(0, min(100, composite))

        # Derive zone and conviction multiplier
        if composite <= 20:
            zone = "EXTREME_FEAR"
            conviction_multiplier = 1.5   # 50% more aggressive
            action = "DEPLOY CAPITAL — buy Grade A/B dips aggressively"
        elif composite <= 40:
            zone = "FEAR"
            conviction_multiplier = 1.25  # 25% more aggressive
            action = "Above-average buying — good conditions for accumulation"
        elif composite <= 60:
            zone = "NEUTRAL"
            conviction_multiplier = 1.0   # standard
            action = "Normal rules — no special adjustments"
        elif composite <= 80:
            zone = "GREED"
            conviction_multiplier = 0.7   # 30% less aggressive
            action = "Reduce size, take partial profits on overbought positions"
        else:
            zone = "EXTREME_GREED"
            conviction_multiplier = 0.4   # 60% less aggressive
            action = "MINIMAL new buys — tighten all stops, prepare for correction"

        return {
            "score": composite,
            "zone": zone,
            "conviction_multiplier": conviction_multiplier,
            "action": action,
            "components": {
                "fear_greed": fg_score,
                "fear_greed_weight": 0.40,
                "vix": vix,
                "vix_score": vix_score,
                "vix_weight": 0.30,
                "sp500_change_pct": sp_change,
                "trend_score": trend_score,
                "trend_weight": 0.30,
            },
        }

    except Exception as e:
        logger.warning(f"Cycle positioning score failed: {e}")
        return {
            "score": 50,
            "zone": "NEUTRAL",
            "conviction_multiplier": 1.0,
            "action": "Default neutral — could not compute cycle score",
            "error": str(e),
        }
