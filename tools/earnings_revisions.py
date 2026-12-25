"""
Earnings Estimate Revisions — tracks the DIRECTION of analyst estimate changes.

The direction of revisions is one of the strongest predictive signals for stock
price moves.  A stock where analysts are revising estimates upward tends to
continue outperforming regardless of the absolute level of those estimates.

Key signals computed:
  - earnings_revision_direction: are analysts revising EPS up or down?
  - price_target_upside: how much upside do analysts see vs current price?
  - analyst_consensus: weighted score from recommendation distribution
  - upgrade_momentum: net upgrades minus downgrades in last 90 days
  - earnings_surprise_trend: are actual results consistently beating estimates?

Signal mapping:
  strong_positive — analysts upgrading, big price-target upside, revisions up
  positive        — net positive on 2+ dimensions
  neutral         — mixed or insufficient data
  negative        — net negative on 2+ dimensions
  strong_negative — analysts downgrading, price-target downside, revisions down

24-hour cache — analyst estimates change slowly.
"""

import logging
import math
import time
from datetime import datetime, timedelta, timezone

import yfinance as yf

from tools.price_data import drop_missing_closes

logger = logging.getLogger("earnings_revisions")

# ── Cache ────────────────────────────────────────────────────────────────────

_cache: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 86400  # 24 hours


def _is_nan(val) -> bool:
    """Check if a value is NaN or None."""
    if val is None:
        return True
    try:
        return math.isnan(float(val))
    except (TypeError, ValueError):
        return True


def _safe_float(val) -> float | None:
    """Convert to float, returning None on failure or NaN."""
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


# ── Earnings revision direction ──────────────────────────────────────────────

def _compute_earnings_revision(ticker) -> dict:
    """
    Analyze earnings estimate revisions.

    Uses earnings_estimate DataFrame for current/next quarter estimates,
    and earnings_dates for historical actuals vs estimates.

    Returns dict with revision_direction (-1 to +1), details list.
    """
    direction = 0.0
    details = []

    try:
        ee = ticker.earnings_estimate
        if ee is not None and not ee.empty:
            # earnings_estimate has rows like: numberOfAnalysts, avg, low, high,
            # yearAgoEps, growth.  Columns are periods (current qtr, next qtr, etc.)
            for col in ee.columns:
                avg_est = _safe_float(ee.at["avg", col]) if "avg" in ee.index else None
                yago = _safe_float(ee.at["yearAgoEps", col]) if "yearAgoEps" in ee.index else None
                growth = _safe_float(ee.at["growth", col]) if "growth" in ee.index else None

                if avg_est is not None and yago is not None and yago != 0:
                    implied_growth = (avg_est - yago) / abs(yago)
                    if implied_growth > 0.10:
                        direction += 0.3
                        details.append(f"{col}: est ${avg_est:.2f} vs year-ago ${yago:.2f} (+{implied_growth:.0%} growth)")
                    elif implied_growth > 0:
                        direction += 0.15
                        details.append(f"{col}: est ${avg_est:.2f} vs year-ago ${yago:.2f} ({implied_growth:+.0%})")
                    elif implied_growth > -0.10:
                        direction -= 0.15
                        details.append(f"{col}: est ${avg_est:.2f} vs year-ago ${yago:.2f} ({implied_growth:+.0%})")
                    else:
                        direction -= 0.3
                        details.append(f"{col}: est ${avg_est:.2f} vs year-ago ${yago:.2f} ({implied_growth:+.0%} decline)")
                elif growth is not None:
                    if growth > 0.10:
                        direction += 0.25
                        details.append(f"{col}: growth estimate {growth:+.0%}")
                    elif growth > 0:
                        direction += 0.10
                        details.append(f"{col}: growth estimate {growth:+.0%}")
                    elif growth > -0.10:
                        direction -= 0.10
                        details.append(f"{col}: growth estimate {growth:+.0%}")
                    else:
                        direction -= 0.25
                        details.append(f"{col}: growth estimate {growth:+.0%} decline")
                # Stop after two periods (current quarter + next quarter)
                break
        else:
            details.append("Earnings estimate data unavailable")

    except Exception as e:
        logger.debug(f"Earnings revision error: {e}")
        details.append("Earnings revision analysis error")

    # Also look at revenue estimate for confirmation
    try:
        re = ticker.revenue_estimate
        if re is not None and not re.empty:
            for col in re.columns:
                avg_rev = _safe_float(re.at["avg", col]) if "avg" in re.index else None
                yago_rev = _safe_float(re.at["yearAgoRevenue", col]) if "yearAgoRevenue" in re.index else None
                growth = _safe_float(re.at["growth", col]) if "growth" in re.index else None

                if avg_rev is not None and yago_rev is not None and yago_rev > 0:
                    rev_growth = (avg_rev - yago_rev) / yago_rev
                    if rev_growth > 0.05:
                        direction += 0.15
                        details.append(f"{col} revenue: est vs year-ago +{rev_growth:.0%}")
                    elif rev_growth < -0.05:
                        direction -= 0.15
                        details.append(f"{col} revenue: est vs year-ago {rev_growth:+.0%}")
                elif growth is not None:
                    if growth > 0.05:
                        direction += 0.10
                    elif growth < -0.05:
                        direction -= 0.10
                break
    except Exception as e:
        logger.debug(f"Revenue estimate error: {e}")

    return {
        "revision_direction": max(-1.0, min(1.0, direction)),
        "details": details,
    }


# ── Price target analysis ────────────────────────────────────────────────────

def _compute_price_target_upside(ticker) -> dict:
    """
    Calculate upside/downside to analyst mean price target.

    Returns dict with price_target_upside (%), current_price, mean_target.
    """
    try:
        targets = ticker.analyst_price_targets
        if targets is None:
            return {"price_target_upside": None, "details": "Price target data unavailable"}

        # analyst_price_targets is a dict with keys: current, low, high, mean, median
        if isinstance(targets, dict):
            mean_target = _safe_float(targets.get("mean"))
            median_target = _safe_float(targets.get("median"))
            current = _safe_float(targets.get("current"))
            low = _safe_float(targets.get("low"))
            high = _safe_float(targets.get("high"))
        else:
            # Fallback for DataFrame format
            mean_target = None
            current = None
            low = None
            high = None
            median_target = None

        # Get current price from info if not in targets
        if current is None:
            info = ticker.info or {}
            current = _safe_float(info.get("currentPrice")) or _safe_float(info.get("regularMarketPrice"))

        # Fallback: pull from recent history
        if current is None:
            hist = drop_missing_closes(ticker.history(period="2d"))
            if hist is not None and not hist.empty:
                current = float(hist["Close"].iloc[-1])

        target = mean_target or median_target
        if target is not None and current is not None and current > 0:
            upside = (target - current) / current * 100
            detail = f"Price ${current:.2f} → target ${target:.2f} ({upside:+.1f}%)"
            if low and high:
                detail += f" [range ${low:.0f}-${high:.0f}]"
            return {
                "price_target_upside": round(upside, 2),
                "current_price": round(current, 2),
                "mean_target": round(target, 2),
                "target_low": round(low, 2) if low else None,
                "target_high": round(high, 2) if high else None,
                "details": detail,
            }

    except Exception as e:
        logger.debug(f"Price target error: {e}")

    return {"price_target_upside": None, "details": "Price target data unavailable"}


# ── Analyst consensus ────────────────────────────────────────────────────────

def _compute_analyst_consensus(ticker) -> dict:
    """
    Compute weighted analyst consensus score from recommendations_summary.

    Weights: strongBuy=+2, buy=+1, hold=0, sell=-1, strongSell=-2
    Score range: -2.0 (all strong sell) to +2.0 (all strong buy).
    """
    try:
        rec = ticker.recommendations_summary
        if rec is not None and not rec.empty:
            # recommendations_summary is a DataFrame; use the most recent row
            row = rec.iloc[0]

            sb = int(row.get("strongBuy", 0) or 0)
            b = int(row.get("buy", 0) or 0)
            h = int(row.get("hold", 0) or 0)
            s = int(row.get("sell", 0) or 0)
            ss = int(row.get("strongSell", 0) or 0)

            total = sb + b + h + s + ss
            if total > 0:
                weighted = (sb * 2 + b * 1 + h * 0 + s * -1 + ss * -2)
                score = weighted / total
                dist = f"strongBuy={sb} buy={b} hold={h} sell={s} strongSell={ss}"
                return {
                    "analyst_consensus": round(score, 2),
                    "analyst_count": total,
                    "distribution": dist,
                    "details": f"Consensus {score:+.2f} ({total} analysts: {dist})",
                }

    except Exception as e:
        logger.debug(f"Analyst consensus error: {e}")

    return {"analyst_consensus": None, "analyst_count": 0, "details": "Consensus data unavailable"}


# ── Upgrades / Downgrades momentum ──────────────────────────────────────────

def _compute_upgrade_momentum(ticker) -> dict:
    """
    Count upgrades vs downgrades in the last 90 days.

    Uses ticker.upgrades_downgrades DataFrame which has columns:
    Firm, ToGrade, FromGrade, Action (main, init, up, down, reit).
    """
    upgrades = 0
    downgrades = 0
    details = []

    try:
        ud = ticker.upgrades_downgrades
        if ud is not None and not ud.empty:
            # Filter to last 90 days
            cutoff = datetime.now(timezone.utc) - timedelta(days=90)

            for idx, row in ud.iterrows():
                # Index is typically a datetime
                try:
                    if hasattr(idx, "tzinfo") and idx.tzinfo is None:
                        row_date = idx.replace(tzinfo=timezone.utc)
                    elif hasattr(idx, "tzinfo"):
                        row_date = idx
                    else:
                        row_date = datetime.fromisoformat(str(idx)).replace(tzinfo=timezone.utc)

                    if row_date < cutoff:
                        continue
                except (TypeError, ValueError):
                    continue

                action = str(row.get("Action", "")).lower()
                if action in ("up", "upgrade"):
                    upgrades += 1
                elif action in ("down", "downgrade"):
                    downgrades += 1
                elif action in ("main", "reit"):
                    # Maintained/reiterated — check grade change
                    to_grade = str(row.get("ToGrade", "")).lower()
                    from_grade = str(row.get("FromGrade", "")).lower()
                    if to_grade and from_grade and to_grade != from_grade:
                        # Rough heuristic: buy > hold > sell
                        grade_rank = {
                            "strong buy": 5, "buy": 4, "overweight": 4,
                            "outperform": 4, "positive": 4,
                            "market perform": 3, "hold": 3, "neutral": 3,
                            "equal-weight": 3, "sector perform": 3, "peer perform": 3,
                            "in-line": 3, "sector weight": 3, "market weight": 3,
                            "underperform": 2, "underweight": 2, "negative": 2,
                            "reduce": 2, "sell": 1, "strong sell": 1,
                        }
                        to_r = grade_rank.get(to_grade, 3)
                        from_r = grade_rank.get(from_grade, 3)
                        if to_r > from_r:
                            upgrades += 1
                        elif to_r < from_r:
                            downgrades += 1
                elif action == "init":
                    # New coverage — check if bullish or bearish
                    to_grade = str(row.get("ToGrade", "")).lower()
                    bullish = {"strong buy", "buy", "overweight", "outperform", "positive"}
                    bearish = {"underperform", "underweight", "negative", "sell", "strong sell", "reduce"}
                    if to_grade in bullish:
                        upgrades += 1
                    elif to_grade in bearish:
                        downgrades += 1

            momentum = upgrades - downgrades
            if upgrades or downgrades:
                details.append(f"90-day: {upgrades} upgrades, {downgrades} downgrades (net {momentum:+d})")
            else:
                details.append("No upgrades/downgrades in last 90 days")
        else:
            details.append("Upgrade/downgrade data unavailable")

    except Exception as e:
        logger.debug(f"Upgrade momentum error: {e}")
        details.append("Upgrade/downgrade analysis error")

    return {
        "recent_upgrades": upgrades,
        "recent_downgrades": downgrades,
        "upgrade_momentum": upgrades - downgrades,
        "details": details,
    }


# ── Earnings surprise trend ─────────────────────────────────────────────────

def _compute_earnings_surprise_trend(ticker) -> dict:
    """
    Analyze recent earnings surprises (actual vs estimate).

    Consistent beats = positive trend. Consistent misses = negative.
    Uses ticker.earnings_dates which has Reported EPS, EPS Estimate, Surprise(%).
    """
    beats = 0
    misses = 0
    surprises: list[float] = []
    details = []

    try:
        ed = ticker.earnings_dates
        if ed is not None and not ed.empty:
            # Look at last 4-8 quarters
            for idx, row in ed.head(8).iterrows():
                # Find columns dynamically — names vary across yfinance versions
                actual_cols = [c for c in ed.columns if "Reported" in c and "EPS" in c]
                est_cols = [c for c in ed.columns if "EPS Estimate" in c]
                surp_cols = [c for c in ed.columns if "Surprise" in c and "%" in c]

                actual = _safe_float(row[actual_cols[0]]) if actual_cols else None
                estimate = _safe_float(row[est_cols[0]]) if est_cols else None
                surprise_pct = _safe_float(row[surp_cols[0]]) if surp_cols else None

                if actual is not None and estimate is not None:
                    if actual > estimate:
                        beats += 1
                    elif actual < estimate:
                        misses += 1
                    if surprise_pct is not None:
                        surprises.append(surprise_pct)  # Surprise(%) is already a percentage
                    elif estimate != 0:
                        surprises.append((actual - estimate) / abs(estimate) * 100)

            total = beats + misses
            if total > 0:
                beat_rate = beats / total
                avg_surprise = sum(surprises) / len(surprises) if surprises else 0.0

                if beat_rate >= 0.75 and avg_surprise > 0:
                    trend = "consistently_beating"
                    details.append(f"Beat {beats}/{total} quarters, avg surprise {avg_surprise:+.1f}%")
                elif beat_rate >= 0.50:
                    trend = "mostly_beating"
                    details.append(f"Beat {beats}/{total} quarters, avg surprise {avg_surprise:+.1f}%")
                elif beat_rate >= 0.25:
                    trend = "mostly_missing"
                    details.append(f"Beat only {beats}/{total} quarters, avg surprise {avg_surprise:+.1f}%")
                else:
                    trend = "consistently_missing"
                    details.append(f"Beat only {beats}/{total} quarters, avg surprise {avg_surprise:+.1f}%")

                return {
                    "surprise_trend": trend,
                    "beats": beats,
                    "misses": misses,
                    "total_quarters": total,
                    "avg_surprise_pct": round(avg_surprise, 2) if surprises else None,
                    "details": details,
                }
        else:
            details.append("Earnings surprise data unavailable")

    except Exception as e:
        logger.debug(f"Earnings surprise trend error: {e}")
        details.append("Earnings surprise analysis error")

    return {
        "surprise_trend": "unknown",
        "beats": beats,
        "misses": misses,
        "total_quarters": beats + misses,
        "avg_surprise_pct": None,
        "details": details,
    }


# ── Signal classification ────────────────────────────────────────────────────

def _classify_signal(
    revision_dir: float,
    pt_upside: float | None,
    consensus: float | None,
    up_momentum: int,
    surprise_trend: str,
) -> tuple[str, float]:
    """
    Classify the overall signal and compute confidence.

    Returns (signal_label, confidence).
    """
    score = 0.0
    factors = 0

    # Factor 1: Earnings revision direction (-1 to +1)
    if revision_dir > 0.2:
        score += 2.0
    elif revision_dir > 0:
        score += 1.0
    elif revision_dir < -0.2:
        score -= 2.0
    elif revision_dir < 0:
        score -= 1.0
    factors += 1

    # Factor 2: Price target upside
    if pt_upside is not None:
        if pt_upside > 20:
            score += 2.0
        elif pt_upside > 10:
            score += 1.0
        elif pt_upside > 0:
            score += 0.5
        elif pt_upside > -10:
            score -= 0.5
        elif pt_upside > -20:
            score -= 1.0
        else:
            score -= 2.0
        factors += 1

    # Factor 3: Analyst consensus (-2 to +2)
    if consensus is not None:
        if consensus > 1.0:
            score += 2.0
        elif consensus > 0.5:
            score += 1.0
        elif consensus > 0:
            score += 0.5
        elif consensus > -0.5:
            score -= 0.5
        elif consensus > -1.0:
            score -= 1.0
        else:
            score -= 2.0
        factors += 1

    # Factor 4: Upgrade momentum
    if up_momentum >= 3:
        score += 2.0
    elif up_momentum >= 1:
        score += 1.0
    elif up_momentum == 0:
        pass
    elif up_momentum >= -2:
        score -= 1.0
    else:
        score -= 2.0
    factors += 1

    # Factor 5: Earnings surprise trend
    trend_scores = {
        "consistently_beating": 1.5,
        "mostly_beating": 0.5,
        "mostly_missing": -0.5,
        "consistently_missing": -1.5,
        "unknown": 0.0,
    }
    score += trend_scores.get(surprise_trend, 0.0)
    if surprise_trend != "unknown":
        factors += 1

    # Normalize and classify
    if factors == 0:
        return "neutral", 0.0

    avg_score = score / factors

    # Signal classification
    if avg_score >= 1.2:
        signal = "strong_positive"
    elif avg_score >= 0.4:
        signal = "positive"
    elif avg_score > -0.4:
        signal = "neutral"
    elif avg_score > -1.2:
        signal = "negative"
    else:
        signal = "strong_negative"

    # Confidence: based on how many factors we have data for and signal strength
    data_coverage = factors / 5.0
    signal_strength = min(abs(avg_score) / 2.0, 1.0)
    confidence = round(data_coverage * 0.4 + signal_strength * 0.6, 2)
    confidence = max(0.0, min(1.0, confidence))

    return signal, confidence


# ── Main entry point ─────────────────────────────────────────────────────────

def get_estimate_momentum(symbol: str) -> dict:
    """
    Compute analyst estimate momentum for a stock symbol.

    Aggregates earnings revision direction, price target upside, analyst
    consensus, upgrade/downgrade momentum, and earnings surprise trend into
    a single signal with confidence score.

    Results are cached for 24 hours.

    Returns dict with:
      - signal: "strong_positive" | "positive" | "neutral" | "negative" | "strong_negative"
      - confidence: 0.0-1.0
      - All computed sub-fields (revision_direction, price_target_upside, etc.)
      - summary: one-line human-readable text
    """
    now = time.time()

    # Cache hit
    if symbol in _cache:
        ts, result = _cache[symbol]
        if now - ts < _CACHE_TTL:
            out = dict(result)
            out["cached"] = True
            return out

    # Crypto — no analyst coverage
    if "/" in symbol:
        return {
            "symbol": symbol,
            "signal": "neutral",
            "confidence": 0.0,
            "summary": f"{symbol}: no analyst estimate data for crypto",
            "cached": False,
        }

    try:
        t = yf.Ticker(symbol)

        # 1. Earnings revision direction
        rev = _compute_earnings_revision(t)

        # 2. Price target upside
        pt = _compute_price_target_upside(t)

        # 3. Analyst consensus
        cons = _compute_analyst_consensus(t)

        # 4. Upgrade/downgrade momentum
        upgr = _compute_upgrade_momentum(t)

        # 5. Earnings surprise trend
        surp = _compute_earnings_surprise_trend(t)

        # Classify overall signal
        signal, confidence = _classify_signal(
            revision_dir=rev["revision_direction"],
            pt_upside=pt.get("price_target_upside"),
            consensus=cons.get("analyst_consensus"),
            up_momentum=upgr["upgrade_momentum"],
            surprise_trend=surp["surprise_trend"],
        )

        # Build summary
        parts = []
        if rev["revision_direction"] > 0:
            parts.append("estimates revised UP")
        elif rev["revision_direction"] < 0:
            parts.append("estimates revised DOWN")

        pt_up = pt.get("price_target_upside")
        if pt_up is not None:
            parts.append(f"target upside {pt_up:+.1f}%")

        if upgr["upgrade_momentum"] > 0:
            parts.append(f"{upgr['upgrade_momentum']} net upgrades")
        elif upgr["upgrade_momentum"] < 0:
            parts.append(f"{abs(upgr['upgrade_momentum'])} net downgrades")

        if surp["surprise_trend"] in ("consistently_beating", "mostly_beating"):
            parts.append("beats estimates")
        elif surp["surprise_trend"] in ("consistently_missing", "mostly_missing"):
            parts.append("misses estimates")

        summary = f"{symbol}: {signal} (conf {confidence:.0%})"
        if parts:
            summary += f" — {', '.join(parts)}"

        result = {
            "symbol": symbol,
            "signal": signal,
            "confidence": confidence,
            "earnings_revision_direction": rev["revision_direction"],
            "earnings_revision_details": rev["details"],
            "price_target_upside": pt.get("price_target_upside"),
            "current_price": pt.get("current_price"),
            "mean_target": pt.get("mean_target"),
            "target_low": pt.get("target_low"),
            "target_high": pt.get("target_high"),
            "analyst_consensus": cons.get("analyst_consensus"),
            "analyst_count": cons.get("analyst_count", 0),
            "analyst_distribution": cons.get("distribution"),
            "recent_upgrades": upgr["recent_upgrades"],
            "recent_downgrades": upgr["recent_downgrades"],
            "upgrade_momentum": upgr["upgrade_momentum"],
            "surprise_trend": surp["surprise_trend"],
            "surprise_beats": surp["beats"],
            "surprise_misses": surp["misses"],
            "avg_surprise_pct": surp["avg_surprise_pct"],
            "summary": summary,
            "cached": False,
        }

        _cache[symbol] = (now, result)
        logger.info(summary)
        return result

    except Exception as e:
        logger.warning(f"Estimate momentum failed for {symbol}: {e}")
        return {
            "symbol": symbol,
            "signal": "neutral",
            "confidence": 0.0,
            "summary": f"{symbol}: estimate momentum unavailable — {e}",
            "error": str(e),
            "cached": False,
        }


# ── Batch scanner ────────────────────────────────────────────────────────────

def scan_estimate_momentum(symbols: list[str]) -> list[dict]:
    """
    Scan multiple symbols for estimate momentum.

    Returns list of results sorted by confidence descending, filtered to
    non-neutral signals only.  Useful for identifying the strongest
    revision-driven opportunities in a watchlist.
    """
    results = []
    for sym in symbols:
        try:
            data = get_estimate_momentum(sym)
            if data.get("signal") != "neutral":
                results.append(data)
        except Exception as e:
            logger.debug(f"Scan skip {sym}: {e}")
            continue

    results.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    logger.info(
        f"Estimate momentum scan: {len(results)}/{len(symbols)} non-neutral signals"
    )
    return results
