"""
Fundamental Health Check — scores stocks on a 0-100 scale across 4 pillars
plus a strategic importance modifier:

  1. Revenue Trend       (0-25)  — is the business growing?
  2. Margin Health       (0-25)  — is the moat intact?
  3. Cash Flow Strength  (0-25)  — is it generating real cash?
  4. Competitive Position(0-25)  — is it winning or losing?
  +  Strategic Importance (0-15 bonus) — TBTF, government backing, asset floor

Grades (after strategic bonus):
  A (80+)  SOLID          — buy the dip, hold through panic
  B (60-79)  HEALTHY        — normal rules, moderate confidence
  C (40-59)  CAUTION        — small positions only, tight stops
  D (20-39)  DETERIORATING  — no new buys, exit on bounces
  F (0-19)   BROKEN         — structural decline, exit immediately

The strategic bonus can lift C→B or D→C for companies with government
backing, critical infrastructure status, or extreme asset-value discount.
It cannot lift F — truly broken companies have no floor.

24-hour cache — quarterly financials don't change every minute.
"""

import logging
import time

import yfinance as yf

logger = logging.getLogger("fundamental_health")

# ── Cache ────────────────────────────────────────────────────────────────────

_cache: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 86400  # 24 hours

# ── Grade definitions with trading rules ─────────────────────────────────────

GRADES = {
    "A": {"min": 80, "label": "SOLID",         "max_position_pct": 20, "stop_loss_pct": 7,  "conviction_cap": 0.50},
    "B": {"min": 60, "label": "HEALTHY",        "max_position_pct": 15, "stop_loss_pct": 7,  "conviction_cap": 0.40},
    "C": {"min": 40, "label": "CAUTION",        "max_position_pct": 8,  "stop_loss_pct": 5,  "conviction_cap": 0.25},
    "D": {"min": 20, "label": "DETERIORATING",  "max_position_pct": 0,  "stop_loss_pct": 4,  "conviction_cap": 0.0},
    "F": {"min": 0,  "label": "BROKEN",         "max_position_pct": 0,  "stop_loss_pct": 3,  "conviction_cap": 0.0},
}

# ETFs recognized as diversified (auto grade B)
_ETF_SYMBOLS = {
    "SPY", "QQQ", "DIA", "IWM", "VOO", "VTI", "VEA", "VWO",
    "GLD", "SLV", "USO", "UNG", "COPX",
    "TLT", "SHY", "HYG", "LQD", "BND", "AGG",
    "XLF", "XLE", "XLV", "XLK", "XLB", "XLI", "XLP", "XLU",
    "XLRE", "XLC", "XLY", "SMH", "ARKK", "ARKG", "ARKQ",
    "HACK", "BOTZ", "ROBO", "LIT", "TAN", "ICLN", "QTUM",
}


def _get_grade(score: int) -> str:
    if score >= 80:
        return "A"
    if score >= 60:
        return "B"
    if score >= 40:
        return "C"
    if score >= 20:
        return "D"
    return "F"


def _safe_val(df, row_names: list[str], col_idx: int = 0):
    """Safely extract a numeric value from a yfinance DataFrame.

    yfinance quarterly statements have dates as columns (newest first)
    and line-item names as the index.
    """
    if df is None or df.empty:
        return None
    for name in row_names:
        if name in df.index:
            try:
                val = df.iloc[df.index.get_loc(name), col_idx]
                if val is not None:
                    fval = float(val)
                    # NaN check
                    if fval != fval:
                        continue
                    return fval
            except (IndexError, KeyError, TypeError, ValueError):
                continue
    return None


# ── Pillar 1: Revenue Trend (0-25) ──────────────────────────────────────────

def _score_revenue(ticker) -> tuple[int, list[str]]:
    score = 0
    details = []

    try:
        inc = ticker.quarterly_income_stmt
        if inc is None or inc.empty or inc.shape[1] < 2:
            return 10, ["Revenue data insufficient — default mid score"]

        # Collect quarterly revenues (newest first)
        revenues = []
        for i in range(min(5, inc.shape[1])):
            rev = _safe_val(inc, ["Total Revenue", "Revenue", "Net Revenue",
                                  "Operating Revenue"], i)
            if rev is not None and rev > 0:
                revenues.append(rev)

        if len(revenues) < 2:
            return 10, ["Insufficient quarterly revenue data"]

        # QoQ growth rates (index 0 = most recent quarter)
        qoq = []
        for i in range(len(revenues) - 1):
            if revenues[i + 1] > 0:
                qoq.append((revenues[i] - revenues[i + 1]) / revenues[i + 1])

        # Score based on last 2 QoQ periods
        if len(qoq) >= 2:
            q1_up = qoq[0] > 0
            q2_up = qoq[1] > 0
            if q1_up and q2_up:
                score += 20 if qoq[0] >= qoq[1] else 15
                tag = "accelerating" if qoq[0] >= qoq[1] else "decelerating"
                details.append(f"Revenue {tag}: {qoq[0]:+.1%} QoQ (prior {qoq[1]:+.1%})")
            elif q1_up or q2_up:
                score += 10
                details.append(f"Revenue mixed: latest {qoq[0]:+.1%} QoQ")
            else:
                score += 5 if abs(qoq[0]) < 0.10 else 0
                details.append(f"Revenue declining: {qoq[0]:+.1%} QoQ")
        elif len(qoq) == 1:
            score += 15 if qoq[0] > 0 else 5
            details.append(f"Revenue {qoq[0]:+.1%} QoQ (limited data)")

        # YoY bonus: compare Q0 vs Q4 (same quarter last year)
        if len(revenues) >= 5 and revenues[4] > 0:
            yoy = (revenues[0] - revenues[4]) / revenues[4]
            if yoy > 0:
                score += 5
                details.append(f"YoY revenue: {yoy:+.1%}")
            else:
                details.append(f"YoY revenue: {yoy:+.1%}")
        elif len(revenues) >= 4 and revenues[3] > 0:
            yoy = (revenues[0] - revenues[3]) / revenues[3]
            if yoy > 0:
                score += 5
                details.append(f"~YoY revenue (3Q span): {yoy:+.1%}")

    except Exception as e:
        logger.debug(f"Revenue scoring error: {e}")
        return 10, [f"Revenue analysis error"]

    return min(score, 25), details


# ── Pillar 2: Margin Health (0-25) ──────────────────────────────────────────

def _score_margins(ticker) -> tuple[int, list[str]]:
    score = 0
    details = []

    try:
        inc = ticker.quarterly_income_stmt
        if inc is None or inc.empty:
            return 10, ["Margin data insufficient"]

        rev0 = _safe_val(inc, ["Total Revenue", "Revenue", "Net Revenue"], 0)
        gp0 = _safe_val(inc, ["Gross Profit"], 0)

        # A. Gross margin level (moat proxy) — 0 to 10 pts
        if rev0 and gp0 and rev0 > 0:
            gm = gp0 / rev0
            if gm > 0.60:
                score += 10
                details.append(f"Gross margin {gm:.0%} — software/pharma moat")
            elif gm > 0.40:
                score += 8
                details.append(f"Gross margin {gm:.0%} — strong brand/IP")
            elif gm > 0.20:
                score += 5
                details.append(f"Gross margin {gm:.0%} — moderate")
            else:
                score += 2
                details.append(f"Gross margin {gm:.0%} — commodity business")
        else:
            score += 5
            details.append("Gross margin data unavailable")

        # B. Gross margin trend — 0 to 10 pts
        gm_vals = []
        for i in range(min(4, inc.shape[1])):
            r = _safe_val(inc, ["Total Revenue", "Revenue"], i)
            g = _safe_val(inc, ["Gross Profit"], i)
            if r and g and r > 0:
                gm_vals.append(g / r)

        if len(gm_vals) >= 2:
            change = gm_vals[0] - gm_vals[-1]
            if change > 0.01:
                score += 10
                details.append(f"Gross margin expanding ({change:+.1%})")
            elif change >= -0.01:
                score += 10
                details.append(f"Gross margin stable ({change:+.1%})")
            elif change >= -0.03:
                score += 5
                details.append(f"Gross margin compressing slightly ({change:+.1%})")
            else:
                details.append(f"Gross margin compressing ({change:+.1%}) — MOAT ERODING")
        else:
            score += 5

        # C. Operating margin — 0 to 5 pts
        op0 = _safe_val(inc, ["Operating Income", "EBIT",
                               "Normalized EBITDA"], 0)
        if rev0 and op0 is not None and rev0 > 0:
            om = op0 / rev0
            if om > 0:
                # Check stability
                op1 = _safe_val(inc, ["Operating Income", "EBIT"], 1) if inc.shape[1] >= 2 else None
                rev1 = _safe_val(inc, ["Total Revenue", "Revenue"], 1) if inc.shape[1] >= 2 else None
                if op1 and rev1 and rev1 > 0:
                    om1 = op1 / rev1
                    if om >= om1 - 0.02:
                        score += 5
                        details.append(f"Op margin {om:.0%} — positive & stable")
                    else:
                        score += 3
                        details.append(f"Op margin {om:.0%} — positive but declining")
                else:
                    score += 4
                    details.append(f"Op margin {om:.0%}")
            else:
                details.append(f"Op margin {om:.0%} — NEGATIVE")
        else:
            score += 2

    except Exception as e:
        logger.debug(f"Margin scoring error: {e}")
        return 10, ["Margin analysis error"]

    return min(score, 25), details


# ── Pillar 3: Cash Flow Strength (0-25) ─────────────────────────────────────

def _score_cashflow(ticker) -> tuple[int, list[str]]:
    score = 0
    details = []

    try:
        cf = ticker.quarterly_cashflow
        bs = ticker.quarterly_balance_sheet

        if cf is None or cf.empty:
            return 10, ["Cash flow data insufficient"]

        # A. FCF positivity — 0 to 12 pts
        fcf_vals = []
        for i in range(min(4, cf.shape[1])):
            ocf = _safe_val(cf, [
                "Operating Cash Flow",
                "Cash Flow From Continuing Operating Activities",
                "Total Cash From Operating Activities",
            ], i)
            capex = _safe_val(cf, [
                "Capital Expenditure",
                "Capital Expenditures",
                "Purchase Of PPE",
            ], i)
            if ocf is not None:
                fcf = ocf - abs(capex or 0)
                fcf_vals.append(fcf)

        if fcf_vals:
            pos = sum(1 for v in fcf_vals if v > 0)
            if pos == len(fcf_vals):
                score += 12
                details.append(f"FCF positive all {len(fcf_vals)} quarters")
            elif pos >= len(fcf_vals) * 0.5:
                score += 6
                details.append(f"FCF positive {pos}/{len(fcf_vals)} quarters")
            else:
                details.append(f"FCF negative most quarters — cash burner")
        else:
            score += 5
            details.append("FCF data limited")

        # B. FCF trend — 0 to 5 pts
        if len(fcf_vals) >= 2:
            if fcf_vals[0] > fcf_vals[-1] * 1.05:
                score += 5
                details.append("FCF growing")
            elif fcf_vals[0] > fcf_vals[-1] * 0.95:
                score += 3
                details.append("FCF flat")
            else:
                details.append("FCF shrinking")
        else:
            score += 2

        # C. Cash vs Debt — 0 to 8 pts
        if bs is not None and not bs.empty:
            cash = _safe_val(bs, [
                "Cash And Cash Equivalents",
                "Cash Cash Equivalents And Short Term Investments",
                "Cash Financial",
                "Cash",
            ], 0)
            debt = _safe_val(bs, [
                "Total Debt",
                "Long Term Debt",
                "Long Term Debt And Capital Lease Obligation",
            ], 0)

            if cash is not None and debt is not None and debt > 0:
                ratio = cash / debt
                if ratio > 1.0:
                    score += 8
                    details.append(
                        f"Cash ${cash / 1e9:.1f}B > Debt ${debt / 1e9:.1f}B — fortress"
                    )
                elif ratio > 0.5:
                    score += 5
                    details.append(f"Cash/Debt {ratio:.2f} — manageable")
                elif ratio > 0.25:
                    score += 2
                    details.append(f"Cash/Debt {ratio:.2f} — leveraged")
                else:
                    details.append(f"Cash/Debt {ratio:.2f} — high debt risk")
            elif cash is not None and (debt is None or debt <= 0):
                score += 8
                details.append(f"Cash ${cash / 1e9:.1f}B, minimal debt")
            else:
                score += 3
        else:
            score += 3

    except Exception as e:
        logger.debug(f"Cash flow scoring error: {e}")
        return 10, ["Cash flow analysis error"]

    return min(score, 25), details


# ── Pillar 4: Competitive Position (0-25) ───────────────────────────────────

def _score_competitive(ticker) -> tuple[int, list[str]]:
    score = 0
    details = []

    try:
        info = ticker.info or {}

        # A. Return on Equity — 0 to 10 pts
        roe = info.get("returnOnEquity")
        if roe is not None:
            if roe > 0.20:
                score += 10
                details.append(f"ROE {roe:.0%} — exceptional")
            elif roe > 0.10:
                score += 7
                details.append(f"ROE {roe:.0%} — solid")
            elif roe > 0.05:
                score += 4
                details.append(f"ROE {roe:.0%} — mediocre")
            else:
                details.append(f"ROE {roe:.0%} — poor")
        else:
            score += 4
            details.append("ROE unavailable")

        # B. Revenue growth rate — 0 to 8 pts
        rev_growth = info.get("revenueGrowth")
        if rev_growth is not None:
            if rev_growth > 0.15:
                score += 8
                details.append(f"Revenue growth {rev_growth:.0%} — gaining share")
            elif rev_growth > 0.05:
                score += 5
                details.append(f"Revenue growth {rev_growth:.0%} — holding")
            elif rev_growth > 0:
                score += 3
                details.append(f"Revenue growth {rev_growth:.0%} — slow")
            else:
                score += 2
                details.append(f"Revenue growth {rev_growth:.0%} — declining")
        else:
            score += 4
            details.append("Revenue growth unavailable")

        # C. Market cap (survivability) — 0 to 7 pts
        mcap = info.get("marketCap", 0) or 0
        if mcap > 200e9:
            score += 7
            details.append(f"Mega cap ${mcap / 1e9:.0f}B — highly resilient")
        elif mcap > 50e9:
            score += 5
            details.append(f"Large cap ${mcap / 1e9:.0f}B — stable")
        elif mcap > 10e9:
            score += 3
            details.append(f"Mid cap ${mcap / 1e9:.0f}B — moderate risk")
        elif mcap > 0:
            score += 2
            details.append(f"Small cap ${mcap / 1e9:.1f}B — higher risk")
        else:
            score += 2

    except Exception as e:
        logger.debug(f"Competitive scoring error: {e}")
        return 10, ["Competitive analysis error"]

    return min(score, 25), details


# ── Strategic Importance Modifier (0-15 bonus) ────────────────────────────

# Sectors where government intervention / national security creates a price floor
_STRATEGIC_SECTORS = {
    "Semiconductors",               # CHIPS Act — $52B+ federal subsidies
    "Semiconductor Equipment",
    "Banks—Diversified",            # Systemically important — TBTF literally
    "Banks—Regional",
    "Insurance—Diversified",
    "Aerospace & Defense",          # Defense contracts, classified programs
    "Oil & Gas Integrated",         # Energy security, strategic reserves
    "Oil & Gas E&P",
    "Utilities—Regulated Electric",  # Regulated monopolies, guaranteed revenue
    "Utilities—Diversified",
    "Telecom Services",             # Critical infrastructure
    "Drug Manufacturers—General",   # Healthcare infrastructure
}

# Broader sector fallback (yfinance sector vs industry)
_STRATEGIC_SECTOR_GROUPS = {
    "Technology", "Energy", "Financial Services",
    "Industrials", "Healthcare", "Utilities",
    "Communication Services",
}


def _score_strategic_importance(ticker) -> tuple[int, list[str]]:
    """
    Score strategic importance / TBTF status (0-15 bonus points).

    Captures the dimension that pure financial metrics miss:
    companies backed by governments, critical infrastructure operators,
    and mega-caps trading below asset value (extreme asymmetric risk/reward).

    The INTC case: fundamentals said C (55/100), but CHIPS Act + only US fab
    + P/B < 1.0 meant the downside was floored. This bonus lifts C → B.
    """
    bonus = 0
    details = []

    try:
        info = ticker.info or {}

        industry = info.get("industry", "")
        sector = info.get("sector", "")
        mcap = info.get("marketCap", 0) or 0
        pb = info.get("priceToBook")
        symbol = info.get("symbol", "")

        # A. Strategic sector (government backing / critical infrastructure) — 0-4 pts
        in_strategic_industry = industry in _STRATEGIC_SECTORS
        in_strategic_sector = sector in _STRATEGIC_SECTOR_GROUPS

        if in_strategic_industry:
            bonus += 4
            details.append(f"Strategic industry: {industry} — government/national security backing")
        elif in_strategic_sector and mcap > 50e9:
            bonus += 2
            details.append(f"Strategic sector: {sector} — large enough to matter")

        # B. Mega-cap survivability — 0-3 pts
        # Companies above $100B have government, institutional, and index fund support
        if mcap > 200e9:
            bonus += 3
            details.append(f"Mega cap ${mcap/1e9:.0f}B — too interconnected to fail")
        elif mcap > 100e9:
            bonus += 2
            details.append(f"Large cap ${mcap/1e9:.0f}B — significant systemic presence")
        elif mcap > 50e9:
            bonus += 1
            details.append(f"Cap ${mcap/1e9:.0f}B — moderate systemic importance")

        # C. Price-to-book extreme — 0-5 pts
        # Trading below book value = assets worth more than stock price
        # This is the strongest TBTF signal: even in liquidation you'd get more
        if pb is not None:
            if pb < 0.8:
                bonus += 5
                details.append(
                    f"P/B {pb:.2f} — extreme discount to assets. "
                    "Liquidation value > stock price. Max asymmetry."
                )
            elif pb < 1.0:
                bonus += 4
                details.append(f"P/B {pb:.2f} — below book value, strong asset floor")
            elif pb < 1.5:
                bonus += 2
                details.append(f"P/B {pb:.2f} — modest discount to assets")
            else:
                details.append(f"P/B {pb:.2f} — no asset-value floor")

        # D. Cash runway (can survive turnaround period) — 0-3 pts
        # A strategic company with enough cash to fund the turnaround is the ideal TBTF
        try:
            bs = ticker.quarterly_balance_sheet
            if bs is not None and not bs.empty:
                cash = _safe_val(bs, [
                    "Cash And Cash Equivalents",
                    "Cash Cash Equivalents And Short Term Investments",
                    "Cash Financial", "Cash",
                ], 0)
                debt = _safe_val(bs, [
                    "Total Debt", "Long Term Debt",
                    "Long Term Debt And Capital Lease Obligation",
                ], 0)
                if cash and debt and debt > 0:
                    ratio = cash / debt
                    if ratio > 0.3:
                        bonus += 3
                        details.append(f"Cash/Debt {ratio:.2f} — can fund turnaround")
                    elif ratio > 0.15:
                        bonus += 1
                        details.append(f"Cash/Debt {ratio:.2f} — tight but survivable")
                elif cash and (not debt or debt <= 0):
                    bonus += 3
                    details.append("Net cash position — zero bankruptcy risk")
        except Exception:
            pass

        if bonus == 0:
            details.append("No strategic importance signals detected")

    except Exception as e:
        logger.debug(f"Strategic importance scoring error: {e}")
        return 0, ["Strategic analysis error"]

    return min(bonus, 15), details


# ── Main entry point ────────────────────────────────────────────────────────

def get_fundamental_health(symbol: str) -> dict:
    """
    Compute fundamental health score (0-100) for a stock symbol.

    Returns dict with score, grade (A-F), pillar breakdown, and
    grade-specific trading rules (position size cap, stop-loss, conviction cap).
    Results are cached for 24 hours.
    """
    now = time.time()

    # Cache hit
    if symbol in _cache:
        ts, result = _cache[symbol]
        if now - ts < _CACHE_TTL:
            out = dict(result)
            out["cached"] = True
            return out

    # Crypto — no traditional fundamentals
    if "/" in symbol:
        return _crypto_default(symbol)

    # ETFs — diversified, auto grade B
    if symbol.upper() in _ETF_SYMBOLS:
        return _etf_default(symbol)

    # Stocks — full 4-pillar analysis + strategic modifier
    try:
        t = yf.Ticker(symbol)

        p1_score, p1_detail = _score_revenue(t)
        p2_score, p2_detail = _score_margins(t)
        p3_score, p3_detail = _score_cashflow(t)
        p4_score, p4_detail = _score_competitive(t)

        base_score = p1_score + p2_score + p3_score + p4_score
        base_grade = _get_grade(base_score)

        # Strategic importance bonus — can lift C→B or D→C, never rescues F
        strat_bonus, strat_detail = _score_strategic_importance(t)
        effective_score = min(base_score + strat_bonus, 100)  # cap at 100
        effective_grade = _get_grade(effective_score)

        # F stays F regardless of bonus — truly broken companies have no floor
        if base_grade == "F":
            effective_grade = "F"
            effective_score = base_score

        grade_upgraded = effective_grade != base_grade
        gi = GRADES[effective_grade]

        result = {
            "symbol": symbol,
            "score": effective_score,
            "base_score": base_score,
            "grade": effective_grade,
            "base_grade": base_grade,
            "grade_upgraded": grade_upgraded,
            "label": gi["label"],
            "pillars": {
                "revenue":     {"score": p1_score, "max": 25, "details": p1_detail},
                "margins":     {"score": p2_score, "max": 25, "details": p2_detail},
                "cashflow":    {"score": p3_score, "max": 25, "details": p3_detail},
                "competitive": {"score": p4_score, "max": 25, "details": p4_detail},
            },
            "strategic": {
                "bonus": strat_bonus,
                "max": 15,
                "details": strat_detail,
                "grade_boost": f"{base_grade}→{effective_grade}" if grade_upgraded else "none",
            },
            "trading_rules": {
                "max_position_pct": gi["max_position_pct"],
                "stop_loss_pct": gi["stop_loss_pct"],
                "conviction_cap": gi["conviction_cap"],
                "buy_allowed": effective_grade in ("A", "B", "C"),
                "hold_through_panic": effective_grade in ("A", "B"),
            },
            "cached": False,
        }

        _cache[symbol] = (now, result)
        upgrade_tag = f" STRATEGIC BOOST {base_grade}→{effective_grade}" if grade_upgraded else ""
        logger.info(
            f"{symbol}: base={base_score} +strat={strat_bonus} → {effective_score} "
            f"grade={effective_grade}{upgrade_tag} "
            f"(rev={p1_score} mar={p2_score} cf={p3_score} comp={p4_score})"
        )
        return result

    except Exception as e:
        logger.warning(f"Health check failed for {symbol}: {e}")
        return {
            "symbol": symbol,
            "score": 50,
            "grade": "C",
            "label": "UNKNOWN",
            "pillars": {},
            "trading_rules": {
                "max_position_pct": 8,
                "stop_loss_pct": 5,
                "conviction_cap": 0.25,
                "buy_allowed": True,
                "hold_through_panic": False,
            },
            "error": str(e),
            "cached": False,
        }


def _crypto_default(symbol: str) -> dict:
    """Crypto — no quarterly financials; automatic grade B."""
    return {
        "symbol": symbol,
        "score": 65,
        "grade": "B",
        "label": "CRYPTO",
        "pillars": {"note": "Crypto — no traditional fundamentals. Auto grade B."},
        "trading_rules": {
            "max_position_pct": 15,
            "stop_loss_pct": 10,
            "conviction_cap": 0.40,
            "buy_allowed": True,
            "hold_through_panic": False,
        },
        "cached": False,
    }


def _etf_default(symbol: str) -> dict:
    """ETFs — diversified by nature; automatic grade B."""
    return {
        "symbol": symbol,
        "score": 70,
        "grade": "B",
        "label": "ETF",
        "pillars": {"note": "ETF — diversified basket. Auto grade B."},
        "trading_rules": {
            "max_position_pct": 20,
            "stop_loss_pct": 7,
            "conviction_cap": 0.40,
            "buy_allowed": True,
            "hold_through_panic": True,
        },
        "cached": False,
    }
