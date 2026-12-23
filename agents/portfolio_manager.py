"""
Portfolio Manager (orchestrator) — coordinates all agents in a multi-agent
trading session: macro analysis, sector analysts, risk review, and execution.
"""

import json
import logging
import os
import sys
from datetime import datetime

# Fix Windows console encoding for emoji/unicode output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from agents.macro_analyst import MacroAnalyst
from agents.stock_analyst import analyze as analyze_stocks
from agents.crypto_analyst import analyze as analyze_crypto
from agents.risk_manager import RiskManager
from tools.broker import get_portfolio, place_order, get_order_status, cancel_all_orders
from tools.risk_manager import check_daily_loss
from tools.notifier import notifier
from config.settings import GEMINI_API_KEY, ANTHROPIC_API_KEY, PORTFOLIO_BUDGET

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/trading.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── Watchlists — built dynamically via stock screener ─────────────────────────

def _get_watchlists() -> dict:
    """Build all watchlists dynamically. Returns dict with stocks, etfs, crypto keys."""
    from tools.stock_screener import build_dynamic_watchlist
    try:
        return build_dynamic_watchlist(include_earnings=True)
    except Exception as e:
        logger.warning(f"Dynamic watchlist build failed: {e}")
        from config.instruments import get_all_etf_tickers, CRYPTO_FALLBACK
        return {
            "stocks": [],
            "etfs": get_all_etf_tickers(),
            "crypto": CRYPTO_FALLBACK,
            "earnings": [],
            "all": get_all_etf_tickers() + CRYPTO_FALLBACK,
        }

# Valid session types
_VALID_SESSION_TYPES = {"full", "stocks", "crypto"}


def analyze_commodities(watchlist: list, macro_brief: dict, portfolio: dict) -> list[dict]:
    """Analyze commodity ETFs using the stock analyst (same data pipeline).

    Commodity ETFs (GLD, SLV, USO, SPY, QQQ, DIA) trade like stocks,
    so we reuse analyze_stocks with the commodity watchlist.
    """
    return analyze_stocks(watchlist, macro_brief, portfolio)


class PortfolioManager:
    """Orchestrates multi-agent trading sessions."""

    def __init__(self):
        self.macro_analyst = MacroAnalyst()
        self.risk_manager = RiskManager()

    # ── Session runner ────────────────────────────────────────────────────────

    def run_session(self, session_type: str = "full") -> dict:
        """Run a complete trading session.

        Parameters
        ----------
        session_type : str
            "full"   — stocks + commodities + crypto
            "stocks" — stocks + commodities only
            "crypto" — crypto only

        Returns
        -------
        dict
            Session summary with trades executed, errors, and portfolio state.
        """
        if session_type not in _VALID_SESSION_TYPES:
            raise ValueError(
                f"Invalid session_type '{session_type}'. "
                f"Must be one of: {', '.join(sorted(_VALID_SESSION_TYPES))}"
            )

        session_start = datetime.now()
        session_id = session_start.strftime("%Y%m%d_%H%M%S")
        logger.info(f"PortfolioManager — session {session_id} started (type={session_type})")
        print(f"\n{'='*70}")
        print(f"  TRADING SESSION  |  {session_start.strftime('%Y-%m-%d %H:%M:%S')}  |  type={session_type}")
        print(f"{'='*70}")

        executed_trades: list[dict] = []
        errors: list[str] = []

        try:
            # ── 1. Macro brief ────────────────────────────────────────────
            print("\n[1/6] Loading macro brief...")
            if not MacroAnalyst.is_brief_fresh(max_age_minutes=45):
                print("      Brief is stale (>45 min) — running fresh macro check...")
                try:
                    macro_brief = self.macro_analyst.run_check()
                except Exception as e:
                    logger.error(f"PortfolioManager — fresh macro check failed: {e}")
                    errors.append(f"macro check failed: {e}")
                    print(f"      WARNING: macro check failed ({e}), loading last known brief")
                    macro_brief = MacroAnalyst.load_brief()
            else:
                macro_brief = MacroAnalyst.load_brief()
                print("      Brief is fresh, loaded from disk.")

            regime = macro_brief.get("macro_snapshot", {}).get("market_regime", "unknown")
            vix = macro_brief.get("macro_snapshot", {}).get("vix", "N/A")
            has_alert = macro_brief.get("has_alert", False)
            print(f"      Regime: {regime}  |  VIX: {vix}  |  Alert: {has_alert}")

            # ── 2. Portfolio state ────────────────────────────────────────
            print("\n[2/6] Fetching portfolio...")
            portfolio = get_portfolio()
            cash = portfolio.get("cash", 0.0)
            equity = portfolio.get("equity", 0.0)
            positions = portfolio.get("positions", [])
            print(f"      Equity: ${equity:,.2f}  |  Cash: ${cash:,.2f}  |  Positions: {len(positions)}")

            # ── 3. Daily loss check ───────────────────────────────────────
            print("\n[3/6] Checking daily loss limit...")
            loss_check = check_daily_loss(
                starting_equity=PORTFOLIO_BUDGET,
                current_equity=equity,
            )
            if loss_check.get("breached", False):
                daily_loss_pct = loss_check.get("daily_loss_pct", 0.0)
                print(f"      DAILY LOSS LIMIT BREACHED ({daily_loss_pct:.1f}%) — HALTING SESSION")
                logger.warning(f"PortfolioManager — daily loss limit breached: {daily_loss_pct:.1f}%")
                cancel_all_orders()
                print("      All open orders cancelled.")

                # Send risk alert notification
                try:
                    notifier.send_risk_alert(
                        daily_loss_pct=daily_loss_pct,
                        daily_loss_limit_pct=loss_check.get("max_daily_loss_pct", 2.0),
                    )
                except Exception as e:
                    logger.warning(f"Risk alert notification failed: {e}")

                return {
                    "session_id": session_id,
                    "status": "halted",
                    "reason": f"daily loss limit breached ({daily_loss_pct:.1f}%)",
                    "trades": [],
                    "errors": errors,
                }

            print(f"      OK — daily P&L: {loss_check.get('daily_loss_pct', 0.0):.2f}%")

            # ── 4. Analyst recommendations ────────────────────────────────
            print("\n[4/6] Running analyst agents...")
            all_recommendations: list[dict] = []

            # Build watchlists dynamically
            watchlists = _get_watchlists()
            stock_watchlist = watchlists["stocks"]
            etf_watchlist = watchlists["etfs"]
            crypto_watchlist = watchlists["crypto"]

            if session_type in ("full", "stocks"):
                # Stock analyst (dynamically screened from S&P 500)
                print(f"      Stock analyst: {len(stock_watchlist)} tickers...")
                try:
                    stock_recs = analyze_stocks(stock_watchlist, macro_brief, portfolio)
                    all_recommendations.extend(stock_recs)
                    print(f"      -> {len(stock_recs)} stock recommendations")
                except Exception as e:
                    logger.error(f"PortfolioManager — stock analyst failed: {e}")
                    errors.append(f"stock analyst failed: {e}")
                    print(f"      -> ERROR: {e}")

                # Commodity/ETF analyst
                print(f"      ETF analyst: {len(etf_watchlist)} tickers...")
                try:
                    commodity_recs = analyze_commodities(etf_watchlist, macro_brief, portfolio)
                    all_recommendations.extend(commodity_recs)
                    print(f"      -> {len(commodity_recs)} ETF recommendations")
                except Exception as e:
                    logger.error(f"PortfolioManager — ETF analyst failed: {e}")
                    errors.append(f"ETF analyst failed: {e}")
                    print(f"      -> ERROR: {e}")

            if session_type in ("full", "crypto"):
                # Crypto analyst
                print(f"      Crypto analyst: {len(crypto_watchlist)} tickers...")
                try:
                    crypto_recs = analyze_crypto(crypto_watchlist, macro_brief, portfolio)
                    all_recommendations.extend(crypto_recs)
                    print(f"      -> {len(crypto_recs)} crypto recommendations")
                except Exception as e:
                    logger.error(f"PortfolioManager — crypto analyst failed: {e}")
                    errors.append(f"crypto analyst failed: {e}")
                    print(f"      -> ERROR: {e}")

            print(f"\n      Total recommendations: {len(all_recommendations)}")

            if not all_recommendations:
                print("      No recommendations from analysts — nothing to review.")
                logger.info("PortfolioManager — no recommendations received, session complete")
                self._print_summary(session_id, session_start, executed_trades, portfolio)
                return {
                    "session_id": session_id,
                    "status": "complete",
                    "reason": "no recommendations",
                    "trades": [],
                    "errors": errors,
                }

            # ── 5. Risk review ────────────────────────────────────────────
            print("\n[5/6] Risk manager reviewing trades...")
            approved_trades = self.risk_manager.review_trades(
                recommendations=all_recommendations,
                macro_brief=macro_brief,
                portfolio=portfolio,
            )
            print(f"      Approved: {len(approved_trades)} / {len(all_recommendations)}")

            if not approved_trades:
                print("      No trades approved by risk manager.")
                logger.info("PortfolioManager — all trades rejected by risk manager")
                self._print_summary(session_id, session_start, executed_trades, portfolio)
                return {
                    "session_id": session_id,
                    "status": "complete",
                    "reason": "all trades rejected by risk manager",
                    "trades": [],
                    "errors": errors,
                }

            # ── 6. Execute approved trades ────────────────────────────────
            print(f"\n[6/6] Executing {len(approved_trades)} approved trades...")
            for trade in approved_trades:
                symbol = trade["symbol"]
                action = trade["action"]
                qty = trade["qty"]
                conviction = trade["conviction"]
                risk_notes = trade.get("risk_notes", "")

                print(f"\n      >> {action.upper()} {symbol}  qty={qty}  conviction={conviction:.2f}")
                if risk_notes:
                    print(f"         risk: {risk_notes}")

                try:
                    order = place_order(symbol=symbol, qty=qty, side=action)
                    order_id = order.get("order_id", "")
                    status = order.get("status", "unknown")

                    # Check fill status
                    if order_id:
                        try:
                            fill_info = get_order_status(order_id)
                            status = fill_info.get("status", status)
                            filled_price = fill_info.get("filled_avg_price", "N/A")
                        except Exception:
                            filled_price = "N/A"
                    else:
                        filled_price = "N/A"

                    print(f"         FILLED: order_id={order_id}  status={status}  price={filled_price}")
                    logger.info(
                        f"PortfolioManager — executed {action} {symbol} "
                        f"qty={qty} order_id={order_id} status={status}"
                    )

                    executed_trades.append({
                        "symbol": symbol,
                        "action": action,
                        "qty": qty,
                        "conviction": conviction,
                        "order_id": order_id,
                        "status": status,
                        "filled_price": filled_price,
                        "risk_notes": risk_notes,
                    })

                    # Send trade notification
                    try:
                        portfolio_now = get_portfolio()
                        notifier.send_trade(
                            side=action,
                            symbol=symbol,
                            qty=qty,
                            price=float(filled_price) if filled_price != "N/A" else 0.0,
                            portfolio_equity=portfolio_now.get("equity", equity),
                            cash_remaining=portfolio_now.get("cash") if action == "buy" else None,
                        )
                    except Exception as exc:
                        logger.warning(f"Trade notification failed for {symbol}: {exc}")

                except Exception as e:
                    logger.error(f"PortfolioManager — order failed for {symbol}: {e}")
                    errors.append(f"order failed for {symbol}: {e}")
                    print(f"         FAILED: {e}")

            # ── Summary ───────────────────────────────────────────────────
            portfolio_final = get_portfolio()
            self._print_summary(session_id, session_start, executed_trades, portfolio_final)

            # Session summary notification
            buys = sum(1 for t in executed_trades if t["action"] == "buy")
            sells = sum(1 for t in executed_trades if t["action"] == "sell")
            net_pnl = portfolio_final.get("equity", 0.0) - PORTFOLIO_BUDGET
            try:
                notifier.send_session_summary(
                    date=session_start.strftime("%Y-%m-%d"),
                    total_trades=len(executed_trades),
                    buys=buys,
                    sells=sells,
                    net_pnl=net_pnl,
                    portfolio_value=portfolio_final.get("equity", 0.0),
                )
            except Exception as exc:
                logger.warning(f"Session summary notification failed: {exc}")

            return {
                "session_id": session_id,
                "status": "complete",
                "trades": executed_trades,
                "errors": errors,
                "portfolio": portfolio_final,
            }

        except Exception as e:
            logger.exception(f"PortfolioManager — session {session_id} crashed: {e}")
            errors.append(f"session crashed: {e}")
            print(f"\n  SESSION ERROR: {e}")
            return {
                "session_id": session_id,
                "status": "error",
                "trades": executed_trades,
                "errors": errors,
            }

    # ── Summary printer ───────────────────────────────────────────────────────

    def _print_summary(
        self,
        session_id: str,
        session_start: datetime,
        executed_trades: list[dict],
        portfolio: dict,
    ) -> None:
        """Print a formatted session summary table."""
        elapsed = (datetime.now() - session_start).total_seconds()
        equity = portfolio.get("equity", 0.0)
        cash = portfolio.get("cash", 0.0)
        positions = portfolio.get("positions", [])

        print(f"\n{'='*70}")
        print(f"  SESSION SUMMARY  |  {session_id}")
        print(f"{'='*70}")
        print(f"  Duration:    {elapsed:.1f}s")
        print(f"  Equity:      ${equity:,.2f}")
        print(f"  Cash:        ${cash:,.2f}")
        print(f"  Positions:   {len(positions)}")
        print(f"  Net P&L:     ${equity - PORTFOLIO_BUDGET:+,.2f}")

        if executed_trades:
            print(f"\n  {'Symbol':<12} {'Action':<8} {'Qty':>10} {'Price':>12} {'Status':<10} {'Conviction':>10}")
            print(f"  {'-'*12} {'-'*8} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")
            for t in executed_trades:
                price_str = f"${float(t['filled_price']):,.2f}" if t["filled_price"] != "N/A" else "N/A"
                print(
                    f"  {t['symbol']:<12} {t['action'].upper():<8} "
                    f"{t['qty']:>10g} {price_str:>12} "
                    f"{t['status']:<10} {t['conviction']:>10.2f}"
                )
        else:
            print("\n  No trades executed.")

        if positions:
            print(f"\n  {'--- Current Positions ---':^70}")
            print(f"  {'Symbol':<12} {'Qty':>10} {'Entry':>12} {'Current':>12} {'P&L':>12} {'P&L %':>8}")
            print(f"  {'-'*12} {'-'*10} {'-'*12} {'-'*12} {'-'*12} {'-'*8}")
            for p in positions:
                print(
                    f"  {p['symbol']:<12} {p['qty']:>10g} "
                    f"${p['avg_entry']:>10,.2f} ${p['current_price']:>10,.2f} "
                    f"${p['unrealized_pnl']:>10,.2f} {p['unrealized_pnl_pct']*100:>7.1f}%"
                )

        print(f"{'='*70}\n")


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a multi-agent trading session")
    parser.add_argument(
        "--type",
        choices=sorted(_VALID_SESSION_TYPES),
        default="full",
        help="Session type: full (stocks+commodities+crypto), stocks, or crypto",
    )
    args = parser.parse_args()

    print(f"Starting PortfolioManager session (type={args.type})...")
    api_key = GEMINI_API_KEY or ANTHROPIC_API_KEY
    if not api_key:
        print("WARNING: GEMINI_API_KEY not set — analyst agents will return empty recommendations")

    pm = PortfolioManager()
    result = pm.run_session(session_type=args.type)

    # Write session result to logs
    os.makedirs("logs", exist_ok=True)
    session_log = f"logs/session_{result.get('session_id', 'unknown')}.json"
    try:
        with open(session_log, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str, ensure_ascii=False)
        print(f"Session log saved to {session_log}")
    except Exception as e:
        print(f"Failed to save session log: {e}")
