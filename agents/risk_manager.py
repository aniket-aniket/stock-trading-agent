"""
Risk Manager agent — reviews proposed trades against portfolio risk rules.

Pure logic, no Claude API needed. Enforces sector exposure limits, position
sizing, VIX-based conviction adjustments, and macro regime constraints.
"""

import logging
import os
import sys

# Fix Windows console encoding for emoji/unicode output
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from tools.risk_manager import check_position_size, compute_position_size
from tools.broker import get_portfolio
from tools.market_data import get_stock_price

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/trading.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ── Sector classification — dynamic via stock screener ────────────────────────

MAX_SECTOR_EXPOSURE = 0.40   # no sector > 40% of portfolio
MAX_POSITION_PCT = 0.20      # no single position > 20% of portfolio


class RiskManager:
    """Reviews proposed trades against risk rules. No Claude API needed — pure logic."""

    # ── Sector helpers ────────────────────────────────────────────────────────

    def _classify_sector(self, symbol: str) -> str:
        """Classify a symbol into a sector bucket dynamically."""
        from tools.stock_screener import classify_sector
        return classify_sector(symbol)

    def _compute_sector_exposures(self, positions: list, equity: float) -> dict:
        """Compute current sector exposure percentages from portfolio positions.

        Returns dict like {"tech": 0.25, "healthcare": 0.10, ...}
        """
        sector_values: dict[str, float] = {}
        for pos in positions:
            symbol = pos.get("symbol", "")
            sector = self._classify_sector(symbol)
            market_value = pos.get("qty", 0) * pos.get("current_price", 0)
            sector_values[sector] = sector_values.get(sector, 0.0) + market_value

        if equity <= 0:
            return {}

        return {sector: round(value / equity, 4) for sector, value in sector_values.items()}

    # ── Main review method ────────────────────────────────────────────────────

    def review_trades(
        self,
        recommendations: list[dict],
        macro_brief: dict,
        portfolio: dict,
    ) -> list[dict]:
        """Review a list of analyst recommendations and return approved trades.

        Parameters
        ----------
        recommendations : list[dict]
            Each dict has: symbol, action, conviction, reasoning
        macro_brief : dict
            Output of MacroAnalyst.load_brief() — contains macro_snapshot,
            has_alert, alerts, etc.
        portfolio : dict
            Output of get_portfolio() — contains cash, equity, positions

        Returns
        -------
        list[dict]
            Approved trades: symbol, action, qty, conviction, reasoning, risk_notes
        """
        logger.info(f"RiskManager — reviewing {len(recommendations)} recommendations")

        cash = portfolio.get("cash", 0.0)
        equity = portfolio.get("equity", 0.0)
        positions = portfolio.get("positions", [])

        # Pre-compute sector exposures
        sector_exposures = self._compute_sector_exposures(positions, equity)

        # Build quick lookup of current holdings: symbol -> position dict
        holdings = {pos["symbol"]: pos for pos in positions}

        # Extract macro fields
        macro_snapshot = macro_brief.get("macro_snapshot", {})
        has_alert = macro_brief.get("has_alert", False)
        market_regime = macro_snapshot.get("market_regime", "unknown")
        vix = macro_snapshot.get("vix")

        # ── Global VIX gate: reject ALL buys if VIX > 40 ─────────────────
        vix_halt = vix is not None and vix > 40

        approved: list[dict] = []

        for rec in recommendations:
            symbol = rec.get("symbol", "")
            action = rec.get("action", "hold").lower()
            conviction = float(rec.get("conviction", 0.5))
            reasoning = rec.get("reasoning", "")
            risk_notes: list[str] = []

            # Skip holds — nothing to execute
            if action == "hold":
                logger.info(f"RiskManager — {symbol}: HOLD, skipping")
                continue

            # ── BUY logic ─────────────────────────────────────────────────
            if action == "buy":

                # VIX > 40: reject all buys
                if vix_halt:
                    logger.info(f"RiskManager — {symbol}: REJECTED (VIX {vix} > 40, all buys halted)")
                    continue

                # Macro alert: reduce conviction by 50%
                if has_alert:
                    original = conviction
                    conviction *= 0.5
                    risk_notes.append(f"macro alert active, conviction {original:.2f} -> {conviction:.2f}")

                # VIX > 30: reduce conviction by 50%
                if vix is not None and vix > 30:
                    original = conviction
                    conviction *= 0.5
                    risk_notes.append(f"VIX {vix} > 30, conviction {original:.2f} -> {conviction:.2f}")

                # Risk-off regime: cap conviction at 0.3, cap position at 10%
                position_cap = MAX_POSITION_PCT
                if market_regime == "risk_off":
                    if conviction > 0.3:
                        risk_notes.append(f"risk_off regime, conviction capped {conviction:.2f} -> 0.30")
                        conviction = 0.3
                    position_cap = 0.10
                    risk_notes.append("risk_off regime, position cap reduced to 10%")

                # Check cash
                try:
                    price_data = get_stock_price(symbol)
                    price = price_data.get("price", 0.0)
                except Exception as e:
                    logger.error(f"RiskManager — failed to get price for {symbol}: {e}")
                    risk_notes.append(f"price fetch failed: {e}")
                    continue

                if price <= 0:
                    logger.warning(f"RiskManager — {symbol}: invalid price {price}, skipping")
                    continue

                # Check sector exposure
                sector = self._classify_sector(symbol)
                current_sector_pct = sector_exposures.get(sector, 0.0)
                if current_sector_pct >= MAX_SECTOR_EXPOSURE:
                    logger.info(
                        f"RiskManager — {symbol}: REJECTED (sector '{sector}' "
                        f"at {current_sector_pct*100:.1f}% >= {MAX_SECTOR_EXPOSURE*100:.0f}% limit)"
                    )
                    risk_notes.append(f"sector '{sector}' at {current_sector_pct*100:.1f}%, exceeds limit")
                    continue

                # Compute position size
                is_crypto = "/USD" in symbol
                size_result = compute_position_size(
                    price=price,
                    portfolio_equity=equity,
                    conviction=conviction,
                    fractional=is_crypto,
                )
                qty = size_result.get("recommended_qty", 0)
                estimated_cost = size_result.get("estimated_cost", 0.0)

                if qty <= 0:
                    logger.info(f"RiskManager — {symbol}: REJECTED (computed qty=0)")
                    continue

                # Enforce position cap (may be 10% in risk_off instead of default 20%)
                max_dollars = equity * position_cap
                if estimated_cost > max_dollars:
                    if is_crypto:
                        qty = round(max_dollars / price, 6)
                    else:
                        qty = int(max_dollars / price)
                    estimated_cost = qty * price
                    risk_notes.append(f"qty trimmed to fit {position_cap*100:.0f}% position cap")

                if qty <= 0:
                    logger.info(f"RiskManager — {symbol}: REJECTED (qty=0 after position cap trim)")
                    continue

                # Check cash sufficiency
                if estimated_cost > cash:
                    # Try to fit within available cash
                    if is_crypto:
                        qty = round(cash * 0.95 / price, 6)  # leave 5% buffer
                    else:
                        qty = int(cash * 0.95 / price)
                    estimated_cost = qty * price
                    risk_notes.append(f"qty trimmed to fit available cash (${cash:,.2f})")

                if qty <= 0 or estimated_cost > cash:
                    logger.info(f"RiskManager — {symbol}: REJECTED (insufficient cash)")
                    continue

                # Final validation: check_position_size
                check = check_position_size(
                    symbol=symbol,
                    qty=qty,
                    price=price,
                    portfolio_equity=equity,
                )
                if not check.get("allowed", False):
                    reason = check.get("reason", "position size check failed")
                    logger.info(f"RiskManager — {symbol}: REJECTED ({reason})")
                    continue

                risk_notes.append(f"approved: {qty} @ ${price:,.2f} = ${estimated_cost:,.2f}")
                logger.info(f"RiskManager — {symbol}: BUY APPROVED qty={qty} conviction={conviction:.2f}")

                approved.append({
                    "symbol": symbol,
                    "action": "buy",
                    "qty": qty,
                    "conviction": round(conviction, 4),
                    "reasoning": reasoning,
                    "risk_notes": "; ".join(risk_notes),
                })

                # Update running cash balance and sector exposure for subsequent checks
                cash -= estimated_cost
                sector_exposures[sector] = sector_exposures.get(sector, 0.0) + (estimated_cost / equity)

            # ── SELL logic ────────────────────────────────────────────────
            elif action == "sell":

                # Check if we actually hold the position
                if symbol not in holdings:
                    logger.info(f"RiskManager — {symbol}: SELL REJECTED (not held)")
                    continue

                pos = holdings[symbol]
                qty = pos.get("qty", 0)
                unrealized_pnl_pct = pos.get("unrealized_pnl_pct", 0.0)

                if qty <= 0:
                    logger.info(f"RiskManager — {symbol}: SELL REJECTED (zero qty)")
                    continue

                # Stop-loss: >5% unrealized loss — approve immediately
                if unrealized_pnl_pct < -0.05:
                    risk_notes.append(
                        f"stop-loss triggered: unrealized P&L {unrealized_pnl_pct*100:.1f}% (>5% loss)"
                    )
                    logger.info(f"RiskManager — {symbol}: SELL APPROVED (stop-loss)")

                # Overbought: RSI > 70 — approve
                else:
                    # Check if reasoning mentions RSI > 70 or we can verify from data
                    # Trust the analyst's recommendation for overbought sells
                    risk_notes.append("sell approved per analyst recommendation")
                    logger.info(f"RiskManager — {symbol}: SELL APPROVED (analyst recommendation)")

                approved.append({
                    "symbol": symbol,
                    "action": "sell",
                    "qty": qty,
                    "conviction": round(conviction, 4),
                    "reasoning": reasoning,
                    "risk_notes": "; ".join(risk_notes),
                })

        logger.info(
            f"RiskManager — review complete: "
            f"{len(approved)} approved out of {len(recommendations)} recommendations"
        )
        return approved
