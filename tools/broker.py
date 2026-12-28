"""
Broker tools — Alpaca paper trading execution and portfolio management.

Uses MockBroker when ALPACA_API_KEY is not configured, so the app works
without real Alpaca credentials.
"""

import uuid
import logging
import time as _time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from config.settings import ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL, PORTFOLIO_BUDGET
from tools.local_portfolio import record_trade, sync_from_broker, load_state
from tools.price_data import drop_missing_closes

logger = logging.getLogger(__name__)


def _to_alpaca_symbol(symbol: str) -> str:
    """Ensure crypto symbols use Alpaca order format (BTC/USD, not BTC-USD or BTCUSD)."""
    symbol = symbol.upper()
    if "/" in symbol:
        return symbol
    if "-USD" in symbol:
        return symbol.replace("-", "/")
    # Alpaca lists crypto positions as BTCUSD. US stock tickers have at most 5 letters.
    if symbol.endswith("USD") and len(symbol) >= 6:
        return f"{symbol[:-3]}/USD"
    return symbol


def is_crypto(symbol: str) -> bool:
    """Return True if the symbol looks like a crypto pair."""
    return "/USD" in _to_alpaca_symbol(symbol)


# ── Mock Broker ────────────────────────────────────────────────────────────────

class MockBroker:
    """
    In-memory paper trading broker that simulates Alpaca without real API keys.

    Maintains:
    - Cash balance (starts at PORTFOLIO_BUDGET)
    - Positions dict: {symbol: {qty, avg_entry, current_price}}
    - Orders list for order history
    """

    def __init__(self, starting_cash: float = None):
        self.cash = float(starting_cash or PORTFOLIO_BUDGET)
        self._starting_cash = self.cash
        self.positions: dict = {}   # symbol -> {qty, avg_entry, current_price}
        self.orders: dict = {}      # order_id -> order dict
        logger.info(f"MockBroker initialised with ${self.cash:,.2f} cash")

    # ── Price helper ──────────────────────────────────────────────────────────

    def _get_current_price(self, symbol: str) -> float:
        """Fetch live price from yfinance for realistic simulation."""
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            info = ticker.info or {}
            price = info.get("currentPrice") or info.get("regularMarketPrice")
            if price is None:
                hist = drop_missing_closes(ticker.history(period="2d"))
                if not hist.empty:
                    price = float(hist["Close"].iloc[-1])
            return float(price) if price else 100.0  # fallback
        except Exception:
            # Use last known price or a placeholder
            if symbol in self.positions:
                return self.positions[symbol]["current_price"]
            return 100.0

    def _refresh_prices(self):
        """Update current_price for all open positions."""
        for symbol in self.positions:
            self.positions[symbol]["current_price"] = self._get_current_price(symbol)

    # ── Portfolio ─────────────────────────────────────────────────────────────

    def get_account(self):
        self._refresh_prices()
        positions_value = sum(
            p["qty"] * p["current_price"] for p in self.positions.values()
        )
        equity = self.cash + positions_value

        class _Account:
            pass

        acct = _Account()
        acct.cash = str(self.cash)
        acct.equity = str(equity)
        acct.buying_power = str(self.cash)   # simplified: no margin
        return acct

    def list_positions(self):
        self._refresh_prices()
        result = []
        for symbol, pos in self.positions.items():
            if pos["qty"] <= 0:
                continue

            class _Position:
                pass

            p = _Position()
            p.symbol = symbol
            p.qty = str(pos["qty"])
            p.avg_entry_price = str(pos["avg_entry"])
            p.current_price = str(pos["current_price"])
            unrealized_pl = pos["qty"] * (pos["current_price"] - pos["avg_entry"])
            p.unrealized_pl = str(round(unrealized_pl, 2))
            p.unrealized_plpc = str(
                round((pos["current_price"] - pos["avg_entry"]) / pos["avg_entry"], 6)
            )
            result.append(p)
        return result

    # ── Orders ────────────────────────────────────────────────────────────────

    def submit_order(self, symbol: str, qty, side: str, type: str = "market",
                     time_in_force: str = "day", limit_price=None):
        qty = float(qty)
        order_id = str(uuid.uuid4())
        price = self._get_current_price(symbol)
        cost = qty * price

        if side == "buy":
            if cost > self.cash:
                raise ValueError(
                    f"Insufficient cash: need ${cost:,.2f}, have ${self.cash:,.2f}"
                )
            self.cash -= cost
            if symbol in self.positions:
                existing = self.positions[symbol]
                total_qty = existing["qty"] + qty
                avg_entry = (existing["qty"] * existing["avg_entry"] + qty * price) / total_qty
                existing["qty"] = total_qty
                existing["avg_entry"] = avg_entry
                existing["current_price"] = price
            else:
                self.positions[symbol] = {
                    "qty": qty,
                    "avg_entry": price,
                    "current_price": price,
                }

        elif side == "sell":
            if symbol not in self.positions or self.positions[symbol]["qty"] < qty:
                held = self.positions.get(symbol, {}).get("qty", 0)
                raise ValueError(
                    f"Cannot sell {qty} {symbol}: only holding {held}"
                )
            self.positions[symbol]["qty"] -= qty
            self.cash += qty * price
            if self.positions[symbol]["qty"] == 0:
                del self.positions[symbol]

        order = {
            "id": order_id,
            "symbol": symbol,
            "qty": str(qty),
            "side": side,
            "type": type,
            "status": "filled",
            "filled_qty": str(qty),
            "filled_avg_price": str(price),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.orders[order_id] = order

        class _Order:
            pass

        o = _Order()
        for k, v in order.items():
            setattr(o, k, v)
        logger.info(f"MockBroker order: {side} {qty} {symbol} @ ${price:.2f}")
        return o

    def get_order(self, order_id: str):
        if order_id not in self.orders:
            raise ValueError(f"Order {order_id} not found")
        order = self.orders[order_id]

        class _Order:
            pass

        o = _Order()
        for k, v in order.items():
            setattr(o, k, v)
        return o

    def list_orders(self, status: str = "open", limit: int = 500):
        # In mock mode, all orders are instantly filled — none are ever waiting
        return []

    def cancel_all_orders(self):
        # In mock mode, all orders are instantly filled — nothing to cancel
        logger.info("MockBroker: cancel_all_orders called (no open orders in mock mode)")

    def reset(self, starting_cash: float = None):
        """Reset to initial state (useful for tests)."""
        self.cash = float(starting_cash or self._starting_cash)
        self.positions.clear()
        self.orders.clear()


# ── Broker singleton ───────────────────────────────────────────────────────────

def _build_broker():
    """Return real Alpaca API or MockBroker depending on env vars."""
    if ALPACA_API_KEY:
        try:
            import alpaca_trade_api as tradeapi
            api = tradeapi.REST(ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL)
            logger.info("Using real Alpaca broker")
            return api, False
        except Exception as e:
            logger.warning(f"Alpaca init failed ({e}), falling back to MockBroker")

    logger.info("ALPACA_API_KEY not set — using MockBroker (paper trading simulation)")
    return MockBroker(), True


_broker, _is_mock = _build_broker()


def get_broker() -> object:
    """Return the active broker instance (Alpaca or Mock)."""
    return _broker


def is_mock_mode() -> bool:
    return _is_mock


# ── Public tool functions ──────────────────────────────────────────────────────

def _same_symbol_key(symbol: str) -> str:
    """BTC/USD, BTC-USD and BTCUSD are the same asset; Alpaca uses more than one form."""
    return symbol.upper().replace("/", "").replace("-USD", "USD")


def _list_open_orders() -> list:
    # Alpaca can keep listing an order as open briefly after it is cancelled.
    return [
        o for o in _broker.list_orders(status="open", limit=500)
        if o.status not in ("canceled", "cancelled", "expired", "rejected", "filled")
    ]


def get_open_orders() -> list[dict]:
    """Orders accepted by the broker but not yet filled (e.g. placed while the market is closed)."""
    return [
        {
            "order_id": o.id,
            "symbol": _to_alpaca_symbol(o.symbol),
            "side": o.side,
            "qty": float(o.qty or 0),
            "filled_qty": float(o.filled_qty or 0),
            "status": o.status,
        }
        for o in _list_open_orders()
    ]


def symbols_sold_today() -> set[str]:
    """Symbols with a sell order sent today (US Eastern) that was not cancelled or rejected."""
    eastern = ZoneInfo("America/New_York")
    today = datetime.now(eastern).date()
    return {
        _to_alpaca_symbol(o.symbol) for o in _broker.list_orders(status="all", limit=500)
        if o.side == "sell" and o.status not in ("canceled", "cancelled", "expired", "rejected")
        and o.submitted_at.astimezone(eastern).date() == today
    }


def get_portfolio() -> dict:
    """Return current portfolio: cash, positions, and total equity."""
    account = _broker.get_account()
    positions = _broker.list_positions()
    result = {
        "mode": "mock" if _is_mock else "alpaca",
        "cash": round(float(account.cash), 2),
        "equity": round(float(account.equity), 2),
        "buying_power": round(float(account.buying_power), 2),
        "positions": [
            {
                "symbol": _to_alpaca_symbol(p.symbol),
                "qty": float(p.qty),
                "avg_entry": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "unrealized_pnl": float(p.unrealized_pl),
                "unrealized_pnl_pct": float(p.unrealized_plpc),
            }
            for p in positions
        ],
    }
    # Keep local portfolio state in sync
    try:
        sync_from_broker(result)
    except Exception as e:
        logger.warning(f"Local portfolio sync failed: {e}")
    # Left out (not shown as empty) if the lookup fails, so "unknown" never reads as "none"
    try:
        result["open_orders"] = get_open_orders()
    except Exception as e:
        logger.warning(f"Could not list open orders: {e}")
    return result


def _check_enough_to_sell(symbol: str, qty: float) -> None:
    """Selling more than is held would open a short position, a bet against the stock."""
    held = sum(float(p.qty) for p in _broker.list_positions()
               if _same_symbol_key(p.symbol) == _same_symbol_key(symbol))
    if held <= 0:
        raise ValueError(f"Not placed: you do not hold any {symbol}, so there is nothing to sell.")
    if qty > held + 1e-9:
        raise ValueError(f"Not placed: cannot sell {qty} {symbol}, only {held} held. Sell {held} or less.")


def place_order(symbol: str, qty: float, side: str, order_type: str = "market") -> dict:
    """
    Place a buy or sell order.
    side: 'buy' | 'sell'
    order_type: 'market' | 'limit'

    Raises ValueError if an order for the same symbol and side is already waiting,
    or if a sell is for more than is held.
    """
    alpaca_symbol = _to_alpaca_symbol(symbol)
    # Checked here rather than left to the agent: orders placed while the market is
    # closed wait for the open, so a second run would otherwise trade twice.
    for waiting in get_open_orders():
        if waiting["side"] == side and _same_symbol_key(waiting["symbol"]) == _same_symbol_key(symbol):
            raise ValueError(
                f"Not placed: a {side} order for {waiting['qty']:g} {waiting['symbol']} is already "
                f"waiting to fill (order {waiting['order_id']}). Leave it in place; do not cancel and re-place it."
            )
    if side == "sell":
        _check_enough_to_sell(symbol, qty)
    # Crypto uses 'gtc' (good-til-cancelled), stocks use 'day'
    tif = "gtc" if is_crypto(symbol) else "day"
    order = _broker.submit_order(
        symbol=alpaca_symbol,
        qty=qty,
        side=side,
        type=order_type,
        time_in_force=tif,
    )

    # Wait for fill — Alpaca market orders return 'pending_new' immediately.
    # Poll up to 10 seconds for the fill so we can persist and notify.
    filled_price = 0.0
    try:
        filled_price = float(getattr(order, "filled_avg_price", 0) or 0)
        if filled_price == 0 and not _is_mock:
            # Real Alpaca: poll for fill (market orders typically fill in <2s)
            for _ in range(20):  # 20 x 0.5s = 10s max
                _time.sleep(0.5)
                try:
                    updated = _broker.get_order(order.id)
                    status = getattr(updated, "status", "")
                    if status == "filled":
                        filled_price = float(getattr(updated, "filled_avg_price", 0) or 0)
                        order = updated  # update order object for return value
                        break
                    elif status in ("cancelled", "expired", "rejected"):
                        logger.warning(f"Order {order.id} ended with status: {status}")
                        break
                except Exception:
                    pass
            if filled_price == 0:
                logger.warning(f"Order {order.id} not filled after 10s — notification skipped")
    except Exception as e:
        logger.warning(f"Fill polling failed: {e}")

    # Auto-persist to local portfolio state
    try:
        if filled_price > 0:
            record_trade(symbol=alpaca_symbol, side=side, qty=qty, price=filled_price)
    except Exception as e:
        logger.warning(f"Local portfolio update failed: {e}")

    # Send Telegram notification for every trade
    try:
        if filled_price > 0:
            from tools.notifier import notifier
            state = load_state()
            positions_value = sum(
                p["qty"] * p.get("current_price", p["avg_entry"])
                for p in state.get("positions", {}).values()
            )
            portfolio_equity = state.get("cash", 0) + positions_value

            if side == "buy":
                notifier.send_trade(
                    side=side,
                    symbol=alpaca_symbol,
                    qty=qty,
                    price=filled_price,
                    portfolio_equity=portfolio_equity,
                    cash_remaining=state.get("cash", 0),
                )
            else:
                # Calculate P&L for sell
                pnl = None
                pnl_pct = None
                # We can't get avg_entry after the position is removed,
                # so estimate from trade history
                try:
                    history = state.get("trade_history", [])
                    # Find the most recent buy for this symbol
                    for t in reversed(history):
                        if t["symbol"] == alpaca_symbol and t["side"] == "buy":
                            entry_price = t["price"]
                            pnl = qty * (filled_price - entry_price)
                            pnl_pct = ((filled_price - entry_price) / entry_price) * 100
                            break
                except Exception:
                    pass

                notifier.send_trade(
                    side=side,
                    symbol=alpaca_symbol,
                    qty=qty,
                    price=filled_price,
                    portfolio_equity=portfolio_equity,
                    pnl=pnl,
                    pnl_pct=pnl_pct,
                )
            logger.info(f"Trade notification sent: {side} {qty} {alpaca_symbol} @ ${filled_price:.2f}")
    except Exception as e:
        logger.warning(f"Trade notification failed: {e}")

    return {
        "order_id": order.id,
        "symbol": order.symbol,
        "qty": order.qty,
        "side": order.side,
        "status": order.status,
    }


def get_order_status(order_id: str) -> dict:
    """Check status of a placed order."""
    order = _broker.get_order(order_id)
    return {
        "order_id": order.id,
        "status": order.status,
        "filled_qty": order.filled_qty,
        "filled_avg_price": order.filled_avg_price,
    }


def cancel_open_buys() -> dict:
    """Cancel waiting buy orders only. Waiting sells are kept: they are usually stop-losses."""
    cancelled, kept = [], []
    for order in _list_open_orders():
        if order.side == "buy":
            _broker.cancel_order(order.id)
            cancelled.append(order.symbol)
        else:
            kept.append(order.symbol)
    return {"cancelled_buys": cancelled, "kept_sells": kept}


def cancel_all_orders() -> str:
    """Cancel all open orders (used during risk management)."""
    _broker.cancel_all_orders()
    return "All open orders cancelled."
