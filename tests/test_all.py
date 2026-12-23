"""
Comprehensive test suite for the stock-trading-agent.

Covers:
- Market data: get_stock_price, get_technical_indicators, get_news_headlines
- MockBroker: buy, sell, portfolio checks, error handling
- Risk manager: position sizing, daily loss checks
- Integration: broker module public API (place_order, get_portfolio, etc.)
- Agent: tool dispatcher, demo mode flow
"""

import sys
import os
import json
import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Force mock mode for all tests by blanking Alpaca keys before any import
os.environ["ALPACA_API_KEY"] = ""
os.environ["ALPACA_SECRET_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""  # don't hit real APIs in tests


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def fresh_mock_broker(cash: float = 5000.0):
    """Return a brand-new MockBroker with a given starting cash."""
    from tools.broker import MockBroker
    return MockBroker(starting_cash=cash)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Market Data Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMarketData:

    def test_get_stock_price_aapl(self):
        from tools.market_data import get_stock_price
        result = get_stock_price("AAPL")
        assert isinstance(result, dict), "Result should be a dict"
        assert result["symbol"] == "AAPL"
        # Price should be a positive float or None (market may be closed)
        if result.get("price") is not None:
            assert float(result["price"]) > 0, "Price should be positive"

    def test_get_stock_price_msft(self):
        from tools.market_data import get_stock_price
        result = get_stock_price("MSFT")
        assert result["symbol"] == "MSFT"
        assert "price" in result

    def test_get_stock_price_invalid_symbol(self):
        from tools.market_data import get_stock_price
        result = get_stock_price("ZZZZZINVALID9999")
        assert isinstance(result, dict)
        # Should either return None price or an error key — must not raise
        assert "symbol" in result

    def test_get_stock_price_returns_expected_keys(self):
        from tools.market_data import get_stock_price
        result = get_stock_price("AAPL")
        expected_keys = {"symbol", "price", "change_pct", "volume", "market_cap",
                         "pe_ratio", "52w_high", "52w_low"}
        # All expected keys should be present (values may be None)
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"

    def test_get_technical_indicators_aapl(self):
        from tools.market_data import get_technical_indicators
        result = get_technical_indicators("AAPL", period="3mo")
        assert isinstance(result, dict)
        assert result["symbol"] == "AAPL"
        if "error" not in result:
            assert "rsi_14" in result
            assert "macd" in result
            assert "sma_20" in result
            assert "sma_50" in result
            assert "current_price" in result
            rsi = result["rsi_14"]
            assert 0 <= rsi <= 100, f"RSI {rsi} should be 0-100"

    def test_get_technical_indicators_msft(self):
        from tools.market_data import get_technical_indicators
        result = get_technical_indicators("MSFT", period="6mo")
        assert result["symbol"] == "MSFT"
        if "error" not in result:
            assert result["current_price"] > 0

    def test_get_technical_indicators_ignores_missing_latest_close(self):
        import pandas as pd
        from unittest.mock import patch
        from tools.market_data import get_technical_indicators
        closes = [100 + (i % 7) for i in range(60)] + [float("nan")]
        with patch("tools.market_data.yf.download", return_value=pd.DataFrame({"Close": closes})):
            result = get_technical_indicators("TEST")
        assert 0 <= result["rsi_14"] <= 100
        assert result["current_price"] == closes[-2]

    def test_get_technical_indicators_invalid_symbol(self):
        from tools.market_data import get_technical_indicators
        result = get_technical_indicators("ZZZZZINVALID9999")
        assert isinstance(result, dict)
        # Should return an error, not raise
        assert "symbol" in result

    def test_get_news_headlines_aapl(self):
        from tools.market_data import get_news_headlines
        result = get_news_headlines("AAPL")
        assert isinstance(result, list)
        # May return 0 items if market is closed or API is rate-limited
        for item in result:
            assert isinstance(item, dict)

    def test_get_news_headlines_has_title_key(self):
        from tools.market_data import get_news_headlines
        result = get_news_headlines("MSFT")
        for item in result:
            if "error" not in item:
                assert "title" in item

    def test_get_news_headlines_invalid_symbol(self):
        from tools.market_data import get_news_headlines
        result = get_news_headlines("ZZZZZINVALID9999")
        assert isinstance(result, list)


# ─────────────────────────────────────────────────────────────────────────────
# 2. MockBroker Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMockBroker:

    def test_initial_cash(self):
        broker = fresh_mock_broker(5000)
        account = broker.get_account()
        assert float(account.cash) == pytest.approx(5000.0)

    def test_initial_equity_equals_cash(self):
        broker = fresh_mock_broker(5000)
        account = broker.get_account()
        # No positions → equity == cash
        assert float(account.equity) == pytest.approx(5000.0)

    def test_initial_positions_empty(self):
        broker = fresh_mock_broker(5000)
        positions = broker.list_positions()
        assert positions == []

    def test_buy_reduces_cash(self):
        broker = fresh_mock_broker(5000)
        # Directly set a fixed price so test is deterministic
        broker.positions["TEST"] = {"qty": 0, "avg_entry": 100.0, "current_price": 100.0}
        del broker.positions["TEST"]

        # Patch _get_current_price to avoid network call
        broker._get_current_price = lambda symbol: 100.0

        broker.submit_order("TEST", qty=5, side="buy", type="market", time_in_force="day")
        assert float(broker.cash) == pytest.approx(4500.0)

    def test_buy_creates_position(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=5, side="buy")
        assert "TEST" in broker.positions
        assert broker.positions["TEST"]["qty"] == 5

    def test_sell_increases_cash(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=5, side="buy")
        broker._get_current_price = lambda symbol: 110.0  # price went up
        broker.submit_order("TEST", qty=5, side="sell")
        # Started with 5000, bought 5@100=500, sold 5@110=550 → 5050
        assert float(broker.cash) == pytest.approx(5050.0)

    def test_sell_removes_position_when_fully_sold(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=3, side="buy")
        broker.submit_order("TEST", qty=3, side="sell")
        assert "TEST" not in broker.positions

    def test_partial_sell_leaves_position(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=5, side="buy")
        broker.submit_order("TEST", qty=2, side="sell")
        assert "TEST" in broker.positions
        assert broker.positions["TEST"]["qty"] == 3

    def test_buy_insufficient_cash_raises(self):
        broker = fresh_mock_broker(100)
        broker._get_current_price = lambda symbol: 200.0
        with pytest.raises(ValueError, match="Insufficient cash"):
            broker.submit_order("TEST", qty=5, side="buy")

    def test_sell_without_position_raises(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        with pytest.raises(ValueError, match="Cannot sell"):
            broker.submit_order("TEST", qty=1, side="sell")

    def test_sell_more_than_held_raises(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=3, side="buy")
        with pytest.raises(ValueError, match="Cannot sell"):
            broker.submit_order("TEST", qty=5, side="sell")

    def test_order_id_returned(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        order = broker.submit_order("TEST", qty=1, side="buy")
        assert hasattr(order, "id")
        assert len(order.id) > 0

    def test_get_order_by_id(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        order = broker.submit_order("TEST", qty=1, side="buy")
        retrieved = broker.get_order(order.id)
        assert retrieved.id == order.id
        assert retrieved.symbol == "TEST"
        assert retrieved.status == "filled"

    def test_get_order_invalid_id_raises(self):
        broker = fresh_mock_broker(5000)
        with pytest.raises(ValueError, match="not found"):
            broker.get_order("nonexistent-id")

    def test_list_positions_after_buy(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 150.0
        broker.submit_order("AAPL", qty=2, side="buy")
        positions = broker.list_positions()
        assert len(positions) == 1
        assert positions[0].symbol == "AAPL"
        assert float(positions[0].qty) == 2.0

    def test_unrealized_pnl_positive(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=10, side="buy")
        # Simulate price increase
        broker.positions["TEST"]["current_price"] = 120.0
        broker._get_current_price = lambda symbol: 120.0
        positions = broker.list_positions()
        pnl = float(positions[0].unrealized_pl)
        assert pnl == pytest.approx(200.0)  # 10 shares * $20 gain

    def test_unrealized_pnl_negative(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=10, side="buy")
        broker.positions["TEST"]["current_price"] = 80.0
        broker._get_current_price = lambda symbol: 80.0
        positions = broker.list_positions()
        pnl = float(positions[0].unrealized_pl)
        assert pnl == pytest.approx(-200.0)  # 10 shares * -$20

    def test_cancel_all_orders_does_not_raise(self):
        broker = fresh_mock_broker(5000)
        broker.cancel_all_orders()  # should not raise

    def test_avg_entry_price_blended_on_multiple_buys(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=2, side="buy")  # 2 @ 100
        broker._get_current_price = lambda symbol: 150.0
        broker.submit_order("TEST", qty=2, side="buy")  # 2 @ 150
        # avg = (2*100 + 2*150) / 4 = 125
        assert broker.positions["TEST"]["avg_entry"] == pytest.approx(125.0)
        assert broker.positions["TEST"]["qty"] == 4.0

    def test_reset_restores_initial_state(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=5, side="buy")
        broker.reset()
        assert float(broker.cash) == pytest.approx(5000.0)
        assert broker.positions == {}
        assert broker.orders == {}

    def test_equity_includes_position_value(self):
        broker = fresh_mock_broker(5000)
        broker._get_current_price = lambda symbol: 100.0
        broker.submit_order("TEST", qty=10, side="buy")  # 1000 spent
        broker.positions["TEST"]["current_price"] = 120.0
        broker._get_current_price = lambda symbol: 120.0
        account = broker.get_account()
        # cash = 4000, positions = 10*120=1200, equity = 5200
        assert float(account.equity) == pytest.approx(5200.0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Broker Module Public API Tests (uses module-level _broker singleton)
# ─────────────────────────────────────────────────────────────────────────────

class TestBrokerPublicAPI:

    def setup_method(self):
        """Reset mock broker before each test."""
        import tools.broker as broker_mod
        if broker_mod._is_mock:
            broker_mod._broker.reset()

    def test_is_mock_mode(self):
        import tools.broker as broker_mod
        assert broker_mod._is_mock is True, "Should be in mock mode (no ALPACA_API_KEY)"

    def test_get_portfolio_structure(self):
        from tools.broker import get_portfolio
        portfolio = get_portfolio()
        assert "cash" in portfolio
        assert "equity" in portfolio
        assert "buying_power" in portfolio
        assert "positions" in portfolio
        assert isinstance(portfolio["positions"], list)
        assert portfolio["mode"] == "mock"

    def test_get_portfolio_initial_cash(self):
        from tools.broker import get_portfolio
        portfolio = get_portfolio()
        assert portfolio["cash"] == pytest.approx(5000.0, abs=1.0)

    def test_place_order_buy(self):
        import tools.broker as broker_mod
        broker_mod._broker._get_current_price = lambda symbol: 100.0
        from tools.broker import place_order
        order = place_order("TEST", qty=2, side="buy")
        assert order["symbol"] == "TEST"
        assert order["side"] == "buy"
        assert order["status"] == "filled"
        assert "order_id" in order

    def test_place_order_sell(self):
        import tools.broker as broker_mod
        broker_mod._broker._get_current_price = lambda symbol: 100.0
        from tools.broker import place_order
        place_order("TEST", qty=3, side="buy")
        order = place_order("TEST", qty=3, side="sell")
        assert order["side"] == "sell"
        assert order["status"] == "filled"

    def test_get_order_status(self):
        import tools.broker as broker_mod
        broker_mod._broker._get_current_price = lambda symbol: 100.0
        from tools.broker import place_order, get_order_status
        order = place_order("TEST", qty=1, side="buy")
        status = get_order_status(order["order_id"])
        assert status["order_id"] == order["order_id"]
        assert status["status"] == "filled"

    def test_cancel_all_orders(self):
        from tools.broker import cancel_all_orders
        result = cancel_all_orders()
        assert "cancelled" in result.lower()

    def test_portfolio_reflects_buy(self):
        import tools.broker as broker_mod
        broker_mod._broker._get_current_price = lambda symbol: 200.0
        from tools.broker import place_order, get_portfolio
        place_order("AAPL", qty=5, side="buy")
        portfolio = get_portfolio()
        symbols = [p["symbol"] for p in portfolio["positions"]]
        assert "AAPL" in symbols

    def test_portfolio_cash_decreases_after_buy(self):
        import tools.broker as broker_mod
        broker_mod._broker._get_current_price = lambda symbol: 100.0
        from tools.broker import place_order, get_portfolio
        place_order("TEST", qty=10, side="buy")
        portfolio = get_portfolio()
        assert portfolio["cash"] < 5000.0


# ─────────────────────────────────────────────────────────────────────────────
# 4. Risk Manager Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRiskManager:

    def test_check_position_size_allowed(self):
        from tools.risk_manager import check_position_size
        result = check_position_size(
            symbol="AAPL", qty=5, price=100.0, portfolio_equity=5000.0
        )
        # 5 * 100 = 500, 500/5000 = 10% < 20%
        assert result["allowed"] is True
        assert result["position_pct"] == pytest.approx(10.0)
        assert result["reason"] is None

    def test_check_position_size_rejected(self):
        from tools.risk_manager import check_position_size
        result = check_position_size(
            symbol="AAPL", qty=12, price=100.0, portfolio_equity=5000.0
        )
        # 12 * 100 = 1200, 1200/5000 = 24% > 20%
        assert result["allowed"] is False
        assert "exceeds" in result["reason"]

    def test_check_position_size_exactly_at_limit(self):
        from tools.risk_manager import check_position_size
        result = check_position_size(
            symbol="AAPL", qty=10, price=100.0, portfolio_equity=5000.0
        )
        # 10 * 100 = 1000, 1000/5000 = 20% == limit → allowed
        assert result["allowed"] is True

    def test_check_position_size_order_value(self):
        from tools.risk_manager import check_position_size
        result = check_position_size(
            symbol="MSFT", qty=3, price=250.0, portfolio_equity=5000.0
        )
        assert result["order_value"] == pytest.approx(750.0)

    def test_check_daily_loss_no_breach(self):
        from tools.risk_manager import check_daily_loss
        result = check_daily_loss(starting_equity=5000.0, current_equity=4950.0)
        # Loss = 50/5000 = 1% < 2%
        assert result["breached"] is False
        assert result["action"] == "OK"
        assert result["daily_loss_pct"] == pytest.approx(1.0)

    def test_check_daily_loss_breached(self):
        from tools.risk_manager import check_daily_loss
        result = check_daily_loss(starting_equity=5000.0, current_equity=4850.0)
        # Loss = 150/5000 = 3% > 2%
        assert result["breached"] is True
        assert result["action"] == "HALT_TRADING"

    def test_check_daily_loss_exactly_at_limit(self):
        from tools.risk_manager import check_daily_loss
        result = check_daily_loss(starting_equity=5000.0, current_equity=4900.0)
        # Loss = 100/5000 = 2.0% == limit → breached
        assert result["breached"] is True

    def test_check_daily_loss_no_loss(self):
        from tools.risk_manager import check_daily_loss
        result = check_daily_loss(starting_equity=5000.0, current_equity=5100.0)
        assert result["breached"] is False
        assert result["daily_loss_pct"] <= 0.0

    def test_compute_position_size_full_conviction(self):
        from tools.risk_manager import compute_position_size
        result = compute_position_size(price=100.0, portfolio_equity=5000.0, conviction=1.0)
        # Tharp %R: 1% risk of $5000 = $50. Stop = 7% ($7/share). Base qty = 50/7 = 7.14 -> 7
        assert result["recommended_qty"] == 7
        assert result["estimated_cost"] == pytest.approx(700.0)

    def test_compute_position_size_half_conviction(self):
        from tools.risk_manager import compute_position_size
        result = compute_position_size(price=100.0, portfolio_equity=5000.0, conviction=0.5)
        # Base qty 7.14 * 0.5 = 3.57 -> 3
        assert result["recommended_qty"] == 3
        assert result["estimated_cost"] == pytest.approx(300.0)

    def test_compute_position_size_default_conviction(self):
        from tools.risk_manager import compute_position_size
        result = compute_position_size(price=200.0, portfolio_equity=5000.0)
        # default conviction=0.5: risk $50, stop $14, qty = 3.57 * 0.5 = 1.78 -> 1
        assert result["recommended_qty"] == 1

    def test_compute_position_size_zero_conviction(self):
        from tools.risk_manager import compute_position_size
        result = compute_position_size(price=100.0, portfolio_equity=5000.0, conviction=0.0)
        assert result["recommended_qty"] == 0

    def test_compute_position_size_high_price(self):
        from tools.risk_manager import compute_position_size
        result = compute_position_size(price=1000.0, portfolio_equity=5000.0, conviction=1.0)
        # price $1000, risk $50, stop $70, qty = 50/70 = 0.71 -> 0 non-fractional
        assert result["recommended_qty"] == 0

    def test_max_allowed_pct_in_check(self):
        from tools.risk_manager import check_position_size
        result = check_position_size(
            symbol="TEST", qty=1, price=100.0, portfolio_equity=5000.0
        )
        assert result["max_allowed_pct"] == pytest.approx(20.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Settings Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSettings:

    def test_mock_mode_true_without_alpaca_key(self):
        from config.settings import MOCK_MODE, ALPACA_API_KEY
        # Since ALPACA_API_KEY is blank in .env and env var, MOCK_MODE should be True
        if not ALPACA_API_KEY:
            assert MOCK_MODE is True

    def test_portfolio_budget_default(self):
        from config.settings import PORTFOLIO_BUDGET
        assert PORTFOLIO_BUDGET == pytest.approx(5000.0)

    def test_max_position_size_default(self):
        from config.settings import MAX_POSITION_SIZE
        assert MAX_POSITION_SIZE == pytest.approx(0.20)

    def test_max_daily_loss_default(self):
        from config.settings import MAX_DAILY_LOSS
        assert MAX_DAILY_LOSS == pytest.approx(0.02)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Tool Dispatcher / Agent Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestAgentToolDispatcher:

    def setup_method(self):
        """Reset broker before each test."""
        import tools.broker as broker_mod
        if broker_mod._is_mock:
            broker_mod._broker.reset()

    def test_execute_tool_get_portfolio(self):
        from agents.trading_agent import execute_tool
        result_str = execute_tool("get_portfolio", {})
        result = json.loads(result_str)
        assert "cash" in result
        assert "equity" in result

    def test_execute_tool_check_daily_loss(self):
        from agents.trading_agent import execute_tool
        result_str = execute_tool(
            "check_daily_loss",
            {"starting_equity": 5000.0, "current_equity": 4900.0}
        )
        result = json.loads(result_str)
        assert "breached" in result

    def test_execute_tool_compute_position_size(self):
        from agents.trading_agent import execute_tool
        result_str = execute_tool(
            "compute_position_size",
            {"price": 100.0, "portfolio_equity": 5000.0, "conviction": 0.5}
        )
        result = json.loads(result_str)
        assert "recommended_qty" in result

    def test_execute_tool_unknown_tool_returns_error(self):
        from agents.trading_agent import execute_tool
        result_str = execute_tool("nonexistent_tool", {})
        result = json.loads(result_str)
        assert "error" in result

    def test_execute_tool_check_position_size(self):
        from agents.trading_agent import execute_tool
        result_str = execute_tool(
            "check_position_size",
            {"symbol": "AAPL", "qty": 5, "price": 100.0, "portfolio_equity": 5000.0}
        )
        result = json.loads(result_str)
        assert result["allowed"] is True

    def test_execute_tool_cancel_all_orders(self):
        from agents.trading_agent import execute_tool
        result_str = execute_tool("cancel_all_orders", {})
        result = json.loads(result_str)
        # Should return a string message
        assert isinstance(result, str)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Full Integration: Demo Mode (no Claude key)
# ─────────────────────────────────────────────────────────────────────────────

class TestIntegrationDemoMode:

    def setup_method(self):
        import tools.broker as broker_mod
        if broker_mod._is_mock:
            broker_mod._broker.reset()

    def test_demo_mode_runs_without_api_key(self, capsys):
        """run_demo_mode should complete without raising."""
        import tools.broker as broker_mod
        broker_mod._broker._get_current_price = lambda symbol: 150.0

        from agents.trading_agent import run_demo_mode
        run_demo_mode(watchlist=["AAPL"], starting_equity=5000.0)
        captured = capsys.readouterr()
        assert "Demo" in captured.out or "demo" in captured.out.lower()

    def test_run_trading_session_uses_demo_without_key(self, capsys):
        """run_trading_session should fall back to demo without GEMINI_API_KEY."""
        import tools.broker as broker_mod
        broker_mod._broker._get_current_price = lambda symbol: 150.0

        from agents.trading_agent import run_trading_session
        run_trading_session(watchlist=["AAPL"], starting_equity=5000.0)
        captured = capsys.readouterr()
        assert "Demo" in captured.out or "demo" in captured.out.lower()

    def test_full_mock_trade_flow(self):
        """Buy → check portfolio → sell → check portfolio → verify cash."""
        import tools.broker as broker_mod
        broker = broker_mod._broker
        broker.reset()
        broker._get_current_price = lambda symbol: 100.0

        from tools.broker import place_order, get_portfolio

        # Buy 5 shares @ 100
        order1 = place_order("AAPL", qty=5, side="buy")
        assert order1["status"] == "filled"

        portfolio = get_portfolio()
        assert portfolio["cash"] == pytest.approx(4500.0)
        assert any(p["symbol"] == "AAPL" for p in portfolio["positions"])

        # Sell 5 shares @ 100
        broker._get_current_price = lambda symbol: 110.0
        order2 = place_order("AAPL", qty=5, side="sell")
        assert order2["status"] == "filled"

        portfolio_after = get_portfolio()
        # 4500 + 5*110 = 5050
        assert portfolio_after["cash"] == pytest.approx(5050.0)
        assert portfolio_after["positions"] == []

    def test_risk_gate_prevents_oversized_position(self):
        """Verify risk check correctly blocks an oversized order."""
        from tools.risk_manager import check_position_size, compute_position_size

        equity = 5000.0
        price = 100.0

        # Oversized: try to buy 15 shares (30% of portfolio)
        check = check_position_size("AAPL", qty=15, price=price, portfolio_equity=equity)
        assert check["allowed"] is False

        # Properly sized: use compute_position_size
        sizing = compute_position_size(price=price, portfolio_equity=equity, conviction=1.0)
        safe_qty = sizing["recommended_qty"]
        check2 = check_position_size("AAPL", qty=safe_qty, price=price, portfolio_equity=equity)
        assert check2["allowed"] is True


if __name__ == "__main__":
    # Allow running directly: python tests/test_all.py
    pytest.main([__file__, "-v", "--tb=short"])
