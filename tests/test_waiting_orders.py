"""Orders waiting for the market to open must not be duplicated or lost. No network."""

from types import SimpleNamespace

import pytest

from tools import broker


class FakeAlpaca:
    """Accepts orders without filling them, like Alpaca does while the market is closed."""

    def __init__(self, *waiting):
        self.orders = []
        self.fail_listing = False
        self.positions = {}
        for side, qty, symbol in waiting:
            self.submit_order(symbol, qty, side)

    def submit_order(self, symbol, qty, side, type="market", time_in_force="day"):
        order = SimpleNamespace(id=f"id{len(self.orders)}", symbol=symbol, qty=str(qty), side=side,
                                status="accepted", filled_qty="0", filled_avg_price=None)
        self.orders.append(order)
        return order

    def get_order(self, order_id):
        return next(o for o in self.orders if o.id == order_id)

    def list_orders(self, status="open", limit=500):
        if self.fail_listing:
            raise ConnectionError("broker unreachable")
        return list(self.orders)  # like Alpaca, may still list a just-cancelled order

    def cancel_order(self, order_id):
        self.get_order(order_id).status = "canceled"

    def get_account(self):
        return SimpleNamespace(cash="1000", equity="1000", buying_power="1000")

    def list_positions(self):
        return [SimpleNamespace(symbol=s, qty=str(q), avg_entry_price="1", current_price="1",
                                unrealized_pl="0", unrealized_plpc="0") for s, q in self.positions.items()]

    def waiting(self):
        return [(o.side, float(o.qty), o.symbol) for o in self.orders if o.status == "accepted"]


@pytest.fixture
def alpaca(monkeypatch):
    def use(*waiting):
        fake = FakeAlpaca(*waiting)
        monkeypatch.setattr(broker, "_broker", fake)
        monkeypatch.setattr(broker, "_is_mock", False)
        monkeypatch.setattr(broker._time, "sleep", lambda s: None)
        return fake
    return use


@pytest.mark.parametrize("side,held,requested", [
    ("sell", "KEYS", "KEYS"), ("buy", "GEV", "GEV"),
    ("buy", "BTC/USD", "BTC-USD"), ("sell", "BTC/USD", "BTCUSD"),
])
def test_duplicate_order_is_refused(alpaca, side, held, requested):
    fake = alpaca((side, 5, held))
    with pytest.raises(ValueError, match="already waiting"):
        broker.place_order(requested, qty=5, side=side)
    assert len(fake.orders) == 1


def test_other_symbol_or_side_is_still_allowed(alpaca):
    fake = alpaca(("sell", 5, "UNH"))
    broker.place_order("GEV", qty=4, side="buy")
    broker.place_order("UNH", qty=1, side="buy")
    assert len(fake.waiting()) == 3


def test_symbol_can_be_ordered_again_after_cancel(alpaca):
    fake = alpaca(("buy", 2, "GEV"))
    broker.cancel_open_buys()
    broker.place_order("GEV", qty=4, side="buy")
    assert fake.waiting() == [("buy", 4.0, "GEV")]


def test_no_order_is_placed_if_waiting_orders_cannot_be_checked(alpaca):
    fake = alpaca()
    fake.fail_listing = True
    with pytest.raises(ConnectionError):
        broker.place_order("GEV", qty=4, side="buy")
    assert fake.orders == []


def test_cancel_open_buys_keeps_stop_loss_sells(alpaca):
    fake = alpaca(("sell", 8, "KEYS"), ("buy", 4, "GEV"), ("sell", 5, "UNH"))
    assert broker.cancel_open_buys() == {"cancelled_buys": ["GEV"], "kept_sells": ["KEYS", "UNH"]}
    assert fake.waiting() == [("sell", 8.0, "KEYS"), ("sell", 5.0, "UNH")]


def test_portfolio_lists_waiting_orders_and_never_hides_a_failed_lookup(alpaca):
    fake = alpaca(("sell", 8, "KEYS"))
    assert [o["symbol"] for o in broker.get_portfolio()["open_orders"]] == ["KEYS"]
    fake.fail_listing = True
    assert "open_orders" not in broker.get_portfolio()


def test_daily_agent_cannot_cancel_everything():
    from agents import unified_trading_agent as agent
    names = {t["name"] for t in agent.TOOLS}
    assert names == set(agent.TOOL_MAP)
    assert "cancel_open_buys" in names and "cancel_all_orders" not in names


@pytest.mark.parametrize("broker_down", [False, True])
def test_session_prompt_shows_waiting_orders(alpaca, monkeypatch, broker_down):
    """Run the real agent loop against a fake Gemini and inspect the prompt it receives."""
    from google import genai
    from agents import agent_base

    fake = alpaca(("sell", 8, "KEYS"))
    fake.fail_listing = broker_down
    prompts = []

    def generate_content(model, contents, config):
        prompts.append(contents[0].parts[0].text)
        return SimpleNamespace(candidates=[], text="done", function_calls=None)

    monkeypatch.setattr(agent_base, "GEMINI_API_KEY", "fake")
    monkeypatch.setattr(genai, "Client", lambda **k: SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)))
    agent_base.run_agentic_loop("system", [], {}, "user prompt")
    expected = "WAITING ORDERS: unknown" if broker_down else "SELL 8 KEYS (accepted)"
    assert expected in prompts[0]


@pytest.mark.parametrize("positions,symbol,qty,allowed", [
    ({"KEYS": 8}, "KEYS", 8, True), ({"KEYS": 8}, "KEYS", 3, True),
    ({"KEYS": 8}, "KEYS", 9, False), ({}, "KEYS", 8, False), ({"KEYS": -8}, "KEYS", 8, False),
    ({"BTCUSD": 0.02823324}, "BTC/USD", 0.02823324, True), ({"BTCUSD": 0.02823324}, "BTC/USD", 0.0283, False),
])
def test_cannot_sell_more_than_is_held(alpaca, positions, symbol, qty, allowed):
    """The paper account allows short selling, so Alpaca would accept these orders."""
    fake = alpaca()
    fake.positions = positions
    if allowed:
        broker.place_order(symbol, qty=qty, side="sell")
    else:
        with pytest.raises(ValueError, match="Not placed"):
            broker.place_order(symbol, qty=qty, side="sell")
    assert len(fake.orders) == int(allowed)


def test_buying_does_not_need_a_position(alpaca):
    fake = alpaca()
    broker.place_order("GEV", qty=4, side="buy")
    assert len(fake.orders) == 1
