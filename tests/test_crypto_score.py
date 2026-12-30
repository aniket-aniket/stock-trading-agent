"""Crypto buys follow a score calculated in code, never one chosen by the AI. No network."""

import json
from types import SimpleNamespace

import pytest

from agents import analysis_agent, buy_gate, unified_trading_agent as agent
from agents.agent_base import execute_tool
from tools import broker, crypto_signals


def tech(rsi, bullish=True):
    return {"rsi_14": rsi, "macd": 1.0 if bullish else -1.0, "macd_signal": 0.0, "current_price": 50_000.0}


@pytest.mark.parametrize("symbol,rsi,bullish,regime,vix,expected", [
    ("BTC/USD", 24, False, "risk_off", 35, 0.45),   # capitulation, BTC allowed at any VIX
    ("ETH/USD", 24, False, "risk_off", 35, 0.0),    # VIX above 30: BTC only
    ("SOL/USD", 24, False, "risk_on", 15, 0.35),    # capitulation score is BTC/ETH only
    ("BTC/USD", 28, False, "risk_on", 15, 0.35),
    ("BTC/USD", 28, False, "cautious", 25, 0.0),    # RSI < 30 needs risk_on
    ("ETH/USD", 40, True, "cautious", 25, 0.25),
    ("SOL/USD", 40, True, "cautious", 25, 0.0),     # altcoins need risk_on
    ("BTC/USD", 40, False, "risk_on", 15, 0.0),
    ("BTC/USD", 45, True, "risk_on", 15, 0.0),
    ("BTC/USD", 57.8, True, "risk_on", 14.8, 0.0),  # bought by the AI on 24 Dec 2026
    ("BTC/USD", 24, True, "unknown", None, 0.0),    # no market data: no buy
    ("BTC/USD", float("nan"), True, "risk_on", 15, 0.0),
])
def test_rules(symbol, rsi, bullish, regime, vix, expected):
    assert crypto_signals.base_score(symbol, tech(rsi, bullish), regime, vix)[0] == expected


def test_missing_prices_mean_no_buy():
    assert crypto_signals.base_score("BTC/USD", {"error": "offline"}, "risk_on", 15)[0] == 0.0


@pytest.fixture
def market(monkeypatch):
    """Set live conditions; returns the orders that reach the broker."""
    sent = []

    def use(rsi, multiplier=0.7, bullish=True, held=0):
        monkeypatch.setattr(crypto_signals, "get_macro_snapshot", lambda: {"market_regime": "risk_on", "vix": 15})
        monkeypatch.setattr(crypto_signals, "get_cycle_positioning_score",
                            lambda: {"conviction_multiplier": multiplier})
        monkeypatch.setattr(crypto_signals, "get_technical_indicators", lambda s: tech(rsi, bullish) if "/" in s else {"error": "unknown symbol"})
        monkeypatch.setattr(buy_gate, "get_portfolio", lambda: {
            "equity": 100_000.0, "positions": [{"symbol": "BTC/USD", "qty": held}]})
        monkeypatch.setattr(agent, "place_order", lambda **k: sent.append(k) or {"status": "filled"})
        return sent
    return use


def buy(symbol, qty, **extra):
    args = {"symbol": symbol, "qty": qty, "side": "buy", **extra}
    return json.loads(execute_tool("place_order", args, agent.TOOL_MAP))


@pytest.mark.parametrize("symbol", ["BTC/USD", "BTC-USD", "BTCUSD", "btc/usd", "SOLUSD"])
def test_ai_cannot_buy_with_its_own_score(market, symbol):
    sent = market(rsi=57.8)
    assert "does not qualify" in buy(symbol, 0.01, conviction=0.5)["error"]
    assert sent == []


def test_qualifying_buy_is_placed_up_to_the_scored_size(market):
    sent = market(rsi=40)  # 0.25 x 0.7 = 0.175 -> $1,000 risk / $5,000 stop x 0.175 = 0.035 BTC
    assert "most you can buy is 0.035" in buy("BTC/USD", 0.05, conviction=0.5)["error"]
    assert sent == []
    assert buy("BTC/USD", 0.035)["status"] == "filled"
    assert buy("BTCUSD", 0.035)["status"] == "filled"


@pytest.mark.parametrize("symbol", ["BTC/USD", "BTC-USD", "BTCUSD"])
def test_crypto_already_held_counts_in_every_spelling(market, symbol):
    sent = market(rsi=40, held=0.29)  # 15% of $100,000 is 0.30 BTC
    assert "most you can add is 0.01" in buy(symbol, 0.02)["error"]
    assert sent == []
    assert buy(symbol, 0.0099)["status"] == "filled"


def test_multiplier_applies_once_and_can_block(market):
    market(rsi=40, multiplier=0.4)
    result = crypto_signals.score_crypto(["BTC/USD"])[0]
    assert (result["conviction"], result["buy_allowed"]) == (0.1, False)
    market(rsi=24, multiplier=1.5)
    assert crypto_signals.score_crypto(["BTC/USD"])[0]["conviction"] == 0.5  # capped


def test_crypto_sell_is_never_scored(market):
    sent = market(rsi=57.8)
    execute_tool("place_order", {"symbol": "BTCUSD", "qty": 0.02, "side": "sell"}, agent.TOOL_MAP)
    assert len(sent) == 1


def test_altcoins_get_a_wider_stop():
    assert [crypto_signals.stop_loss_pct(s) for s in ("BTC-USD", "ETHUSD", "SOL/USD")] == [10.0, 10.0, 12.0]


def test_research_lists_only_qualifying_crypto(monkeypatch):
    rsi = {"BTC/USD": 57.8, "ETH/USD": 28}
    monkeypatch.setattr(analysis_agent, "get_technical_indicators", lambda s: tech(rsi[s]))
    found = analysis_agent.scan_crypto(["AAPL", "BTC/USD", "ETH/USD"], {"regime": "risk_on", "vix": 15})
    assert [(s["symbol"], s["action"], s["conviction"]) for s in found] == [("ETH/USD", "buy", 0.35)]


@pytest.mark.parametrize("symbol,expected", [
    ("BTCUSD", "BTC/USD"), ("BTC-USD", "BTC/USD"), ("BTC/USD", "BTC/USD"), ("DOGEUSD", "DOGE/USD"),
    ("AAPL", "AAPL"), ("BRK-B", "BRK-B"), ("BTC", "BTC"),
])
def test_every_crypto_spelling_is_recognised(symbol, expected):
    assert broker._to_alpaca_symbol(symbol) == expected
    assert broker.is_crypto(symbol) == ("/" in expected)


def test_selling_a_listed_crypto_position_uses_crypto_settings(monkeypatch):
    """Alpaca lists BTCUSD, but only accepts crypto orders that are good-till-cancelled."""
    sent = []

    class Fake:
        def list_orders(self, **k):
            return []

        def list_positions(self):
            return [SimpleNamespace(symbol="BTCUSD", qty="0.02")]

        def submit_order(self, **k):
            sent.append(k)
            return SimpleNamespace(id="1", symbol=k["symbol"], qty=k["qty"], side=k["side"],
                                   status="filled", filled_avg_price="50000")

    monkeypatch.setattr(broker, "_broker", Fake())
    broker.place_order("BTCUSD", qty=0.02, side="sell")
    assert (sent[0]["symbol"], sent[0]["time_in_force"]) == ("BTC/USD", "gtc")
