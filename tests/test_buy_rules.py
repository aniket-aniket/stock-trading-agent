"""Weak buys are refused in code, and research keeps the real market data. No network."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from agents import analysis_agent, buy_gate, unified_trading_agent as agent
from agents.agent_base import execute_tool
from tools import macro_data
from tools.risk_manager import compute_position_size

PRICES = {"^VIX": 14.82, "^TNX": 5.03, "^GSPC": 7430.0}


def saved_research(**overrides):
    """HD is strong, MA is weak after the 0.7 multiplier, WAIT is only being watched."""
    now = datetime.now(timezone.utc)
    return {
        "generated_at": now.isoformat(),
        "strong_buys": [{"symbol": "HD", "conviction": 0.35, "health_grade": "B"}],
        "buys": [{"symbol": "MA", "conviction": 0.20, "health_grade": "A"},
                 {"symbol": "RISKY", "conviction": 0.25, "health_grade": "C"},
                 {"symbol": "UNGRADED", "conviction": 0.40}],
        "watches": [{"symbol": "WAIT", "conviction": 0.40, "health_grade": "A"}],
        **overrides,
    }


@pytest.fixture
def market(monkeypatch):
    """Fixed research and prices. Returns the orders that reach the broker."""
    sent = []

    def use(multiplier=0.7, price=100.0, research=None, held=()):
        monkeypatch.setattr(buy_gate, "read_signals", lambda: saved_research() if research is None else research)
        monkeypatch.setattr(buy_gate, "get_cycle_positioning_score", lambda: {"conviction_multiplier": multiplier})
        monkeypatch.setattr(buy_gate, "get_stock_price", lambda s: {"price": price})
        monkeypatch.setattr(buy_gate, "get_portfolio", lambda: {
            "equity": 100_000.0, "positions": [{"symbol": s, "qty": q} for s, q in dict(held).items()]})
        monkeypatch.setattr(agent, "place_order", lambda **k: sent.append(k) or {"status": "accepted"})
        return sent
    return use


def order(symbol, qty, side="buy", **extra):
    args = {"symbol": symbol, "qty": qty, "side": side, **extra}
    return json.loads(execute_tool("place_order", args, agent.TOOL_MAP))


@pytest.mark.parametrize("side", ["buy", "BUY"])
def test_ai_cannot_raise_a_weak_research_score(market, side):
    """24 Dec 2026: research said 0.20 (0.14 after the multiplier); the AI bought at 0.21."""
    sent = market()
    assert "0.14, below the 0.15 minimum" in order("MA", 2, side, conviction=0.21)["error"]
    assert sent == []


@pytest.mark.parametrize("symbol", ["WAIT", "NVDA"])
def test_ai_cannot_buy_what_research_did_not_pick(market, symbol):
    sent = market()
    assert "not a buy in the research" in order(symbol, 1, conviction=0.5)["error"]
    assert sent == []


def test_strong_buy_is_placed_up_to_the_scored_size(market):
    sent = market()  # 0.35 x 0.7 = 0.245 -> $1,000 risk / $7 stop x 0.245 = 35 shares
    assert "most you can buy is 35" in order("HD", 60, conviction=0.5)["error"]
    assert sent == []
    order("HD", 35)
    assert sent == [{"symbol": "HD", "qty": 35, "side": "buy", "order_type": "market"}]


@pytest.mark.parametrize("held,qty,problem", [
    (115, 35, None),                               # 150 shares: exactly 15%, the grade B limit
    (120, 35, "most you can add is 30"), (120, 30, None),
    (150, 1, "Skip this buy"), (200, 1, "Skip this buy"),  # at or already over the limit
    (120, 60, "most you can add is 30"),           # too large for the score as well
    (100, 60, "most you can add is 35"),           # 50 would fit, but the score allows 35
])
def test_shares_already_held_count_towards_the_limit(market, held, qty, problem):
    """29 Dec 2026: TJX was bought again without counting the shares already held."""
    sent = market(held={"HD": held, "MA": 500})
    result = order("HD", qty)
    assert (problem in result["error"]) if problem else ("error" not in result)
    assert len(sent) == (0 if problem else 1)


def test_a_full_position_can_still_be_sold(market):
    sent = market(held={"HD": 300})
    order("HD", 300, "sell")
    assert len(sent) == 1


@pytest.mark.parametrize("research,message", [
    ({}, "no research found"),
    (saved_research(generated_at=(datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()), "30 hours old"),
])
def test_no_buys_without_recent_research(market, research, message):
    sent = market(research=research)
    assert message in order("HD", 1)["error"]
    assert sent == []


def test_no_buy_without_a_price(market):
    sent = market(price=None)
    assert "no current price" in order("HD", 1)["error"]
    assert sent == []


def test_scores_respect_the_grade_limit_and_stop(market):
    market(multiplier=1.5)
    scores = {s["symbol"]: (s["conviction"], s["stop_loss_pct"])
              for s in buy_gate.score_buys(["HD", "MA", "RISKY", "UNGRADED"])}
    assert scores == {"HD": (0.40, 7), "MA": (0.30, 7), "RISKY": (0.25, 5), "UNGRADED": (0.25, 5)}


@pytest.mark.parametrize("extra", [{}, {"conviction": 0.05}])
@pytest.mark.parametrize("side", ["sell", "SELL"])
def test_sells_always_go_through(market, side, extra):
    sent = market(research={}, price=None)
    order("KEYS", 8, side, **extra)
    assert len(sent) == 1


def test_ai_has_no_way_to_state_its_own_score():
    schema = next(t for t in agent.TOOLS if t["name"] == "place_order")["input_schema"]
    assert "conviction" not in schema["properties"]


@pytest.mark.parametrize("fractional", [False, True])
def test_sizing_returns_nothing_for_a_weak_signal(fractional):
    def size(conviction):
        return compute_position_size(100.0, 100_000, conviction, fractional=fractional)
    assert size(0.14)["recommended_qty"] == 0
    assert "below the 0.15 minimum" in size(0.14)["reason"]
    assert size(0.15)["recommended_qty"] > 0


@pytest.fixture
def macro(monkeypatch):
    """Run the real macro code on fixed prices, so a renamed field breaks the test."""
    def scan(vix):
        prices = {**PRICES, "^VIX": vix}
        monkeypatch.setattr(macro_data, "_safe_price", lambda ticker: prices.get(ticker, 1.0))
        monkeypatch.setattr(macro_data, "_daily_change_pct", lambda ticker: 0.71)
        monkeypatch.setattr(analysis_agent, "get_fear_greed_index", lambda: {"score": 48, "label": "Neutral"})
        return analysis_agent.scan_macro()
    return scan


@pytest.mark.parametrize("vix,regime", [
    (14.82, "risk_on"), (25, "cautious"), (35, "risk_off"), (None, "unknown"),
])
def test_research_keeps_the_real_market_data(macro, vix, regime):
    result = macro(vix)
    assert (result["regime"], result["vix"]) == (regime, vix)
    assert (result["sp500_change"], result["ten_year_yield"]) == (0.71, 5.03)


def test_failed_macro_lookup_is_not_saved_as_zero(monkeypatch):
    monkeypatch.setattr(analysis_agent, "get_macro_snapshot", lambda: {"error": "offline"})
    monkeypatch.setattr(analysis_agent, "get_fear_greed_index", lambda: {"score": 50, "label": "Neutral"})
    result = analysis_agent.scan_macro()
    assert result["regime"] == "unknown"
    assert result["vix"] is result["sp500_change"] is result["ten_year_yield"] is None
