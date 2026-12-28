"""The afternoon sell check and the final sell-out. No network, no real orders."""

import json
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from agents import sell_check
from tools import broker, risk_manager
from tools.market_calendar import is_market_open, is_trading_day


class FakeAlpaca:
    """Fills orders at once, or leaves them waiting when slow is set."""

    def __init__(self, positions):
        self.positions = {s: list(p) for s, p in positions.items()}  # symbol -> [qty, entry, price]
        self.orders, self.slow, self.reject = [], False, set()

    def list_positions(self):
        return [SimpleNamespace(symbol=s, qty=str(q), avg_entry_price=str(e), current_price=str(p),
                                unrealized_pl="0", unrealized_plpc="0")
                for s, (q, e, p) in self.positions.items() if q > 0]

    def get_account(self):
        return SimpleNamespace(cash="1000", equity="1000", buying_power="1000")

    def submit_order(self, symbol, qty, side, type="market", time_in_force="day"):
        if symbol in self.reject:
            raise ConnectionError("rejected")
        order = SimpleNamespace(id=str(len(self.orders)), symbol=symbol, qty=str(qty), side=side, filled_qty="0",
                                status="accepted", filled_avg_price=None, submitted_at=pd.Timestamp.now(tz="UTC"))
        self.orders.append(order)
        if not self.slow:
            self.fill(order)
        return order

    def fill(self, order):
        order.status, order.filled_avg_price = "filled", "10"
        key = order.symbol.replace("/", "")
        self.positions[key][0] = round(self.positions[key][0] - float(order.qty), 9)

    def get_order(self, order_id):
        return self.orders[int(order_id)]

    def list_orders(self, status="open", limit=500):
        return [o for o in self.orders if status == "all" or o.status == "accepted"]

    def cancel_order(self, order_id):
        self.get_order(order_id).status = "canceled"

    def sold(self):
        return [(o.symbol, float(o.qty)) for o in self.orders if o.side == "sell"]


@pytest.fixture
def scheduler():
    import scheduler  # not at the top: test isolation is only active inside tests
    return scheduler


@pytest.fixture
def account(monkeypatch, tmp_path):
    monkeypatch.setattr(risk_manager, "_HWM_PATH", str(tmp_path / "highs.json"))
    monkeypatch.setattr(broker._time, "sleep", lambda s: None)
    monkeypatch.setattr(broker, "_is_mock", False)

    def use(positions, rsi=50, grade="B", change=0.0):
        fake = FakeAlpaca(positions)
        monkeypatch.setattr(broker, "_broker", fake)
        monkeypatch.setattr(sell_check, "get_fundamental_health", lambda s: {"grade": grade})
        monkeypatch.setattr(sell_check, "get_technical_indicators", lambda s: {"rsi_14": rsi})
        monkeypatch.setattr(sell_check, "get_stock_price", lambda s: {"change_pct": change})
        return fake
    return use


@pytest.mark.parametrize("position,market,sold", [
    ((11, 100, 110), {}, None),                                 # nothing wrong
    ((11, 100, 90), {}, 11), ((11, 100, 91), {}, None),         # grade B stop: 10%
    ((11, 100, 89), {"grade": "A"}, None), ((11, 100, 88), {"grade": "A"}, 11),
    ((11, 100, 92), {"grade": "C"}, 11),
    ((11, 100, 110), {"rsi": 75}, None), ((11, 100, 110), {"rsi": 76}, 5), ((11, 100, 110), {"rsi": 81}, 11),
    ((1, 100, 110), {"rsi": 76}, None),                         # half of one share
    ((11, 100, 101), {"grade": "F"}, 11),
    ((11, 100, 101), {"grade": "D", "change": 1.0}, 11), ((11, 100, 101), {"grade": "D", "change": -1.0}, None),
    ((11, 100, 110), {"rsi": None}, None), ((11, 100, 90), {"rsi": None}, 11),
])
def test_stock_rules(account, position, market, sold):
    fake = account({"TEST": position}, **market)
    sell_check.run_sell_check()
    assert fake.sold() == ([("TEST", sold)] if sold else [])


@pytest.mark.parametrize("rsi,sold", [(74, None), (80, 0.3), (86, 1.0)])
def test_crypto_rules(account, rsi, sold):
    fake = account({"BTCUSD": (1.0, 100, 110)}, rsi=rsi)
    sell_check.run_sell_check()
    assert fake.sold() == ([("BTC/USD", sold)] if sold else [])


def test_half_is_sold_only_once_a_day_but_a_stop_still_sells_the_rest(account):
    fake = account({"FTNT": (11, 160, 200)}, rsi=76)
    broker.place_order("FTNT", 5, "sell")  # the morning session
    sell_check.run_sell_check()
    assert fake.sold() == [("FTNT", 5)]
    fake.positions["FTNT"][2] = 100
    sell_check.run_sell_check()
    assert fake.sold() == [("FTNT", 5), ("FTNT", 6)]


def test_one_failure_does_not_stop_the_others(account):
    fake = account({"BAD": (2, 100, 50), "GOOD": (3, 100, 50)})
    fake.reject = {"BAD"}
    assert [s["symbol"] for s in sell_check.run_sell_check()] == ["GOOD"]


def test_failed_health_lookup_uses_the_normal_stop(account, monkeypatch):
    fake = account({"TEST": (5, 100, 91.5)})
    monkeypatch.setattr(sell_check, "get_fundamental_health", lambda s: {"grade": "C", "error": "no data"})
    sell_check.run_sell_check()
    assert fake.sold() == []


def test_old_high_is_forgotten_once_sold(account):
    account({"HELD": (1, 100, 110)})
    risk_manager._save_hwm({"HELD": 120, "SOLD": 200})
    sell_check.run_sell_check()
    with open(risk_manager._HWM_PATH) as f:
        assert json.load(f) == {"HELD": 120}


def test_sell_everything_sells_all_and_cancels_waiting_buys(account):
    fake = account({"HD": (10, 100, 110), "BTCUSD": (0.02823324, 100, 110)})
    fake.slow = True
    buy = fake.submit_order("GEV", 4, "buy")
    fake.slow = False
    assert sell_check.sell_everything() == []
    assert fake.sold() == [("HD", 10), ("BTC/USD", 0.02823324)] and buy.status == "canceled"


def test_sell_everything_does_not_repeat_a_slow_sell(account):
    fake = account({"HD": (10, 100, 110)})
    fake.slow = True
    assert sell_check.sell_everything() == ["HD"]
    assert sell_check.sell_everything() == ["HD"]
    assert fake.sold() == [("HD", 10)]
    fake.fill(fake.orders[0])
    assert sell_check.sell_everything() == []


@pytest.fixture
def at(monkeypatch, scheduler):
    """Set the date and time the scheduler sees (US Eastern)."""
    monkeypatch.setattr(scheduler, "_sell_all_on", date(2027, 1, 12))
    messages = []
    monkeypatch.setattr(scheduler, "_get_notifier",
                        lambda: SimpleNamespace(_dispatch=lambda title, body: messages.append(title)))

    def use(*when):
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return scheduler.ET.localize(datetime(*when))
        monkeypatch.setattr(scheduler, "datetime", Clock)
        return messages
    return use


@pytest.mark.parametrize("when,finished", [
    ((2027, 1, 11, 15, 45), False),  # the day before
    ((2027, 1, 12, 15, 29), False), ((2027, 1, 12, 15, 30), True),
    ((2027, 1, 12, 18, 0), False),   # computer was off: too late today
    ((2027, 1, 13, 9, 0), False), ((2027, 1, 13, 9, 31), True),  # sells at the next open
])
def test_everything_is_sold_only_when_due_and_open(account, at, scheduler, when, finished):
    fake = account({"HD": (10, 100, 110)})
    messages = at(*when)
    assert scheduler.finish_sell_all() is finished
    assert fake.sold() == ([("HD", 10)] if finished else [])
    assert messages == (["Everything sold"] if finished else [])


def test_broker_failure_on_the_final_day_is_tried_again(account, at, scheduler, monkeypatch):
    account({"HD": (10, 100, 110)})
    at(2027, 1, 12, 15, 30)
    with monkeypatch.context() as m:
        m.setattr(broker._broker, "list_positions", lambda: 1 / 0)
        assert scheduler.finish_sell_all() is False
    assert scheduler.finish_sell_all() is True


def test_never_sells_everything_without_a_date(account, at, scheduler, monkeypatch):
    fake = account({"HD": (10, 100, 110)})
    at(2027, 1, 12, 15, 30)
    monkeypatch.setattr(scheduler, "_sell_all_on", None)
    assert scheduler.finish_sell_all() is False and fake.orders == []


@pytest.mark.parametrize("day,runs", [(11, True), (12, False)])
def test_no_research_or_trading_on_the_final_day(at, scheduler, monkeypatch, day, runs):
    called = []
    monkeypatch.setattr("agents.analysis_agent.run_analysis_cycle", lambda: called.append("research") or {})
    monkeypatch.setattr(scheduler, "_get_broker", lambda: lambda: {"equity": 1000.0, "cash": 0, "positions": []})
    monkeypatch.setattr(scheduler, "_build_watchlist", lambda: ["HD"])
    monkeypatch.setattr(scheduler, "_build_crypto_watchlist", list)
    monkeypatch.setattr(scheduler, "_get_equity_from_local_state", lambda: 1000.0)
    monkeypatch.setattr(scheduler, "_run_unified_agent", lambda *a: called.append("trade"))
    monkeypatch.setattr(scheduler, "_is_trading_day_today", lambda: True)
    at(2027, 1, day, 9, 35)
    scheduler.run_overnight_research()
    scheduler.run_unified_session()
    assert called == (["research", "trade"] if runs else [])


@pytest.mark.parametrize("when,runs", [
    ((2027, 1, 11, 15, 30), True), ((2027, 1, 11, 18, 0), False),
    ((2027, 1, 1, 15, 30), False), ((2027, 1, 12, 15, 30), False),
])
def test_afternoon_check_runs_only_while_the_market_is_open(at, scheduler, monkeypatch, when, runs):
    called = []
    monkeypatch.setattr(sell_check, "run_sell_check", lambda: called.append(1) or [])
    at(*when)
    scheduler.run_afternoon_sell_check()
    assert bool(called) is runs


def test_calendar_knows_2027():
    closed = [date(2027, 1, 1), date(2027, 1, 18), date(2027, 3, 26), date(2027, 6, 18), date(2027, 12, 24)]
    assert not any(is_trading_day(d) for d in closed)
    assert is_trading_day(date(2027, 1, 12))
    assert not is_market_open(datetime(2027, 1, 12, 9, 29)) and is_market_open(datetime(2027, 1, 12, 9, 30))
    assert is_market_open(datetime(2027, 1, 12, 15, 59)) and not is_market_open(datetime(2027, 1, 12, 16, 0))


def test_being_shut_down_does_not_look_like_finishing(scheduler):
    with pytest.raises(SystemExit) as stopped:
        scheduler._signal_handler(15, None)
    assert stopped.value.code == 143
