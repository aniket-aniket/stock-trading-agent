"""The local model must get the right data and return usable answers. No real model is used."""

import json
from types import SimpleNamespace

import pytest

from tools import local_llm

PILLARS = {"cashflow": {"score": 3, "max": 25, "details": ["Burning cash", "Debt 6x cash"]}}


@pytest.fixture
def ollama(monkeypatch):
    """Fake Ollama. Returns the requests it received."""
    received = []

    def use(answer=None, installed=("gemma4:12b",), status=200):
        def post(url, json=None, timeout=None):
            received.append(json)
            return SimpleNamespace(status_code=status, json=lambda: {"response": answer})
        models = {"models": [{"name": n} for n in installed]}
        monkeypatch.setattr(local_llm.requests, "post", post)
        monkeypatch.setattr(local_llm.requests, "get",
                            lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: models))
        monkeypatch.setattr(local_llm, "MODEL", "gemma4:12b")
        monkeypatch.setattr(local_llm, "_cache", {})
        return received
    return use


@pytest.mark.parametrize("installed,expected", [
    (["gemma4:12b"], True), (["gemma4:e2b"], False), (["phi4:latest"], False), ([], False),
])
def test_available_only_if_the_exact_model_is_installed(ollama, installed, expected):
    ollama(installed=installed)
    assert local_llm.is_available() is expected


def test_second_opinion_request_and_answer(ollama):
    sent = ollama(json.dumps({"approve": False, "suggestion": "skip"}))
    result = local_llm.second_opinion("HD", "BUY", 0.224, "Oversold", "B", 24.3)
    assert (result["approve"], result["suggestion"]) == (False, "skip")
    assert sent[0]["model"] == "gemma4:12b"
    assert sent[0]["think"] is False
    assert sent[0]["options"]["num_ctx"] <= 16384  # the model's default fills the Mac's memory
    assert set(sent[0]["format"]["required"]) >= {"approve", "suggestion", "reasoning"}


def test_model_is_not_shown_the_score(ollama):
    """It counted a normal 0.17 against the trade as "low conviction"."""
    sent = ollama(json.dumps({"approve": True}))
    local_llm.second_opinion("TSLA", "BUY", 0.1694, "Uptrend", "B", 42.8)
    request = sent[0]["prompt"].lower() + str(sent[0]["format"])
    assert "conviction" not in request and "0.17" not in request


@pytest.mark.parametrize("answer,status", [("", 200), ("{cut off", 200), (None, 404)])
def test_unusable_answer_counts_as_no_answer(ollama, answer, status):
    ollama(answer, status=status)
    assert local_llm.second_opinion("HD", "BUY", 0.224, "Oversold") is None


def test_model_sees_the_company_financials(ollama):
    sent = ollama(json.dumps({"verdict": "AVOID", "confidence": 0.8}))
    local_llm.analyze_stock("TEST", {"pillars": PILLARS}, {"rsi": 22}, health_grade="C", health_score=45)
    assert "cashflow: 3/25 — Burning cash; Debt 6x cash" in sent[0]["prompt"]


@pytest.fixture
def research(monkeypatch):
    """Run a research cycle on made-up signals. Returns (what the model was sent, saved signals)."""
    from agents import analysis_agent as aa

    def run(convictions, news=(), answer=None, patterns=None):
        sent, saved = {}, {}
        signals = [{"symbol": s, "signals": ["momentum_buy"], "action": "buy", "conviction": c,
                    "reasons": ["test"], "price": 100.0} for s, c in convictions.items()]
        health = {"grade": "B", "score": 65, "label": "HEALTHY", "pillars": PILLARS,
                  "trading_rules": {"buy_allowed": True, "max_position_pct": 15}}
        stubs = {
            "build_dynamic_watchlist": lambda **k: {"all": list(convictions), "stocks": list(convictions)},
            "scan_macro": lambda: {"regime": "risk_on"},
            "get_cycle_positioning_score": lambda: {"conviction_multiplier": 1.0},
            "_read_existing_signals": dict,
            "_write_signals": saved.update,
            "scan_technicals": lambda symbols: signals,
            "scan_earnings_signals": lambda symbols: [],
            "scan_web_signals": list,
            "get_fundamental_health": lambda s: health,
            "llm_available": lambda: True,
            "llm_analyze": lambda **k: sent.update({k["symbol"]: k}) or answer,
            "get_sector_rotation": dict,
            "get_insider_activity": lambda s: {},
            "get_options_flow": lambda s: {},
            "get_estimate_momentum": lambda s: {},
            "analyze_historical_patterns": lambda s, years=5: {"symbol": s},
            "_historical_signal": lambda p: ("hold", (patterns or {}).get(p["symbol"], 0), "test"),
        }
        for name, stub in stubs.items():
            monkeypatch.setattr(aa, name, stub)
        monkeypatch.setattr("tools.market_data.get_news_headlines", lambda s: list(news))
        aa.run_analysis_cycle()
        return sent, {s["symbol"]: s for s in saved["all_signals"]}
    return run


def test_research_passes_financials_to_the_model(research):
    """Research used to pass the position limits instead, so the model saw no financials."""
    sent, _ = research({"TEST": 0.3})
    assert sent["TEST"]["fundamentals"]["pillars"] == PILLARS


@pytest.mark.parametrize("news,expected", [
    ([{"title": "Profit up"}, {"title": "New plant"}], ["Profit up", "New plant"]),
    ([{"error": "Yahoo is down"}], []),  # used to become one blank headline
    ([{"title": ""}, {"title": "Profit up"}], ["Profit up"]),
])
def test_only_real_headlines_reach_the_model(research, news, expected):
    sent, _ = research({"TEST": 0.3}, news=news)
    assert sent["TEST"]["news"] == expected


def test_model_reviews_the_top_15_by_final_score(research):
    """A stock raised by a later check used to be skipped, while weaker ones were reviewed."""
    convictions = {f"S{i}": 0.20 for i in range(15)} | {"LATE": 0.10}
    sent, saved = research(convictions, patterns={"LATE": 0.2})
    assert saved["LATE"]["conviction"] == pytest.approx(0.3)
    assert "LATE" in sent and len(sent) == 15


def test_later_checks_cannot_undo_a_cut_by_the_model(research):
    answer = {"verdict": "AVOID", "is_value_trap": False, "moat_intact": True}
    _, saved = research({"TEST": 0.2}, answer=answer, patterns={"TEST": 0.1})
    assert saved["TEST"]["conviction"] == pytest.approx(0.15)  # (0.2 + 0.1) / 2


def test_value_trap_is_not_a_buy(research):
    answer = {"verdict": "AVOID", "is_value_trap": True, "moat_intact": False}
    _, saved = research({"TEST": 0.3}, answer=answer, patterns={"TEST": 0.1})
    assert (saved["TEST"]["action"], saved["TEST"]["conviction"]) == ("watch", 0.05)
