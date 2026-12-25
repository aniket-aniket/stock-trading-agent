"""The market-cycle multiplier must reach position sizing exactly once. No network."""

import json

import pytest

BASE = 0.30


@pytest.fixture
def run_research(monkeypatch, _isolated_files):
    """Run the real analysis cycle on one fixed buy signal with a given multiplier."""
    from agents import agent_base, analysis_agent as aa

    def run(multiplier):
        signal = {"symbol": "TEST", "signals": ["momentum_buy"], "action": "buy",
                  "conviction": BASE, "reasons": ["fixed test signal"], "price": 100.0}
        stubs = {
            "build_dynamic_watchlist": lambda **k: {"all": ["TEST"], "stocks": ["TEST"]},
            "scan_macro": lambda: {"regime": "risk_on"},
            "get_cycle_positioning_score": lambda: {
                "score": 50, "zone": "TEST", "action": "", "conviction_multiplier": multiplier},
            "_read_existing_signals": dict,
            "scan_technicals": lambda symbols: [signal],
            "scan_earnings_signals": lambda symbols: [],
            "scan_web_signals": list,
            "get_fundamental_health": lambda s: {
                "grade": "A", "score": 90, "label": "SOLID", "trading_rules": {"buy_allowed": True}},
            "llm_available": lambda: False,
            "get_sector_rotation": dict,
            "get_insider_activity": lambda s: {},
            "get_options_flow": lambda s: {},
            "get_estimate_momentum": lambda s: {},
            "analyze_historical_patterns": lambda s, years=5: {},
        }
        for name, stub in stubs.items():
            monkeypatch.setattr(aa, name, stub)
        monkeypatch.setattr(agent_base, "_ROOT", str(_isolated_files))
        aa.run_analysis_cycle()
        with open(aa._SIGNALS_FILE, encoding="utf-8") as f:
            return json.load(f)

    return run


@pytest.mark.parametrize("multiplier", [0.4, 0.7, 1.0, 1.25, 1.5])
def test_saved_conviction_excludes_multiplier(run_research, multiplier):
    data = run_research(multiplier)
    assert data["buys"][0]["conviction"] == pytest.approx(BASE)
    assert data["cycle"]["conviction_multiplier"] == multiplier


def test_agent_is_told_conviction_is_base(run_research):
    from agents.agent_base import load_precomputed_signals
    run_research(0.7)
    brief = load_precomputed_signals()
    assert "conv=0.30" in brief
    assert "conviction_multiplier=0.7x" in brief
    assert "BEFORE the cycle multiplier" in brief


def test_trading_prompts_apply_multiplier_once():
    from agents import stock_trading_agent, unified_trading_agent
    for module in (unified_trading_agent, stock_trading_agent):
        assert module.SYSTEM_PROMPT.count("exactly once") == 1
