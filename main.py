"""
Entry point — once-a-day trading system.

Architecture:
  1. Overnight Research (pure Python, NO Gemini API cost)
     - Deep analysis: 5yr historical patterns, fundamentals, technicals, web intel
     - Writes best pick to data/signals.json
  2. Unified Trading Agent (Gemini) — ONE API session for stocks + crypto + portfolio review
     Multiple trades allowed per session across all asset classes.

Total Gemini API sessions: ~1 per run (down from 3, originally 15+).
All market data is FREE (yfinance, CoinGecko, SEC EDGAR, Reddit, Finviz).
Portfolio state persisted locally — no API calls needed to check positions.

Modes:
  python main.py              — run research + trade (full cycle)
  python main.py --research   — run overnight research only (no Gemini)
  python main.py --trade      — run trade only (uses existing signals.json)

No hardcoded tickers — watchlist built dynamically from:
  S&P 500, CoinGecko, ETF registry, earnings scanner, theme ETFs, web intelligence.
"""

import sys
import warnings
import config.settings  # Applies warning suppression and loads environment configuration

from agents.unified_trading_agent import run_unified_trading_session
from tools.stock_screener import build_dynamic_watchlist
from tools.broker import get_portfolio
from tools.local_portfolio import load_state, sync_from_broker

STARTING_EQUITY = 100000.0


def run_research():
    """Run overnight research — pure Python, zero Gemini API cost."""
    print("\n" + "=" * 60)
    print("  PHASE 1: Overnight Research (no Gemini API)")
    print("=" * 60)
    try:
        from agents.analysis_agent import run_analysis_cycle
        strategy = run_analysis_cycle()
        summary = strategy.get("summary", {})
        print(f"\n[Research] Complete:")
        print(f"  Strong buys: {summary.get('strong_buys', 0)}")
        print(f"  Buys:        {summary.get('buys', 0)}")
        print(f"  Sells:       {summary.get('sells', 0)}")
        print(f"  Historical:  {summary.get('historical_analyzed', 0)} stocks with 5yr analysis")

        # Show top picks
        for sig in strategy.get("strong_buys", [])[:3]:
            print(f"  >> STRONG BUY: {sig['symbol']} conv={sig.get('conviction', 0):.2f}")
        for sig in strategy.get("buys", [])[:3]:
            print(f"  >  BUY: {sig['symbol']} conv={sig.get('conviction', 0):.2f}")
        return strategy
    except Exception as e:
        print(f"\n[Research] ERROR: {e}")
        print("[Research] Trading can still proceed with stale signals.json if available.")
        return {}


def run_trade():
    """Run trading session — uses pre-computed signals from research."""
    # Build watchlist
    print("\n[Screener] Building dynamic watchlist...")
    watchlist_data = build_dynamic_watchlist(
        regime="risk_on",
        max_stocks=25,
        max_per_sector=4,
        max_crypto=5,
        max_etfs=10,
        include_earnings=True,
        include_themes=True,
        max_theme_stocks=10,
    )

    stocks = watchlist_data["stocks"]
    etfs = watchlist_data["etfs"]
    crypto = watchlist_data["crypto"]
    earnings = watchlist_data["earnings"]
    themes = watchlist_data.get("themes", [])
    watchlist = watchlist_data["all"]
    meta = watchlist_data["metadata"]

    print(f"[Screener] S&P 500 universe: {meta['sp500_count']} constituents")
    print(f"[Screener] Selected {len(stocks)} stocks: {', '.join(stocks[:10])}{'...' if len(stocks) > 10 else ''}")
    print(f"[Screener] ETFs: {', '.join(etfs)}")
    print(f"[Screener] Crypto: {', '.join(crypto)}")
    if earnings:
        print(f"[Screener] Earnings plays: {', '.join(earnings)}")
    if themes:
        print(f"[Screener] Emerging tech: {', '.join(themes)}")
    web_intel = watchlist_data.get("web_intel", [])
    if web_intel:
        print(f"[Screener] Web intel (first-mover): {', '.join(web_intel)}")
    print(f"[Screener] Total: {len(watchlist)} symbols (built in {meta['elapsed_seconds']}s)\n")

    # Get current equity — prefer local state to avoid unnecessary broker calls
    try:
        local_state = load_state()
        if local_state.get("last_updated"):
            positions_value = sum(
                p["qty"] * p.get("current_price", p["avg_entry"])
                for p in local_state.get("positions", {}).values()
            )
            equity = local_state.get("cash", 0) + positions_value
            if equity < 100:  # sanity check
                raise ValueError("Local equity too low, falling back to broker")
            print(f"[Portfolio] Equity from local state: ${equity:,.2f}")
        else:
            raise ValueError("No local state yet")
    except Exception:
        try:
            portfolio = get_portfolio()  # this also syncs local state
            equity = portfolio.get("equity", STARTING_EQUITY)
            print(f"[Portfolio] Equity from broker: ${equity:,.2f}")
        except Exception:
            equity = STARTING_EQUITY
            print(f"[Portfolio] Using default equity: ${equity:,.2f}")

    # UNIFIED AGENT: stocks + crypto + portfolio review in ONE Gemini session
    print("\n" + "=" * 60)
    print("  UNIFIED AGENT: Stocks + Crypto + Portfolio Review")
    print("  (Single Gemini API session — multiple trades allowed)")
    print("=" * 60)
    try:
        run_unified_trading_session(
            watchlist=watchlist,
            crypto_watchlist=crypto,
            starting_equity=equity,
        )
    except Exception as e:
        print(f"  [Unified Agent] ERROR: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Once-a-Day Trading System  |  Paper Trading Mode")
    print("  Gemini API sessions: ~1 per run (unified agent)")
    print("  Portfolio state: local (no API calls for positions)")
    print("=" * 60)

    mode = sys.argv[1] if len(sys.argv) > 1 else None

    if mode == "--research":
        # Research only — no Gemini API cost
        run_research()
    elif mode == "--trade":
        # Trade only — uses existing signals.json
        run_trade()
    elif mode is None:
        # Full cycle: research first, then trade
        run_research()
        run_trade()
    else:
        print(f"Unknown argument: {mode}")
        print("Usage: python main.py [--research | --trade]")
        print("  (no args)    — run research + trade (full cycle)")
        print("  --research   — run overnight research only (no Gemini API)")
        print("  --trade      — run trade only (uses existing signals.json)")
        sys.exit(1)
