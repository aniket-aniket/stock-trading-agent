"""Print the complete system architecture and schedule."""
import pytz
from datetime import datetime

ET = pytz.timezone("America/New_York")
now_et = datetime.now(ET)

print("=" * 75)
print("  STOCK TRADING AGENT - COMPLETE SYSTEM ARCHITECTURE")
print(f"  Status: RUNNING | PID: 32132 | {now_et.strftime('%A %Y-%m-%d %H:%M %Z')}")
print("=" * 75)

print("""
  SYSTEM FLOW:

  [Web Sources] --> [ANALYSIS AGENT] --> signals.json --> [TRADING AGENT] --> [BROKER]
   SEC/Reddit/       (always running)    (pre-computed     (Gemini API)      (Alpaca)
   Finviz/GitHub      scans every 10m     strategy)         5x/day stocks     buy/sell
   yfinance/macro                                           6x/day crypto
""")

print("=" * 75)
print("  AGENT 1: CONTINUOUS ANALYSIS AGENT (brain)")
print("=" * 75)
print("""
  File:     agents/analysis_agent.py
  Runs:     24/7 in background thread (NEVER stops)
  Interval: 1 min (market hours 09:30-16:00 ET)
            10 min (off-hours & weekends)
  Output:   data/signals.json

  HOW IT WORKS (each cycle):

    Step 1: BUILD DYNAMIC WATCHLIST (72+ symbols)
      +--S&P 500 top by market cap per sector (Wikipedia scrape)
      +--Top crypto by market cap (CoinGecko API)
      +--ETFs by macro regime (config registry)
      +--Stocks with earnings in next 14 days (yfinance)
      +--Theme stocks from ETF holdings (AI, quantum, cyber...)
      +--Web-discovered stocks (SEC, Reddit, Finviz, GitHub)

    Step 2: SCAN MACRO REGIME
      +--VIX level -> risk_on / cautious / risk_off
      +--Fear & Greed Index (0-100)
      +--10Y Treasury yield, S&P 500 trend, oil, gold

    Step 3: SCAN TECHNICALS for ALL 72+ symbols
      +--RSI, MACD, SMA-20, SMA-50 per symbol
      +--Apply 3-tier buy rules:

        TIER 1 CAPITULATION BUY:
          RSI < 25 + mega cap ($50B+)
          SMA-50 rule WAIVED (in selloffs everything is below it)
          Conviction: 0.3-0.5 --> STRONG BUY
          Example: AAPL at RSI 23.6 with $3.6T market cap

        TIER 2 OVERSOLD BUY:
          RSI < 35 + within 10% of SMA-50 OR above SMA-20
          Conviction: 0.2-0.4 --> BUY
          Example: CAT at RSI 30.0, 2.4% below SMA-50

        TIER 3 TREND BUY:
          RSI 35-60 + above SMA-50 + bullish MACD
          Conviction: 0.2-0.35 --> BUY

        SELL SIGNALS:
          RSI > 75 --> partial sell (50% of position)
          RSI > 80 --> full exit
          Stop-loss: 7% large cap, 10% small cap

    Step 4: SCAN EARNINGS CALENDAR
      +--Find stocks reporting within 7 days
      +--Beat rate >= 75% + positive avg surprise = pre-earnings buy

    Step 5: WEB INTELLIGENCE (every 30 min)
      A. SEC EDGAR:  S-1/IPO filings (earliest possible signal)
      B. Reddit:     Buzz from WSB, stocks, pennystocks (5 subs)
      C. Finviz:     Small/micro cap unusual volume & gainers
      D. GitHub:     Trending repos -> public company mapping
      Scoring: 1 source=0.15, 2 sources=0.3, 3+ sources=0.5+

    Step 6: MERGE, SCORE & WRITE signals.json
      +--Deduplicate by symbol, keep highest conviction
      +--Boost conviction for multi-signal convergence
      +--Categorize: strong_buys / buys / watches / sells
      +--Trading agent reads this at session start
""")

print("=" * 75)
print("  AGENT 2: TRADING AGENT (executor - Claude API)")
print("=" * 75)
print("""
  File:     agents/trading_agent.py
  Model:    Claude (Anthropic API) with 20 tools
  Runs:     5 sessions/day Mon-Fri (holidays auto-skipped)

  SCHEDULE:
    +----------+------------+----------------------------------------+
    | ET Time  | Session    | Purpose                                |
    +----------+------------+----------------------------------------+
    | 09:35    | Open       | Opening momentum, overnight gaps       |
    | 10:45    | Mid-Morn   | Early trends, react to morning news    |
    | 12:00    | Midday     | Lunch reversals, rebalance positions   |
    | 13:30    | Afternoon  | Institutional flow, new trends         |
    | 15:20    | Pre-Close  | Last trading window, EOD positioning   |
    +----------+------------+----------------------------------------+

  HOW IT WORKS (each session):

    1. READ pre-computed signals from data/signals.json
       -> Knows strong_buys, buys, sells BEFORE it starts
       -> No wasted time researching from scratch

    2. CLAUDE AGENTIC LOOP (fully autonomous):
       Claude receives: watchlist + pre-computed signals + rules
       Then calls tools in a loop until done:

       RESEARCH TOOLS (14):
         get_stock_price, get_technical_indicators,
         get_news_headlines, get_macro_snapshot,
         get_fear_greed_index, get_futures_snapshot,
         get_world_news, get_earnings_calendar,
         screen_stocks, discover_theme_stocks,
         scan_emerging_stocks, get_social_buzz,
         scan_breakthrough_news, compute_position_size

       RISK TOOLS (3):
         check_position_size, check_daily_loss, cancel_all_orders

       EXECUTION TOOLS (3):
         place_order, get_order_status, get_portfolio

    3. KEY DECISION RULES:
       -> Acts on Tier 1/2/3 signals from analysis agent
       -> Cash > 50% + oversold stocks exist = MUST deploy capital
       -> Tech allocation must stay 10-30% (NEVER 0%)
       -> Max 20% per position, max 40% per sector
       -> Daily loss limit 2% = halt all trading
       -> Pre-earnings: 7 days + 75% beat rate = BUY

    4. EXECUTE via Alpaca broker (paper trading)
       -> Sends notification per trade
       -> Logs reasoning for every buy/sell/hold
""")

print("=" * 75)
print("  AGENT 3: CRYPTO TRADING (24/7)")
print("=" * 75)
print("""
  File:     agents/trading_agent.py (same agent, crypto-only watchlist)
  Runs:     6 sessions/day, EVERY day including weekends

  SCHEDULE:
    +----------+-------------------------------------------+
    | ET Time  | Purpose                                   |
    +----------+-------------------------------------------+
    | 00:00    | Midnight  - Asian market overlap           |
    | 04:00    | Early AM  - European market open           |
    | 08:00    | Pre-mkt   - US pre-open sentiment          |
    | 12:00    | Midday    - US market active                |
    | 16:00    | US close  - Post-market crypto moves       |
    | 20:00    | Evening   - Asian market pre-open           |
    +----------+-------------------------------------------+

  Watchlist: BTC/USD, ETH/USD, XRP/USD, SOL/USD, BNB/USD...
  (discovered dynamically via CoinGecko, top by market cap)

  Special crypto rules:
    - Fractional quantities (0.05 BTC, 1.5 ETH)
    - Lower conviction (0.3-0.5) due to higher volatility
    - 24/7 operation, no market holidays
""")

print("=" * 75)
print("  AGENT 4: EOD SUMMARY (no trading)")
print("=" * 75)
print("""
  File:     scheduler.py -> run_eod_summary()
  Runs:     15:50 ET daily (Mon-Fri only)

  What it does:
    1. Fetches final portfolio state (equity, cash, positions)
    2. Saves snapshot to data/portfolio_history.json
    3. Calculates daily return (% change from prior day)
    4. Generates weekly summary
    5. Sends EOD notification
""")

print("=" * 75)
print("  DATA SOURCES (all dynamic, ZERO hardcoded tickers)")
print("=" * 75)
print("""
  Source                Cache TTL    Symbols     Method
  --------------------  ----------   ---------   ----------------
  S&P 500 Wikipedia     24 hours     ~25 stocks  Web scrape
  CoinGecko API         1 hour       5 crypto    REST API
  ETF Registry          static       10 ETFs     Config file
  Earnings Scanner      30 min       8-15        yfinance calendar
  Theme ETF Holdings    24 hours     ~9          yfinance funds
  SEC EDGAR             12 hours     ~47 IPOs    EFTS search API
  Reddit (5 subs)       30 min       ~20         Public JSON API
  Finviz Screener       1 hour       ~20         Web scrape
  GitHub Trending       6 hours      ~10         Web scrape
  --------------------------------------------------------
  TOTAL MONITORED:                   72+ symbols
""")

print("=" * 75)
print("  DAILY ACTIVITY COUNT")
print("=" * 75)
print("""
                           Weekday    Weekend
  Analysis scans:          ~74        ~48
  Stock trading sessions:  5          0
  Crypto trading sessions: 6          6
  Web intel scans:         ~48        ~48
  EOD snapshots:           1          0
  -----------------------------------------
  Total actions/day:       ~86        ~54

  Portfolio: $97,896 equity | 6 positions + cash
  Broker: Alpaca (paper trading mode)
""")
