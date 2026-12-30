# Stock Trading Agent

An autonomous, AI-driven **paper-trading** system. It does all heavy market research overnight in pure Python (free data sources, zero API cost), then executes high-conviction trades the next morning with a **single Gemini API session** that handles stocks, ETFs, and crypto in one unified session.

> ⚠️ **Paper trading only.** Out of the box this runs against Alpaca's *paper* endpoint (or a built-in in-memory mock broker). It places **simulated** orders with **fake money**. Nothing here is financial advice, and the project is not wired to trade real funds. See [Safety & Disclaimers](#safety--disclaimers).

---

## Table of Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Daily schedule](#daily-schedule)
- [Repository layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Setup (any local machine)](#setup-any-local-machine)
- [Configuration (`.env`)](#configuration-env)
- [Running it](#running-it)
- [Keeping it alive (Windows watchdog)](#keeping-it-alive-windows-watchdog)
- [Notifications](#notifications)
- [Data & state files](#data--state-files)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Recent code changes](#recent-code-changes)
- [Safety & disclaimers](#safety--disclaimers)

---

## What it does

The system is built around one core idea: **research is cheap, LLM calls are expensive.** So it splits the work in two:

1. **Overnight research (02:00 ET)** — Pure Python. Builds a dynamic watchlist (no hardcoded tickers), scans macro regime, technicals, fundamentals, earnings, insider/options/sector signals, and web intelligence, then writes the best picks to `data/signals.json`. **Zero Gemini API cost.**
2. **Morning trade (09:35 ET)** — A single unified Gemini agent reads the pre-computed signals + your local portfolio state, validates its top picks with live tools, applies risk rules, and places trades across **stocks, ETFs, and crypto** in one session. **~1 Gemini API session per day.**

Everything is data-driven and dynamic:
- **No hardcoded tickers.** The watchlist is built fresh each run from the S&P 500 (Wikipedia), CoinGecko, an ETF registry, an earnings scanner, theme-ETF holdings, and web discovery (SEC EDGAR, Reddit, Finviz, GitHub).
- **All market data is free** — `yfinance`, CoinGecko, SEC EDGAR, Reddit JSON, Finviz.
- **Portfolio state is local** — positions/cash are tracked in `data/portfolio_state.json` and injected straight into the prompt, so Gemini never spends a tool round-trip just to check positions.

---

## Architecture

```
                       ┌──────────────────────────────────────┐
   FREE DATA SOURCES   │   PHASE 1 — OVERNIGHT RESEARCH 02:00  │
   yfinance ───────────▶  agents/analysis_agent.py             │
   CoinGecko ──────────▶    • dynamic watchlist (no hardcodes) │
   SEC EDGAR ──────────▶    • macro regime, technicals          │
   Reddit / Finviz ────▶    • fundamentals, earnings, edge sigs │   NO Gemini API
   GitHub trending ────▶    • web intelligence                  │   (pure Python)
                       │            │                           │
                       │            ▼                           │
                       │     data/signals.json  ◀── pre-digested │
                       └────────────┬─────────────────────────┘
                                    │
                       ┌────────────▼─────────────────────────┐
                       │   PHASE 2 — UNIFIED TRADE 09:35 ET    │
   local portfolio ───▶│  agents/unified_trading_agent.py      │
   data/portfolio_     │    • ONE Gemini agentic loop          │   ~1 Gemini API
   state.json          │    • stocks + ETFs + crypto + review   │   session / day
                       │    • risk gates → place_order          │
                       └────────────┬─────────────────────────┘
                                    │
                       ┌────────────▼─────────────────────────┐
                       │   BROKER (tools/broker.py)            │
                       │   Alpaca paper API  ──or──  MockBroker│
                       └───────────────────────────────────────┘
                                    │
                       Telegram / Email / Pushover notifications
```

**Key components**

| Layer | File(s) | Role |
|---|---|---|
| Scheduler | `scheduler.py` | Long-running process. Registers daily jobs (research, trade, EOD, trends) in local time converted from ET (DST-aware). Crash-isolated jobs, rotating logs, PID file. |
| Manual entry point | `main.py` | Run research and/or a trade on demand (`--research`, `--trade`, or full cycle). |
| Research brain | `agents/analysis_agent.py` | Builds signals overnight (pure Python). |
| Trading agent | `agents/unified_trading_agent.py` | The single Gemini session. Defines all tools + the system prompt with the full trading rulebook. |
| Agentic loop | `agents/agent_base.py` | Shared Gemini tool-use loop, signal loading, portfolio injection. Degrades gracefully to "skipped" if no `GEMINI_API_KEY`. |
| Broker | `tools/broker.py` | Alpaca paper trading, or an in-memory `MockBroker` when no Alpaca key is set. |
| Local state | `tools/local_portfolio.py` | Atomic JSON persistence of cash/positions/trade history. |
| Risk | `tools/risk_manager.py` | Position sizing (Tharp's %R), trailing stops, daily-loss halt, cycle scoring. |
| Watchlist | `tools/stock_screener.py`, `config/instruments.py` | Dynamic universe construction. |
| Buy scores | `agents/buy_gate.py`, `tools/crypto_signals.py` | Every buy must pass a score set in code: stocks from research less than 24 hours old, crypto from fixed rules. The AI cannot change it. |
| Data tools | `tools/market_data.py`, `macro_data.py`, `earnings_*.py`, `insider_tracker.py`, `options_flow.py`, `sector_rotation.py`, `web_intelligence.py`, `fundamental_health.py` | Free-source market intelligence. |
| Notifications | `tools/notifier.py` | Telegram / Email / Pushover dispatch (all optional). |
| Resilience | `watchdog.py`, `*.bat` | Windows Task Scheduler watchdog that restarts the scheduler if it dies. |

---

## Daily schedule

All times are **ET** (the scheduler converts them to your local clock automatically, handling DST):

| ET Time | Job | Gemini API? | Notes |
|---|---|---|---|
| **02:00** | Overnight research | ❌ No | Deep Python analysis → `data/signals.json` + morning briefing notification. Runs every day. |
| **09:35** | Unified trade session | ✅ ~1 session | Stocks + crypto + portfolio review. Weekdays only; holidays auto-skipped. Multiple trades allowed. |
| **15:30** | Afternoon sell check | ❌ No | Sells only: applies the stop-loss and overbought rules again in code (`agents/sell_check.py`). Trading days only. |
| **15:50** | End-of-day summary | ❌ No | Saves snapshot, computes daily/weekly return, sends summary. Weekdays only. |
| **18:00** | Emerging-trends scan | ❌ No | Scans Reddit/GitHub/arXiv/Finviz for the "next big thing" → Telegram. Runs every day. |

> **Note:** `show_schedule.py` prints an *older* multi-session architecture (5 stock sessions + 6 crypto sessions/day with a continuous analysis thread). The **authoritative, current** schedule is the once-a-day unified design in `scheduler.py` shown above. Treat `show_schedule.py` as legacy/illustrative.

---

## Repository layout

```
stock-trading-agent/
├── main.py                  # Manual run: research and/or trade
├── scheduler.py             # Long-running daily scheduler (the production entry point)
├── watchdog.py              # Restarts the scheduler if it dies (Windows Task Scheduler)
├── show_schedule.py         # Prints an architecture overview (legacy schedule numbers)
├── requirements.txt
├── .env.example             # Template — copy to .env and fill in
├── .gitignore               # .env, logs/, data/*.json, caches, scratch files
│
├── agents/
│   ├── agent_base.py             # Shared Gemini agentic loop
│   ├── unified_trading_agent.py  # THE trading agent (stocks+crypto+review)
│   ├── analysis_agent.py         # Overnight research brain
│   └── ... (stock/crypto/portfolio agents — some legacy/kept for compat)
│
├── config/
│   ├── settings.py          # Loads .env, exposes config constants
│   └── instruments.py       # ETF registry + crypto fallback list
│
├── tools/                   # All market-data, broker, risk, notifier tools
├── tests/                   # pytest suite
├── data/                    # Runtime state (gitignored): signals.json, portfolio_state.json
├── logs/                    # Rotating logs (gitignored)
└── *.bat                    # Windows start / watchdog install helpers
```

---

## Prerequisites

- **Python 3.13** (developed on 3.13.2). 3.10+ should work — the code uses `int | None` style unions.
- A **Gemini API key** (for the trading agent). Without it, the system still runs research and falls back to "skipped" for the trade step.
- *(Optional)* An **Alpaca paper-trading account** (free). Without Alpaca keys, the system uses a built-in `MockBroker` that simulates fills using live `yfinance` prices.
- *(Optional)* A network connection — all data sources are live and free.

---

## Setup (any local machine)

The project is path-agnostic — it resolves its own root via `__file__`, so you can clone it anywhere.

### 1. Clone

```bash
git clone https://github.com/aniket-aniket/stock-trading-agent.git
cd stock-trading-agent
```

### 2. Create a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**
```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install --no-deps alpaca-trade-api   # only needed to use an Alpaca paper account
```

`alpaca-trade-api` is installed separately because it pins an old `websockets` version that conflicts with `google-genai`. Without it, or without Alpaca keys, the project uses the built-in `MockBroker`.

Dependencies: `google-genai`, `alpaca-trade-api`, `yfinance`, `pandas`, `lxml`, `requests`, `python-dotenv`, `schedule`, `pytz`.

### 4. Configure secrets

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Then edit `.env` (see next section). **`.env` is gitignored and must never be committed.**

### 5. Smoke test

```bash
python main.py --research
```

This runs the free research phase and writes `data/signals.json`. No API key required.

---

## Configuration (`.env`)

All configuration lives in `.env` at the project root (loaded by `config/settings.py`). Every value has a safe default, so you only set what you need.

```ini
# ── Gemini (required for the trading agent) ─────────────────────────────
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.6-flash

# ── Local second opinion (optional — needs Ollama running) ─────────────
OLLAMA_MODEL=gemma4:12b    # download once with: ollama pull gemma4:12b

# ── Alpaca paper trading (optional — omit to use the MockBroker) ────────
ALPACA_API_KEY=
ALPACA_SECRET_KEY=
ALPACA_BASE_URL=https://paper-api.alpaca.markets   # PAPER endpoint

# ── Trading config ──────────────────────────────────────────────────────
PORTFOLIO_BUDGET=5000      # Starting cash for the MockBroker
MAX_POSITION_SIZE=0.20     # Max 20% of portfolio per position, counting shares already held
MAX_DAILY_LOSS=0.02        # Halt trading if daily loss exceeds 2%

# ── Notifications (all optional) ─────────────────────────────────────────
TELEGRAM_BOT_TOKEN=        # From @BotFather
TELEGRAM_CHAT_ID=
EMAIL_FROM=                # Gmail + App Password
EMAIL_PASSWORD=
EMAIL_TO=
PUSHOVER_USER_KEY=         # pushover.net
PUSHOVER_API_TOKEN=
```

**Behavior driven by config:**
- **No `ALPACA_API_KEY`** → `MOCK_MODE` is on; the in-memory `MockBroker` simulates trades starting from `PORTFOLIO_BUDGET`, pricing fills from live `yfinance` quotes.
- **No `GEMINI_API_KEY`** → research still runs; the trade session prints `No GEMINI_API_KEY — skipping`.
- **No notification creds** → those channels are silently disabled; the rest works.
- **Model** is set with `GEMINI_MODEL` and defaults to `gemini-3.6-flash`.
- **Local model** is set with `OLLAMA_MODEL` and defaults to `gemma4:12b` (7.7 GB, for a 16 GB machine). If Ollama or the model is missing, research skips this check and second opinions approve by default.

> ⚠️ Even though there's an `ALPACA_BASE_URL`, keep it on the **paper** endpoint. This project is designed and tested for simulated trading only.

---

## Running it

### Option A — Manual, one-shot (best for first runs / development)

```bash
python main.py              # full cycle: research, then trade
python main.py --research   # research only (no Gemini API cost)
python main.py --trade      # trade only (uses existing data/signals.json)
```

### Option B — The scheduler (production mode)

Runs forever, firing the daily jobs at their scheduled local times:

```bash
python scheduler.py
```

To run for a fixed period, add the last day. No new buys are made that day, everything is sold at 15:30 ET, and the scheduler stops:

```bash
python scheduler.py --sell-all-on 2027-01-12
```

Press **Ctrl+C** to stop. It writes a `scheduler.pid` file and logs to `logs/scheduler.log` (rotating, 50 MB × 5).

**Windows helpers:**
- `run_week.bat` — launches the scheduler in a console window.
- `start_trading.bat` — auto-start wrapper (used by Task Scheduler), with duplicate-instance guard.

> **Important (long-running process):** the scheduler does **not** hot-reload code. After **any** change to the project, kill the running scheduler and restart it, or it keeps executing the old code:
> ```bash
> # find + kill the old one, then relaunch
> cat scheduler.pid | xargs kill        # Windows Git Bash
> python scheduler.py &
> ```

---

## Keeping it alive (Windows watchdog)

`watchdog.py` ensures `scheduler.py` is always running. It checks the PID file, verifies the process is genuinely the Python scheduler (not a recycled PID), and restarts it **headless** via `pythonw.exe` if needed. A lock file prevents racing watchdog instances.

Install it as a set of Windows Task Scheduler tasks (run **once, as Administrator**):

```bat
install_watchdog.bat
```

This registers three triggers — at boot, at login, and every 5 minutes. Uninstall with `uninstall_watchdog.bat`.

> The watchdog and `.bat` files contain hardcoded Windows paths for the project folder and `python.exe`. **Edit those paths** before using them on a different machine. (`scheduler.py` / `main.py` themselves are path-agnostic and need no edits.)

---

## Notifications

`tools/notifier.py` dispatches to whichever channels you've configured:

- **Telegram** (free) — create a bot via **@BotFather**, grab the token, start a chat, then read your `chat_id` from `https://api.telegram.org/bot<TOKEN>/getUpdates`.
- **Email** — Gmail SMTP with an **App Password** (`myaccount.google.com/security`).
- **Pushover** — `pushover.net` ($5 one-time).

You get notified on: scheduler start/stop, the morning research briefing, every trade (with P&L on sells), risk-limit breaches, the session summary, the EOD summary, and the evening trends scan. Channels with empty creds are skipped silently.

---

## Data & state files

All under `data/` and **gitignored** (regenerated automatically):

| File | Written by | Purpose |
|---|---|---|
| `signals.json` | analysis agent (02:00) | Pre-computed strong-buys / buys / sells + macro/cycle context. |
| `portfolio_state.json` | `local_portfolio.py` | Cash, positions, last-100 trade history. Atomic writes (`.tmp` + rename). |
| `portfolio_history.json` | EOD summary | Daily equity snapshots for return calculations. |
| various caches | data tools | Cached API/scrape results with per-source TTLs. |

`logs/` holds rotating `scheduler.log`, `watchdog.log`, and a console redirect (so background `print()` never blocks on Windows).

---

## Testing

```bash
pip install pytest
python -m pytest
```

Tests live in `tests/` (`test_all.py`, `test_notifier.py`, `test_scheduler_utils.py`). The market data tests in `test_all.py` need a network connection. `conftest.py` isolates every run: `.env` is ignored, state files go to a temporary folder, and connections to Alpaca, Gemini and the notification services are blocked. The `MockBroker` makes the trade path fully testable without any real broker connection.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `No GEMINI_API_KEY — skipping` | `.env` missing or not in project root. `config/settings.py` loads `.env` explicitly from the project root; confirm the key is set. |
| Trades are simulated / `mode: mock` | No `ALPACA_API_KEY` set → `MockBroker`. Add paper keys to use Alpaca. |
| Trades fire 1 hour off in winter | This was a DST bug in `_et_to_local` — fixed; it now reads `tm_isdst` rather than the static `time.daylight` flag. Make sure you're on current code. |
| Code change didn't take effect | The scheduler is long-running and doesn't hot-reload. Kill + restart it (see [Running it](#running-it)). |
| Scheduler keeps dying on Windows | Install the watchdog (`install_watchdog.bat`) and check `logs/watchdog.log`. |
| Unicode/encoding errors in console | Handled — `agent_base.py` reconfigures stdout/stderr to UTF-8; the scheduler redirects output to a log file. |

---

## Recent code changes

The most recent commit touched these files (paper-trading hardening + cost reduction):

- **`scheduler.py`** — DST-correct ET→local time conversion; crash-isolated jobs; rotating logs + safe stdout redirect; PID file + signal handling; unified once-a-day schedule.
- **`agents/agent_base.py`** — shared agentic loop; injects local portfolio state into the prompt to avoid `get_portfolio` round-trips; graceful no-API-key fallback.
- **`config/settings.py`** — explicit `.env` loading from project root; `MOCK_MODE` derived from Alpaca key presence.
- **`tools/broker.py`** — `MockBroker` for keyless paper trading; fill polling; auto-persist to local state; per-trade notifications with sell P&L.
- **`tools/local_llm.py`** — optional local-LLM "second opinion" gate before buys (degrades gracefully when offline).
- **`tools/notifier.py`** — multi-channel dispatch (Telegram/Email/Pushover), all optional.

---

## Credits

Designed by [Gyan Prakash](https://github.com/DoNotBeYesMan). Implemented by Aniket under Gyan's direction.

---

## Safety & disclaimers

- **Paper trading only.** Default configuration uses Alpaca's paper endpoint or a mock broker. No real money is at risk and the project is not intended for live trading.
- **Not financial advice.** This is an engineering/research project. Nothing it outputs is a recommendation to buy or sell any security.
- **Keep `.env` private.** It holds your API keys in plaintext. It is gitignored — never commit it. If a key is ever exposed, **rotate it** at the provider (rotating it out of git history does not un-leak it).
- **Free data sources** (Reddit, Finviz, Wikipedia, SEC, GitHub) are scraped/polled with caching; respect their rate limits and terms of use.
- **You are responsible** for any use of this code, including any modification that points it at a live trading endpoint.
