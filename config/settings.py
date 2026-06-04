import os
from dotenv import load_dotenv

# Explicitly load .env from the project root, not the current working directory.
# The scheduler runs as a background process whose cwd may not be the project root.
# Without this, ANTHROPIC_API_KEY and other secrets silently default to "" and
# the trading session skips with "no API key".
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"), override=True)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

PORTFOLIO_BUDGET = float(os.getenv("PORTFOLIO_BUDGET", 5000))
MAX_POSITION_SIZE = float(os.getenv("MAX_POSITION_SIZE", 0.20))
MAX_DAILY_LOSS = float(os.getenv("MAX_DAILY_LOSS", 0.02))

# Claude model to use for the trading agent
MODEL = "claude-opus-4-6"

# Mock mode: True when no Alpaca API key is set
MOCK_MODE = not bool(ALPACA_API_KEY)

# ---------------------------------------------------------------------------
# Notification credentials (all optional — leave blank to disable a channel)
# ---------------------------------------------------------------------------

# Telegram Bot (free — get token from @BotFather on Telegram)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Email — Gmail SMTP with App Password
EMAIL_FROM = os.getenv("EMAIL_FROM", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_TO = os.getenv("EMAIL_TO", "")

# Pushover (pushover.net — $5 one-time app purchase)
PUSHOVER_USER_KEY = os.getenv("PUSHOVER_USER_KEY", "")
PUSHOVER_API_TOKEN = os.getenv("PUSHOVER_API_TOKEN", "")
