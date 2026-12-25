import os
import warnings
from dotenv import load_dotenv

# Suppress pandas/yfinance deprecation warnings (e.g. Timestamp.utcnow)
_original_showwarning = warnings.showwarning

def _suppress_deprecated_warnings(message, category, filename, lineno, file=None, line=None):
    msg_str = str(message)
    cat_str = str(category)
    if "Timestamp.utcnow" in msg_str or "Pandas4Warning" in cat_str or "RequestsDependencyWarning" in cat_str:
        return
    _original_showwarning(message, category, filename, lineno, file, line)

warnings.showwarning = _suppress_deprecated_warnings
warnings.filterwarnings("ignore", message=".*Timestamp.utcnow is deprecated.*")

# Explicitly load .env from the project root, not the current working directory.
# The scheduler runs as a background process whose cwd may not be the project root.
# Secrets live only in .env (gitignored). Never write real keys in this file.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"), override=True)

# ---------------------------------------------------------------------------
# Gemini API
# ---------------------------------------------------------------------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Backward compatibility for older code that still imports ANTHROPIC_API_KEY.
ANTHROPIC_API_KEY = GEMINI_API_KEY

# Gemini model used by the trading agent.
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

# Local Ollama model for research checks and second opinions (optional).
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:12b")

# ---------------------------------------------------------------------------
# Alpaca paper trading
# ---------------------------------------------------------------------------

ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")

ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")

ALPACA_BASE_URL = os.getenv(
    "ALPACA_BASE_URL",
    "https://paper-api.alpaca.markets/v2",
)

# ---------------------------------------------------------------------------
# Trading config
# ---------------------------------------------------------------------------

PORTFOLIO_BUDGET = float(os.getenv("PORTFOLIO_BUDGET", 5000))
MAX_POSITION_SIZE = float(os.getenv("MAX_POSITION_SIZE", 0.20))
MAX_DAILY_LOSS = float(os.getenv("MAX_DAILY_LOSS", 0.02))

# Mock mode: True only when no Alpaca API key is available.
MOCK_MODE = not bool(ALPACA_API_KEY)

# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------

# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Email
EMAIL_FROM = os.getenv("EMAIL_FROM", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_TO = os.getenv("EMAIL_TO", "")

# Pushover
PUSHOVER_USER_KEY = os.getenv("PUSHOVER_USER_KEY", "")
PUSHOVER_API_TOKEN = os.getenv("PUSHOVER_API_TOKEN", "")
