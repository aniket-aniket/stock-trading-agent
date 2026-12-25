"""
Test isolation. pytest loads this before any test or project module.

Tests must never reach the real broker account, notification channels, Gemini,
the local Ollama model, or the files the live system uses. Three layers:
  1. Credentials are blanked and .env is never loaded -> MockBroker, no channels.
  2. State, cache, log and PID files are redirected to a temporary folder.
  3. Anything that still tries to touch the real thing is blocked, and the test
     that did it fails (project code often swallows exceptions).
"""

import importlib
import importlib.util
import os
import shutil
import signal
import socket
import sys
from pathlib import Path

import dotenv
import pytest

ROOT = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── 1. Credentials ───────────────────────────────────────────────────────────
# config/settings.py calls load_dotenv(override=True), which would undo blanked
# variables. So: never load .env, and set every credential to "".
dotenv.load_dotenv = lambda *args, **kwargs: False

for _name in (
    "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
    "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "EMAIL_FROM", "EMAIL_PASSWORD",
    "EMAIL_TO", "PUSHOVER_USER_KEY", "PUSHOVER_API_TOKEN",
):
    os.environ[_name] = ""
for _name in ("PORTFOLIO_BUDGET", "MAX_POSITION_SIZE", "MAX_DAILY_LOSS"):
    os.environ.pop(_name, None)  # use the defaults the tests expect

from config import settings  # noqa: E402  (must come after the blanking above)

if not settings.MOCK_MODE or settings.GEMINI_API_KEY:
    pytest.exit("Refusing to run tests: real credentials are still loaded.", returncode=3)

# ── 3. Guards ────────────────────────────────────────────────────────────────
violations: list[str] = []

_PROTECTED = tuple(os.path.join(ROOT, p) for p in ("data", "logs", "scheduler.pid", ".env"))
_BLOCKED_HOSTS = ("alpaca.markets", "telegram.org", "pushover.net", "smtp.gmail.com",
                  "generativelanguage.googleapis.com")
_OLLAMA_PORT = 11434  # a real local model would make tests slow and unpredictable
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _is_protected(path) -> bool:
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    real = os.path.realpath(os.fsdecode(path))
    return any(real == p or real.startswith(p + os.sep) for p in _PROTECTED)


def _file_guard(event, args):
    if event == "open":
        path, mode, flags = args
        writing = any(c in (mode or "") for c in "wax+") or bool((flags or 0) & _WRITE_FLAGS)
        paths = (path,) if writing else ()
    elif event == "os.rename":  # also covers os.replace
        paths = args[:2]
    elif event in ("os.remove", "os.truncate", "os.rmdir"):
        paths = args[:1]
    else:
        return
    for path in paths:
        if _is_protected(path):
            violations.append(f"{event} on real file {os.fsdecode(path)}")
            raise PermissionError(f"Blocked by test isolation: {violations[-1]}")


sys.addaudithook(_file_guard)

_real_getaddrinfo = socket.getaddrinfo


def _guarded_getaddrinfo(host, *args, **kwargs):
    name = host.decode() if isinstance(host, bytes) else str(host or "")
    port = args[0] if args else kwargs.get("port")
    if port == _OLLAMA_PORT or any(name == h or name.endswith("." + h) for h in _BLOCKED_HOSTS):
        violations.append(f"connection to {name}")
        raise ConnectionError(f"Blocked by test isolation: {violations[-1]}")
    return _real_getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = _guarded_getaddrinfo


# ── 2. Files ─────────────────────────────────────────────────────────────────
_MODULES_WITH_FILES = (
    "tools.local_portfolio", "tools.risk_manager", "tools.portfolio_tracker",
    "tools.stock_screener", "tools.web_intelligence", "tools.emerging_trends",
    "agents.analysis_agent",
)


def _redirect_data_paths(module, data_dir: Path) -> None:
    """Point every module-level path under data/ at the temporary folder."""
    real_data = os.path.join(ROOT, "data")
    for name, value in list(vars(module).items()):
        if isinstance(value, (str, Path)) and os.path.isabs(value):
            real = os.path.realpath(value)
            if real == real_data or real.startswith(real_data + os.sep):
                setattr(module, name, type(value)(data_dir / os.path.relpath(real, real_data)))


def _load_scheduler(workdir: Path) -> None:
    """
    Import scheduler.py from a temporary copy. Importing it writes scheduler.pid,
    redirects stdout to a log and installs a signal handler; the copy keeps the
    first two away from a running scheduler, and the rest is undone here.
    """
    copy = workdir / "scheduler.py"
    shutil.copy(os.path.join(ROOT, "scheduler.py"), copy)
    saved = sys.stdout, sys.stderr, signal.getsignal(signal.SIGTERM), list(sys.path)
    spec = importlib.util.spec_from_file_location("scheduler", copy)
    module = importlib.util.module_from_spec(spec)
    sys.modules["scheduler"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.stdout, sys.stderr = saved[0], saved[1]
        signal.signal(signal.SIGTERM, saved[2])
        sys.path[:] = saved[3]


@pytest.fixture(scope="session", autouse=True)
def _isolated_files(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("project")
    (workdir / "data").mkdir()
    (workdir / "logs").mkdir()
    previous = os.getcwd()
    os.chdir(workdir)  # some modules write to relative "logs/" and "data/"
    for name in _MODULES_WITH_FILES:
        _redirect_data_paths(importlib.import_module(name), workdir / "data")
    tracker = importlib.import_module("tools.portfolio_tracker")
    tracker.portfolio_tracker._history_file = tracker._HISTORY_FILE
    _load_scheduler(workdir)
    yield workdir
    os.chdir(previous)


@pytest.fixture(autouse=True)
def isolation_violations():
    """Fail any test that tried to reach a real file or service."""
    violations.clear()
    yield violations
    if violations:
        pytest.fail("Test isolation violated: " + "; ".join(violations))
