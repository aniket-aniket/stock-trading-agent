"""
Watchdog — ensures scheduler.py is ALWAYS running.

Called by Windows Task Scheduler every 5 minutes (and at boot/login).
If the scheduler process is dead or missing, restarts it using pythonw.exe
(headless — no console window to accidentally close).

Also handles stale PID files and logs every action.
"""

import logging
import logging.handlers
import os
import subprocess
import sys
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
_PID_FILE = os.path.join(_ROOT, "scheduler.pid")
_LOCK_FILE = os.path.join(_ROOT, "watchdog.lock")
_LOG_FILE = os.path.join(_ROOT, "logs", "watchdog.log")
_SCHEDULER = os.path.join(_ROOT, "scheduler.py")
_PYTHON = sys.executable  # Same Python that runs this watchdog

os.makedirs(os.path.join(_ROOT, "logs"), exist_ok=True)

# Rotating log: 5 MB, keep 3 backups
handler = logging.handlers.RotatingFileHandler(
    _LOG_FILE, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
)
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(message)s"))
logger = logging.getLogger("watchdog")
logger.setLevel(logging.INFO)
logger.addHandler(handler)


def _is_process_alive(pid: int) -> bool:
    """Check if a process with the given PID is alive (Windows-safe)."""
    if pid <= 0:
        return False
    try:
        # On Windows, OpenProcess + check. On Unix, kill(pid, 0).
        if sys.platform == "win32":
            import ctypes
            kernel32 = ctypes.windll.kernel32
            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(
                SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid
            )
            if handle:
                kernel32.CloseHandle(handle)
                return True
            return False
        else:
            os.kill(pid, 0)
            return True
    except (OSError, PermissionError):
        return False


def _is_python_scheduler(pid: int) -> bool:
    """Verify that the PID is actually running scheduler.py (not a recycled PID)."""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue).Path"],
            capture_output=True, text=True, timeout=10
        )
        proc_path = result.stdout.strip().lower()
        return "python" in proc_path
    except Exception:
        # If we can't verify, assume alive to avoid double-starts
        return _is_process_alive(pid)


def _read_pid() -> int | None:
    """Read PID from file, return None if missing/invalid."""
    try:
        with open(_PID_FILE) as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError):
        return None


def _acquire_lock() -> bool:
    """
    Prevent multiple watchdog instances from racing.
    Uses a simple lock file with a timestamp — stale locks (>5 min) are broken.
    """
    try:
        if os.path.exists(_LOCK_FILE):
            age = time.time() - os.path.getmtime(_LOCK_FILE)
            if age < 300:  # 5 minutes
                logger.info(f"Another watchdog holds the lock ({age:.0f}s old) — exiting")
                return False
            logger.warning(f"Breaking stale watchdog lock ({age:.0f}s old)")
        with open(_LOCK_FILE, "w") as f:
            f.write(str(os.getpid()))
        return True
    except Exception as exc:
        logger.error(f"Lock acquire failed: {exc}")
        return False


def _release_lock():
    try:
        os.remove(_LOCK_FILE)
    except OSError:
        pass


def _start_scheduler():
    """Start scheduler.py headless using pythonw.exe (no console window)."""
    # Prefer pythonw.exe for truly headless operation
    pythonw = _PYTHON.replace("python.exe", "pythonw.exe")
    if not os.path.exists(pythonw):
        pythonw = _PYTHON  # Fall back to python.exe

    logger.info(f"Starting scheduler: {pythonw} {_SCHEDULER}")

    # Use CREATE_NO_WINDOW + DETACHED_PROCESS so it survives terminal closure
    creation_flags = 0
    if sys.platform == "win32":
        CREATE_NO_WINDOW = 0x08000000
        DETACHED_PROCESS = 0x00000008
        creation_flags = CREATE_NO_WINDOW | DETACHED_PROCESS

    proc = subprocess.Popen(
        [pythonw, _SCHEDULER],
        cwd=_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    logger.info(f"Scheduler started — PID {proc.pid}")

    # Wait a moment and verify it's alive
    time.sleep(5)
    if _is_process_alive(proc.pid):
        logger.info(f"Scheduler confirmed alive (PID {proc.pid})")
    else:
        logger.error(f"Scheduler died immediately after start (PID {proc.pid})")


def main():
    logger.info("Watchdog check running")

    if not _acquire_lock():
        return

    try:
        pid = _read_pid()

        if pid is None:
            logger.warning("No PID file found — scheduler is not running")
            _start_scheduler()
            return

        if not _is_process_alive(pid):
            logger.warning(f"PID {pid} is dead — removing stale PID file and restarting")
            try:
                os.remove(_PID_FILE)
            except OSError:
                pass
            _start_scheduler()
            return

        if not _is_python_scheduler(pid):
            logger.warning(f"PID {pid} exists but is NOT Python — stale PID, restarting")
            try:
                os.remove(_PID_FILE)
            except OSError:
                pass
            _start_scheduler()
            return

        logger.info(f"Scheduler is alive (PID {pid}) — no action needed")

    except Exception as exc:
        logger.error(f"Watchdog error: {exc}", exc_info=True)
    finally:
        _release_lock()


if __name__ == "__main__":
    main()
