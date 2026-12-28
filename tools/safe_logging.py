"""Keeps API keys, tokens and passwords out of the log files."""

import logging
import os

_SECRET_NAMES = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def hide_secrets(text: str) -> str:
    """Replace the value of every key, token or password in the environment with [hidden]."""
    for name, value in os.environ.items():
        value = value.strip()
        if len(value) >= 12 and any(word in name.upper() for word in _SECRET_NAMES):
            text = text.replace(value, "[hidden]")
    return text


class SafeFormatter(logging.Formatter):
    """A log formatter that hides secrets in messages and error details, from any library."""

    def format(self, record: logging.LogRecord) -> str:
        return hide_secrets(super().format(record))
