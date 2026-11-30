"""Application settings loaded from environment variables (.env file).

Keeping settings in one place means we never hard-code values like the
maximum upload size in several different files.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Read a local .env file if it exists. If it does not exist, nothing happens
# and the defaults below are used.
load_dotenv()

ALLOWED_EXTENSIONS: tuple[str, ...] = ("pdf", "png", "jpg", "jpeg")


def _read_positive_int(name: str, default: int) -> int:
    """Read an environment variable as a positive integer, or use the default."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class Settings:
    """All configurable settings for the app."""

    max_upload_mb: int
    allowed_extensions: tuple[str, ...] = ALLOWED_EXTENSIONS

    @property
    def max_upload_bytes(self) -> int:
        """Maximum upload size converted from megabytes to bytes."""
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    """Build the Settings object from environment variables."""
    return Settings(max_upload_mb=_read_positive_int("MAX_UPLOAD_MB", 20))