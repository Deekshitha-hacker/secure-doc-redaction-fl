"""Application settings loaded from environment variables (.env file).

Keeping settings in one place means we never hard-code values like the
maximum upload size or OCR resolution in several different files.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Read a local .env file if it exists. If not, the defaults below are used.
load_dotenv()

ALLOWED_EXTENSIONS: tuple[str, ...] = ("pdf", "png", "jpg", "jpeg")
DEFAULT_WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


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


def _read_text(name: str, default: str) -> str:
    """Read an environment variable as text, or use the default."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _find_tesseract() -> str:
    """Use TESSERACT_CMD if set, else the standard Windows path, else PATH."""
    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured:
        return configured
    if DEFAULT_WINDOWS_TESSERACT.exists():
        return str(DEFAULT_WINDOWS_TESSERACT)
    return "tesseract"


@dataclass(frozen=True)
class Settings:
    """All configurable settings for the app."""

    max_upload_mb: int
    tesseract_cmd: str
    ocr_lang: str
    ocr_dpi: int
    ocr_timeout_seconds: int
    max_pdf_pages: int
    max_image_pixels: int
    low_confidence_threshold: int
    allowed_extensions: tuple[str, ...] = ALLOWED_EXTENSIONS

    @property
    def max_upload_bytes(self) -> int:
        """Maximum upload size converted from megabytes to bytes."""
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    """Build the Settings object from environment variables."""
    return Settings(
        max_upload_mb=_read_positive_int("MAX_UPLOAD_MB", 20),
        tesseract_cmd=_find_tesseract(),
        ocr_lang=_read_text("OCR_LANG", "eng"),
        ocr_dpi=_read_positive_int("OCR_DPI", 300),
        ocr_timeout_seconds=_read_positive_int("OCR_TIMEOUT_SECONDS", 120),
        max_pdf_pages=_read_positive_int("MAX_PDF_PAGES", 20),
        max_image_pixels=_read_positive_int("MAX_IMAGE_PIXELS", 40_000_000),
        low_confidence_threshold=_read_positive_int("LOW_CONFIDENCE_THRESHOLD", 60),
    )