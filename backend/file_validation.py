"""Validate uploaded files before any processing happens.

Checks performed (in order):
1. The file is not empty.
2. The file is not larger than the configured limit.
3. The file extension is allowed.
4. The file's real content (its "magic bytes") matches the extension.

We never trust the file name alone: renaming virus.exe to virus.pdf does
not change the bytes inside the file.

Limitation: magic bytes only check the start of the file. A file can have a
valid PDF header and still be malformed or malicious inside. Deeper parsing
checks are added in Phase 3 when we open documents with PyMuPDF.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import PurePath

# The first bytes of each supported file format.
MAGIC_SIGNATURES: dict[str, bytes] = {
    "pdf": b"%PDF-",
    "png": b"\x89PNG\r\n\x1a\n",
    "jpeg": b"\xff\xd8\xff",
}

# Which content type each allowed extension should contain.
EXTENSION_TO_TYPE: dict[str, str] = {
    "pdf": "pdf",
    "png": "png",
    "jpg": "jpeg",
    "jpeg": "jpeg",
}


@dataclass
class ValidationResult:
    """The outcome of validating one uploaded file."""

    filename: str
    size_bytes: int
    detected_type: str | None
    sha256: str
    is_valid: bool
    errors: list[str] = field(default_factory=list)


def get_extension(filename: str) -> str:
    """Return the lowercase extension without the dot, e.g. 'Report.PDF' -> 'pdf'."""
    return PurePath(filename).suffix.lower().lstrip(".")


def detect_type(data: bytes) -> str | None:
    """Identify the file type from its first bytes. Returns None if unknown."""
    for file_type, signature in MAGIC_SIGNATURES.items():
        if data.startswith(signature):
            return file_type
    return None


def validate_upload(
    filename: str,
    data: bytes,
    max_bytes: int,
    allowed_extensions: tuple[str, ...],
) -> ValidationResult:
    """Run all checks on one file and return a ValidationResult."""
    errors: list[str] = []
    size = len(data)
    extension = get_extension(filename)
    detected = detect_type(data)

    # Check 1 and 2: size
    if size == 0:
        errors.append("File is empty.")
    elif size > max_bytes:
        size_mb = size / (1024 * 1024)
        limit_mb = max_bytes / (1024 * 1024)
        errors.append(f"File is {size_mb:.1f} MB; the limit is {limit_mb:.0f} MB.")

    # Check 3: extension
    if extension == "":
        errors.append("File has no extension.")
    elif extension not in allowed_extensions:
        errors.append(f"Extension '.{extension}' is not allowed.")
    # Check 4: real content must match the extension (skip for empty files)
    elif size > 0:
        expected = EXTENSION_TO_TYPE.get(extension)
        if detected is None:
            errors.append("File content does not match any supported format.")
        elif detected != expected:
            errors.append(
                f"Extension is '.{extension}' but the content looks like '{detected}'."
            )

    # A fingerprint of the file. Useful later to prove which file was processed.
    sha256 = hashlib.sha256(data).hexdigest()

    return ValidationResult(
        filename=filename,
        size_bytes=size,
        detected_type=detected,
        sha256=sha256,
        is_valid=not errors,
        errors=errors,
    )