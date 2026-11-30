"""Tests for backend/file_validation.py using small fake byte strings."""
import pytest

from backend.file_validation import detect_type, get_extension, validate_upload

ALLOWED = ("pdf", "png", "jpg", "jpeg")
MAX_BYTES = 1024  # 1 KB limit keeps tests fast

# Fake files: correct magic bytes followed by filler bytes.
FAKE_PDF = b"%PDF-1.7\n" + b"0" * 20
FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 20


@pytest.mark.parametrize(
    "filename, data, expected_type",
    [
        ("doc.pdf", FAKE_PDF, "pdf"),
        ("image.png", FAKE_PNG, "png"),
        ("photo.jpg", FAKE_JPEG, "jpeg"),
        ("PHOTO.JPEG", FAKE_JPEG, "jpeg"),
    ],
)
def test_valid_files_are_accepted(filename, data, expected_type):
    result = validate_upload(filename, data, MAX_BYTES, ALLOWED)
    assert result.is_valid
    assert result.detected_type == expected_type
    assert result.errors == []


def test_empty_file_is_rejected():
    result = validate_upload("empty.pdf", b"", MAX_BYTES, ALLOWED)
    assert not result.is_valid
    assert "File is empty." in result.errors


def test_oversized_file_is_rejected():
    big = FAKE_PDF + b"0" * MAX_BYTES
    result = validate_upload("big.pdf", big, MAX_BYTES, ALLOWED)
    assert not result.is_valid
    assert any("limit" in e for e in result.errors)


def test_disallowed_extension_is_rejected():
    result = validate_upload("program.exe", b"MZ" + b"0" * 20, MAX_BYTES, ALLOWED)
    assert not result.is_valid
    assert any("not allowed" in e for e in result.errors)


def test_renamed_file_is_rejected():
    # A PNG pretending to be a PDF
    result = validate_upload("fake.pdf", FAKE_PNG, MAX_BYTES, ALLOWED)
    assert not result.is_valid
    assert any("looks like 'png'" in e for e in result.errors)


def test_unknown_content_is_rejected():
    result = validate_upload("notes.png", b"hello world", MAX_BYTES, ALLOWED)
    assert not result.is_valid
    assert any("does not match" in e for e in result.errors)


def test_file_without_extension_is_rejected():
    result = validate_upload("README", FAKE_PDF, MAX_BYTES, ALLOWED)
    assert not result.is_valid
    assert "File has no extension." in result.errors


def test_sha256_matches_known_value():
    # Known SHA-256 of the bytes b"abc"
    result = validate_upload("x.pdf", b"abc", MAX_BYTES, ALLOWED)
    assert result.sha256 == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_helpers():
    assert get_extension("Report.Final.PDF") == "pdf"
    assert get_extension("noextension") == ""
    assert detect_type(FAKE_PNG) == "png"
    assert detect_type(b"random") is None