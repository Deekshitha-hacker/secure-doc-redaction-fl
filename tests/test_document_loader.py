"""Tests for backend/document_loader.py using synthetic, in-memory documents."""
import io

import pymupdf
import pytest
from PIL import Image

from backend.document_loader import DocumentLoadError, load_document

DPI = 150           # lower than the app's 300 to keep tests fast
MAX_PAGES = 5
MAX_PIXELS = 40_000_000


def make_pdf(pages: int = 1) -> bytes:
    """Create a small synthetic PDF in memory (A4 = 595 × 842 points)."""
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Synthetic test page {i + 1}", fontsize=20)
    data = doc.tobytes()
    doc.close()
    return data


def make_png(width: int = 400, height: int = 200) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_pdf_pages_are_rendered():
    pages = load_document(make_pdf(pages=2), "pdf", DPI, MAX_PAGES, MAX_PIXELS)
    assert [p.page_number for p in pages] == [1, 2]
    first = pages[0]
    assert first.source_type == "pdf"
    assert first.image.mode == "RGB"
    assert abs(first.width - 595 * DPI / 72) <= 1
    assert abs(first.height - 842 * DPI / 72) <= 1


def test_pdf_scale_matches_dpi():
    page = load_document(make_pdf(), "pdf", DPI, MAX_PAGES, MAX_PIXELS)[0]
    assert page.scale_x == pytest.approx(DPI / 72, rel=0.01)
    assert page.scale_y == pytest.approx(DPI / 72, rel=0.01)


def test_too_many_pages_rejected():
    with pytest.raises(DocumentLoadError, match="pages"):
        load_document(make_pdf(pages=6), "pdf", DPI, MAX_PAGES, MAX_PIXELS)


def test_password_protected_pdf_rejected():
    doc = pymupdf.open()
    doc.new_page()
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-test",
        user_pw="user-test",
    )
    doc.close()
    with pytest.raises(DocumentLoadError, match="Password"):
        load_document(data, "pdf", DPI, MAX_PAGES, MAX_PIXELS)


def test_damaged_pdf_rejected():
    with pytest.raises(DocumentLoadError):
        load_document(b"%PDF-1.7\nthis is not a real pdf", "pdf", DPI, MAX_PAGES, MAX_PIXELS)


def test_oversized_pdf_page_rejected():
    with pytest.raises(DocumentLoadError, match="too large"):
        load_document(make_pdf(), "pdf", DPI, MAX_PAGES, max_pixels=10_000)


def test_png_loaded_as_single_page():
    pages = load_document(make_png(), "png", DPI, MAX_PAGES, MAX_PIXELS)
    assert len(pages) == 1
    page = pages[0]
    assert (page.width, page.height) == (400, 200)
    assert page.scale_x == 1.0 and page.scale_y == 1.0


def test_oversized_image_rejected():
    with pytest.raises(DocumentLoadError, match="too large"):
        load_document(make_png(300, 300), "png", DPI, MAX_PAGES, max_pixels=10_000)


def test_damaged_image_rejected():
    broken_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
    with pytest.raises(DocumentLoadError):
        load_document(broken_png, "png", DPI, MAX_PAGES, MAX_PIXELS)


def test_exif_rotation_is_applied():
    image = Image.new("RGB", (400, 200), "white")
    exif = image.getexif()
    exif[0x0112] = 6   # EXIF Orientation 6 = "rotate 90° to display"
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    page = load_document(buffer.getvalue(), "jpeg", DPI, MAX_PAGES, MAX_PIXELS)[0]
    assert (page.width, page.height) == (200, 400)