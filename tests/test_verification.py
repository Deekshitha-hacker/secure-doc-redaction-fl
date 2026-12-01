import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from backend.config import get_settings
from backend.export_handler import export_pdf
from backend.ocr_engine import get_tesseract_version
from verification.leakage_checker import check_leakage

pytestmark = pytest.mark.skipif(
    get_tesseract_version(get_settings().tesseract_cmd) is None,
    reason="Tesseract OCR is not installed")

SECRET = "asha.k@example.com"


def page_image(text):
    image = Image.new("RGB", (1200, 300), "white")
    ImageDraw.Draw(image).text((60, 100), text, fill="black",
                               font=ImageFont.load_default(size=56))
    return image


def test_clean_output_passes():
    report = check_leakage(export_pdf([page_image("Thank you for visiting")]), [SECRET])
    assert report.passed, report.findings


def test_leak_is_found_and_masked():
    report = check_leakage(export_pdf([page_image(SECRET)]), [SECRET])
    assert not report.passed
    assert all(SECRET not in f.detail for f in report.findings)


def test_hidden_text_and_metadata_are_found():
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "hidden", render_mode=3)
    doc.set_metadata({"author": "someone"})
    report = check_leakage(doc.tobytes(), [])
    assert {"text_layer", "metadata"} <= {f.check for f in report.findings}


def test_export_has_no_text_layer():
    with pymupdf.open(stream=export_pdf([page_image(SECRET)]), filetype="pdf") as doc:
        assert not doc[0].get_text().strip()
