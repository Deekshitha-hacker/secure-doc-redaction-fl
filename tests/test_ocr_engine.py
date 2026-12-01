"""Tests for backend/ocr_engine.py.

Most tests use fake Tesseract output, so they run without Tesseract.
The last test runs real OCR and is skipped if Tesseract is not installed.
"""
import pytest
from PIL import Image, ImageDraw, ImageFont

from backend.config import get_settings
from backend.document_loader import PageImage
from backend.ocr_engine import (
    get_tesseract_version,
    group_words_into_lines,
    parse_tesseract_data,
    run_ocr,
    summarize_words,
)

# level, block, par, line, word, left, top, width, height, conf, text
FAKE_ROWS = [
    (1, 0, 0, 0, 0, 0, 0, 500, 100, "-1", ""),        # page row
    (4, 1, 1, 1, 0, 10, 10, 200, 30, "-1", ""),       # line row
    (5, 1, 1, 1, 1, 10, 10, 40, 20, "96.5", "Name:"),
    (5, 1, 1, 1, 2, 60, 12, 50, 18, "88", "Jane"),
    (5, 1, 1, 1, 3, 120, 11, 30, 19, "95", " "),      # blank word: skipped
    (5, 1, 1, 2, 1, 10, 50, 45, 20, "42", "Doe"),     # second line, low confidence
]
KEYS = ["level", "block_num", "par_num", "line_num", "word_num",
        "left", "top", "width", "height", "conf", "text"]


def fake_data() -> dict:
    return {key: [row[i] for row in FAKE_ROWS] for i, key in enumerate(KEYS)}


def test_parse_keeps_only_real_words():
    words = parse_tesseract_data(fake_data(), page_number=3)
    assert [w.text for w in words] == ["Name:", "Jane", "Doe"]
    assert words[0].confidence == 96.5
    assert all(w.page_number == 3 for w in words)
    assert words[1].right == 110 and words[1].bottom == 30


def test_group_words_into_lines():
    words = parse_tesseract_data(fake_data(), page_number=1)
    lines = group_words_into_lines(words)
    assert [line.text for line in lines] == ["Name: Jane", "Doe"]
    first = lines[0]
    assert (first.left, first.top, first.width, first.height) == (10, 10, 100, 20)
    assert first.word_indices == [0, 1]


def test_summary_counts_low_confidence():
    words = parse_tesseract_data(fake_data(), page_number=1)
    summary = summarize_words(words, low_confidence_threshold=60)
    assert summary.word_count == 3
    assert summary.mean_confidence == pytest.approx((96.5 + 88 + 42) / 3)
    assert summary.low_confidence_count == 1


def test_summary_of_empty_page():
    summary = summarize_words([], low_confidence_threshold=60)
    assert summary.word_count == 0
    assert summary.mean_confidence == 0.0


TESSERACT_AVAILABLE = get_tesseract_version(get_settings().tesseract_cmd) is not None


@pytest.mark.skipif(not TESSERACT_AVAILABLE, reason="Tesseract OCR is not installed")
def test_real_ocr_reads_synthetic_text():
    image = Image.new("RGB", (900, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 70), "Synthetic Invoice 2026", fill="black", font=ImageFont.load_default(size=48))
    page = PageImage(page_number=1, image=image, source_type="png", scale_x=1.0, scale_y=1.0)

    words = run_ocr(page, lang="eng", timeout_seconds=60)

    assert "Synthetic" in [w.text for w in words]
    for w in words:
        assert 0 <= w.left and w.right <= 900
        assert 0 <= w.top and w.bottom <= 200
        assert 0 <= w.confidence <= 100
        assert w.page_number == 1