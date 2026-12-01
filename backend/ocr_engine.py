"""Run Tesseract OCR on page images and keep each word's position.

Tesseract returns one row per detected element. Rows with level 5 are
individual words; the other levels describe pages, blocks, paragraphs and
lines. We keep words only and remember their block/paragraph/line numbers
so words can be grouped back into lines.

Privacy note: pytesseract passes the image to the Tesseract program through
a temporary file in the system temp folder, which it deletes afterwards.
This is a known limitation to document in the threat model.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytesseract
from pytesseract import Output

from backend.document_loader import PageImage

WORD_LEVEL = 5


class OCRError(Exception):
    """Raised when OCR cannot be completed."""


@dataclass
class OCRWord:
    """One word found by OCR, with its box in image pixel coordinates."""

    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float       # 0 to 100
    page_number: int
    block_num: int
    par_num: int
    line_num: int
    word_num: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass
class OCRLine:
    """Words on the same line, joined together, with a combined box."""

    page_number: int
    text: str
    left: int
    top: int
    width: int
    height: int
    mean_confidence: float
    word_indices: list[int]   # positions of this line's words in the word list


@dataclass
class OCRSummary:
    """Simple statistics about the OCR result of one page."""

    word_count: int
    mean_confidence: float
    low_confidence_count: int


def configure_tesseract(tesseract_cmd: str) -> None:
    """Tell pytesseract where the Tesseract program is."""
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


def get_tesseract_version(tesseract_cmd: str) -> str | None:
    """Return the installed Tesseract version, or None if it cannot be found."""
    configure_tesseract(tesseract_cmd)
    try:
        return str(pytesseract.get_tesseract_version())
    except (pytesseract.TesseractNotFoundError, OSError):
        return None


def parse_tesseract_data(data: dict, page_number: int) -> list[OCRWord]:
    """Convert pytesseract's dictionary output into a list of OCRWord objects."""
    words: list[OCRWord] = []
    for i in range(len(data["text"])):
        if int(data["level"][i]) != WORD_LEVEL:
            continue
        text = str(data["text"][i]).strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if confidence < 0:   # -1 means "not a real word"
            continue
        words.append(
            OCRWord(
                text=text,
                left=int(data["left"][i]),
                top=int(data["top"][i]),
                width=int(data["width"][i]),
                height=int(data["height"][i]),
                confidence=confidence,
                page_number=page_number,
                block_num=int(data["block_num"][i]),
                par_num=int(data["par_num"][i]),
                line_num=int(data["line_num"][i]),
                word_num=int(data["word_num"][i]),
            )
        )
    return words


def run_ocr(page: PageImage, lang: str = "eng", timeout_seconds: int = 120) -> list[OCRWord]:
    """Run Tesseract on one page and return its words with boxes."""
    try:
        data = pytesseract.image_to_data(
            page.image,
            lang=lang,
            config="--oem 1 --psm 3",
            output_type=Output.DICT,
            timeout=timeout_seconds,
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRError("Tesseract OCR is not installed or could not be found.") from exc
    except pytesseract.TesseractError as exc:
        raise OCRError("Tesseract reported an error while reading the page.") from exc
    except RuntimeError as exc:   # pytesseract raises RuntimeError on timeout
        raise OCRError(
            f"OCR took longer than {timeout_seconds} seconds and was stopped."
        ) from exc
    return parse_tesseract_data(data, page.page_number)


def group_words_into_lines(words: list[OCRWord]) -> list[OCRLine]:
    """Group words that Tesseract placed on the same line."""
    groups: dict[tuple[int, int, int, int], list[int]] = {}
    for index, word in enumerate(words):
        key = (word.page_number, word.block_num, word.par_num, word.line_num)
        groups.setdefault(key, []).append(index)

    lines: list[OCRLine] = []
    for (page_number, _, _, _), indices in groups.items():
        members = [words[i] for i in indices]
        left = min(w.left for w in members)
        top = min(w.top for w in members)
        right = max(w.right for w in members)
        bottom = max(w.bottom for w in members)
        lines.append(
            OCRLine(
                page_number=page_number,
                text=" ".join(w.text for w in members),
                left=left,
                top=top,
                width=right - left,
                height=bottom - top,
                mean_confidence=sum(w.confidence for w in members) / len(members),
                word_indices=indices,
            )
        )
    return lines


def summarize_words(words: list[OCRWord], low_confidence_threshold: int) -> OCRSummary:
    """Count words, average confidence and low-confidence words."""
    if not words:
        return OCRSummary(word_count=0, mean_confidence=0.0, low_confidence_count=0)
    return OCRSummary(
        word_count=len(words),
        mean_confidence=sum(w.confidence for w in words) / len(words),
        low_confidence_count=sum(1 for w in words if w.confidence < low_confidence_threshold),
    )