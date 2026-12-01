"""
Phase 4: rule-based detector.

Two entry points:
  detect_in_text(text)   -> detections with character positions
  detect_in_words(words) -> same, plus the OCR words/boxes each detection covers

A "word" is a dict like the rows pytesseract.image_to_data gives:
  {"text": "SBIN0001234", "left": 120, "top": 340, "width": 95, "height": 18,
   "page": 1, "block_num": 1, "par_num": 1, "line_num": 3}
Missing keys default to 0.
"""
from dataclasses import dataclass, field

from detection.patterns import PATTERNS


@dataclass
class Detection:
    entity_type: str
    text: str
    start: int
    end: int
    score: float
    source: str = "regex"
    word_indices: list[int] = field(default_factory=list)
    boxes: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Text-level detection
# ---------------------------------------------------------------------------

def detect_in_text(text: str) -> list[Detection]:
    candidates: list[Detection] = []
    for spec in PATTERNS:
        for match in spec.regex.finditer(text):
            value = match.group(0)
            if spec.validator is not None and not spec.validator(value):
                continue  # looked right, failed the checksum -> ignore
            candidates.append(
                Detection(spec.entity_type, value, match.start(), match.end(), spec.score)
            )
    return _resolve_overlaps(candidates)


def _resolve_overlaps(candidates: list[Detection]) -> list[Detection]:
    """If two detections overlap, keep the higher score (then the longer one)."""
    ordered = sorted(candidates, key=lambda d: (-d.score, -(d.end - d.start), d.start))
    kept: list[Detection] = []
    for det in ordered:
        if all(det.end <= k.start or det.start >= k.end for k in kept):
            kept.append(det)
    return sorted(kept, key=lambda d: d.start)


# ---------------------------------------------------------------------------
# Word-level detection (OCR output -> boxes)
# ---------------------------------------------------------------------------

def build_text_index(words: list[dict]) -> tuple[str, list]:
    """
    Join OCR words into one string.
    Words on the same line are joined with a space, new lines with '\\n'.
    Returns the string and, for each word, its (start, end) position or None.
    """
    parts: list[str] = []
    spans: list = []
    pos = 0
    prev_line = None
    for word in words:
        text = str(word.get("text", "")).strip()
        if not text:
            spans.append(None)
            continue
        line_key = (
            word.get("page", 0),
            word.get("block_num", 0),
            word.get("par_num", 0),
            word.get("line_num", 0),
        )
        if parts:
            parts.append(" " if line_key == prev_line else "\n")
            pos += 1
        spans.append((pos, pos + len(text)))
        parts.append(text)
        pos += len(text)
        prev_line = line_key
    return "".join(parts), spans


def detect_in_words(words: list[dict]) -> list[Detection]:
    text, spans = build_text_index(words)
    detections = detect_in_text(text)
    for det in detections:
        for i, span in enumerate(spans):
            if span is None:
                continue
            start, end = span
            if start < det.end and end > det.start:   # word overlaps detection
                det.word_indices.append(i)
                w = words[i]
                det.boxes.append(
                    {k: w.get(k, 0) for k in ("page", "left", "top", "width", "height")}
                )
    return detections


# ---------------------------------------------------------------------------
# Manual demo:  python -m detection.regex_detector
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample = (
        "Contact asha.k@example.com or +91 98765 43210. "
        "PAN ABCPE1234F, IFSC SBIN0001234, card 4111 1111 1111 1111, "
        "server 192.168.1.10, DOB 15/08/1998."
    )
    for d in detect_in_text(sample):
        print(f"{d.entity_type:<12} {d.text:<24} score={d.score}")