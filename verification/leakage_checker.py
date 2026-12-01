"""
Phase 9: independent check for leftover sensitive data.

A pass means "nothing was found", not proof that nothing remains.
"""
import re
from difflib import SequenceMatcher

from detection.regex_detector import detect_in_text
from verification.output_scanner import scan_output
from verification.verification_report import VerificationReport, mask

# Looser than Phase 4 on purpose, to catch OCR mistakes.
BROAD_PATTERNS = {
    "EMAIL_LIKE": re.compile(r"[\w.+-]+ ?@ ?[\w-]+\.\w{2,}"),
    "LONG_NUMBER": re.compile(r"(?<!\d)(?:\d[ .-]?){9,}\d(?!\d)"),
    "PAN_LIKE": re.compile(r"\b[A-Za-z]{5} ?\d{4} ?[A-Za-z]\b"),
    "IFSC_LIKE": re.compile(r"\b[A-Z]{4}[0O][A-Z0-9]{2}\d{4}\b"),
}


def _normalise(value: str) -> str:
    value = re.sub(r"[^a-z0-9]", "", value.lower())
    return value.translate(str.maketrans("oils", "0115"))   # common OCR confusions


def _contains(haystack: str, needle: str) -> bool:
    if len(needle) < 4:
        return False
    if needle in haystack:
        return True
    if len(needle) < 6:
        return False
    n = len(needle)
    return any(SequenceMatcher(None, needle, haystack[i:i + n], autojunk=False).ratio() >= 0.85
               for i in range(max(1, len(haystack) - n + 1)))


def check_leakage(data: bytes, removed_values: list, kept_values: list = (),
                  extra_detector=None, lang: str = "eng") -> VerificationReport:
    """
    removed_values: text that was meant to be redacted.
    kept_values: detections the user chose to leave visible (not reported).
    extra_detector: optional text -> detections (the Phase 10 model).
    """
    report = VerificationReport()
    kept = [_normalise(v) for v in kept_values]

    def allowed(value: str) -> bool:
        n = _normalise(value)
        return bool(n) and any(n in k for k in kept)

    for number, texts in enumerate(scan_output(data, report, lang), start=1):
        for text in texts:
            flat = _normalise(text)
            for value in removed_values:
                if _contains(flat, _normalise(value)):
                    report.add(number, "removed_value_visible", mask(value))
            for name, pattern in BROAD_PATTERNS.items():
                for match in pattern.finditer(text):
                    if not allowed(match.group()):
                        report.add(number, name, mask(match.group()))
            found = detect_in_text(text) + (extra_detector(text) if extra_detector else [])
            for det in found:
                if not allowed(det.text):
                    report.add(number, f"{det.source}:{det.entity_type}", mask(det.text))
    return report
