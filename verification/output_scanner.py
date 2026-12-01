"""Reopen the exported PDF, check its structure and OCR it again."""
import pymupdf
import pytesseract
from PIL import Image, ImageOps

from verification.verification_report import VerificationReport

OCR_CONFIGS = ("--psm 6", "--psm 11")   # deliberately different from Phase 3


def scan_output(data: bytes, report: VerificationReport, lang: str = "eng") -> list:
    """Add structural findings to the report; return [[text, text], ...] per page."""
    texts = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if any(v for k, v in doc.metadata.items() if k not in ("format", "encryption")):
            report.add(0, "metadata", "document information is not empty")
        if doc.get_xml_metadata():
            report.add(0, "metadata", "XMP metadata present")
        if doc.embfile_count():
            report.add(0, "attachment", "embedded files present")
        for number, page in enumerate(doc, start=1):
            if page.get_text().strip():
                report.add(number, "text_layer", "selectable text present")
            if list(page.annots()) or page.get_links() or list(page.widgets()):
                report.add(number, "annotation", "annotations, links or forms present")
            pix = page.get_pixmap(dpi=350, alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            gray = ImageOps.autocontrast(image.convert("L"))
            texts.append([pytesseract.image_to_string(gray, lang=lang, config=c, timeout=120)
                          for c in OCR_CONFIGS])
    return texts
