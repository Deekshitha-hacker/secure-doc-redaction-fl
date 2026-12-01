"""
Phase 8: secure export.

The output is a NEW image-only PDF built from redacted pixels, so no text
layer, metadata, annotations or attachments from the original can survive.
"""
import io

import pymupdf
from PIL import Image


def _clean_png(image: Image.Image) -> bytes:
    rgb = image.convert("RGB")
    clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())   # pixels only
    buffer = io.BytesIO()
    clean.save(buffer, format="PNG")
    return buffer.getvalue()


def export_pdf(images: list, dpi: int = 300) -> bytes:
    if not images:
        raise ValueError("No pages to export")
    doc = pymupdf.open()
    try:
        for image in images:
            page = doc.new_page(width=image.width * 72 / dpi, height=image.height * 72 / dpi)
            page.insert_image(page.rect, stream=_clean_png(image))
        doc.set_metadata({})
        return doc.tobytes(garbage=4, deflate=True, clean=True)
    finally:
        doc.close()
