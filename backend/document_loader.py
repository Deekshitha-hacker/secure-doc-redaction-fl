"""Turn an uploaded PDF or image into page images ready for OCR.

Every page becomes an RGB image. For PDFs we also record the scale between
PDF points (1/72 inch) and image pixels, which later phases need to map
coordinates correctly.

Safety limits:
- Password-protected and damaged files are rejected.
- PDFs with too many pages are rejected (resource exhaustion).
- Pages/images with too many pixels are rejected before decoding them
  fully (decompression bombs).
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import pymupdf
from PIL import Image, ImageOps


class DocumentLoadError(Exception):
    """Raised when a document cannot be opened safely."""


@dataclass
class PageImage:
    """One rendered page of a document."""

    page_number: int        # 1-based, as people count pages
    image: Image.Image      # RGB image used for OCR and redaction
    source_type: str        # "pdf", "png" or "jpeg"
    scale_x: float          # image pixels per PDF point horizontally (1.0 for images)
    scale_y: float          # image pixels per PDF point vertically (1.0 for images)

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height


def load_document(
    data: bytes,
    file_type: str,
    dpi: int,
    max_pages: int,
    max_pixels: int,
) -> list[PageImage]:
    """Load a validated file and return its pages as images."""
    if file_type == "pdf":
        return _load_pdf(data, dpi, max_pages, max_pixels)
    if file_type in ("png", "jpeg"):
        return [_load_image(data, file_type, max_pixels)]
    raise DocumentLoadError(f"Unsupported file type: {file_type}")


def _load_pdf(data: bytes, dpi: int, max_pages: int, max_pixels: int) -> list[PageImage]:
    # MuPDF can raise several different error types for corrupt input,
    # so we catch broadly here and turn them into one clear message.
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentLoadError("The PDF is damaged or is not a valid PDF.") from exc

    with doc:
        if doc.needs_pass:
            raise DocumentLoadError("Password-protected PDFs are not supported.")
        if doc.page_count == 0:
            raise DocumentLoadError("The PDF has no pages.")
        if doc.page_count > max_pages:
            raise DocumentLoadError(
                f"The PDF has {doc.page_count} pages; the limit is {max_pages} pages."
            )

        zoom = dpi / 72
        pages: list[PageImage] = []
        for index, page in enumerate(doc):
            page_number = index + 1
            # Check the size BEFORE rendering, so a giant page cannot exhaust memory.
            expected_pixels = (page.rect.width * zoom) * (page.rect.height * zoom)
            if expected_pixels > max_pixels:
                raise DocumentLoadError(
                    f"Page {page_number} is too large to render safely."
                )
            try:
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
            except Exception as exc:
                raise DocumentLoadError(
                    f"Page {page_number} could not be rendered."
                ) from exc

            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append(
                PageImage(
                    page_number=page_number,
                    image=image,
                    source_type="pdf",
                    # Measure the real scale from the rendered size (rounding-safe).
                    scale_x=pix.width / page.rect.width,
                    scale_y=pix.height / page.rect.height,
                )
            )
        return pages


def _load_image(data: bytes, file_type: str, max_pixels: int) -> PageImage:
    try:
        with Image.open(io.BytesIO(data)) as img:
            # Image.open only reads the header, so the size check is cheap.
            width, height = img.size
            if width * height > max_pixels:
                raise DocumentLoadError(
                    f"Image is {width}×{height} pixels, which is too large to process safely."
                )
            # Phone photos store rotation in EXIF data; apply it so
            # coordinates match what a person sees.
            upright = ImageOps.exif_transpose(img)
            rgb = upright.convert("RGB")
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError("The image is damaged or is not a valid image.") from exc

    return PageImage(
        page_number=1,
        image=rgb,
        source_type=file_type,
        scale_x=1.0,
        scale_y=1.0,
    )