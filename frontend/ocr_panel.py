"""Streamlit UI for rendering documents and showing OCR results."""
from __future__ import annotations

import streamlit as st
from PIL import Image, ImageDraw

from backend.config import Settings
from backend.document_loader import DocumentLoadError, PageImage, load_document
from backend.file_validation import ValidationResult
from backend.ocr_engine import OCRError, OCRWord, run_ocr, summarize_words
from detection.coordinate_mapper import build_text, map_detections
from detection.regex_detector import detect_in_text

BOX_OK = (37, 99, 235)    # blue: confident words
BOX_LOW = (220, 38, 38)   # red: low-confidence words


def draw_word_boxes(image: Image.Image, words: list[OCRWord], threshold: int) -> Image.Image:
    """Return a copy of the image with a rectangle around every word."""
    canvas = image.copy()   # never draw on the original
    draw = ImageDraw.Draw(canvas)
    for word in words:
        colour = BOX_LOW if word.confidence < threshold else BOX_OK
        draw.rectangle([word.left, word.top, word.right, word.bottom], outline=colour, width=2)
    return canvas


def find_sensitive_regions(page: PageImage, words: list[OCRWord]) -> list[dict]:
    """Phase 4 detection followed by Phase 5 mapping for one page."""
    text, spans = build_text(words)
    return map_detections(
        detect_in_text(text), spans, page.image.size, page=page.page_number
    )


def draw_sensitive_boxes(image: Image.Image, regions: list[dict]) -> Image.Image:
    """Return a copy of the image with each sensitive region outlined and labelled."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for region in regions:
        x0, y0, x1, y1 = region["box"]
        draw.rectangle([x0, y0, x1, y1], outline=BOX_LOW, width=4)
        draw.text((x0, max(0, y0 - 22)), region["entity_type"], fill=BOX_LOW, font_size=20)
    return canvas


def _run_pipeline(
    data: bytes, result: ValidationResult, settings: Settings
) -> list[tuple[PageImage, list[OCRWord]]]:
    """Render every page and run OCR on it, with a progress bar."""
    pages = load_document(
        data,
        file_type=result.detected_type,
        dpi=settings.ocr_dpi,
        max_pages=settings.max_pdf_pages,
        max_pixels=settings.max_image_pixels,
    )
    progress = st.progress(0.0, text="Starting OCR...")
    output: list[tuple[PageImage, list[OCRWord]]] = []
    for i, page in enumerate(pages):
        progress.progress(i / len(pages), text=f"Reading page {i + 1} of {len(pages)}...")
        words = run_ocr(page, lang=settings.ocr_lang, timeout_seconds=settings.ocr_timeout_seconds)
        output.append((page, words))
    progress.progress(1.0, text="OCR complete.")
    return output


def render_ocr_panel(
    accepted: list[tuple[ValidationResult, bytes]],
    settings: Settings,
    tesseract_version: str | None,
) -> None:
    """Let the user run OCR on an accepted file and inspect the results."""
    st.subheader("Step 2 · Read the document (OCR)")

    if tesseract_version is None:
        st.error(
            "Tesseract OCR was not found. Install it from the UB Mannheim installer, "
            "or set TESSERACT_CMD in your .env file."
        )
        return

    labels = [result.filename for result, _ in accepted]
    choice = st.selectbox(
        "Document", options=range(len(accepted)), format_func=lambda i: labels[i]
    )
    result, data = accepted[choice]

    # OCR results are kept per file fingerprint, so re-runs of the page don't redo OCR.
    cache = st.session_state.setdefault("ocr_cache", {})

    if st.button("🔍 Run OCR", type="primary"):
        try:
            cache[result.sha256] = _run_pipeline(data, result, settings)
        except DocumentLoadError as exc:
            st.error(f"Could not open the document: {exc}")
            return
        except OCRError as exc:
            st.error(str(exc))
            return

    pages = cache.get(result.sha256)
    if pages is None:
        st.info("Click **Run OCR** to extract text and word positions from this document.")
        return

    page_index = 0
    if len(pages) > 1:
        page_index = int(st.number_input("Page", min_value=1, max_value=len(pages), value=1, step=1)) - 1
    page, words = pages[page_index]

    threshold = settings.low_confidence_threshold
    summary = summarize_words(words, threshold)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Words found", summary.word_count)
    c2.metric("Mean confidence", f"{summary.mean_confidence:.1f}" if summary.word_count else "-")
    c3.metric("Low-confidence words", summary.low_confidence_count)
    c4.metric("Page size (px)", f"{page.width} × {page.height}")

    if summary.word_count == 0:
        st.warning("No text was found on this page. It may be blank, handwritten or too blurry.")
    elif summary.low_confidence_count:
        st.warning(
            f"{summary.low_confidence_count} word(s) have confidence below {threshold}. "
            "They are outlined in red and may have been misread."
        )

    show_boxes = st.toggle("Show word boxes", value=True)

    left, right = st.columns([3, 2])
    with left:
        shown = draw_word_boxes(page.image, words, threshold) if show_boxes else page.image
        st.image(shown, caption=f"Page {page.page_number} of {len(pages)}", width="stretch")
    with right:
        rows = [
            {
                "#": i,
                "Text": w.text,
                "Conf": round(w.confidence, 1),
                "Left": w.left,
                "Top": w.top,
                "Width": w.width,
                "Height": w.height,
                "Line": f"{w.block_num}-{w.par_num}-{w.line_num}",
            }
            for i, w in enumerate(words)
        ]
        st.dataframe(rows, width="stretch", hide_index=True, height=520)

    st.subheader("Step 3 · Detected sensitive data")
    regions = find_sensitive_regions(page, words)
    if not regions:
        st.info("Nothing was detected on this page. Check it yourself before sharing.")
        return
    st.image(draw_sensitive_boxes(page.image, regions), width="stretch")
    st.dataframe(
        [{"Type": r["entity_type"], "Score": r["score"], "Box": str(r["box"])} for r in regions],
        width="stretch",
        hide_index=True,
    )
