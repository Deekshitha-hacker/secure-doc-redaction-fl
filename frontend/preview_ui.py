"""Phase 7: review detections, compare side by side, export and verify."""
from __future__ import annotations

import re

import streamlit as st

from backend.export_handler import export_pdf
from detection import ml_detector
from detection.coordinate_mapper import build_text, span_to_boxes
from detection.regex_detector import detect_in_text
from redaction.redaction_pipeline import METHODS, redact_image
from verification.leakage_checker import check_leakage
from verification.verification_report import mask


@st.cache_resource
def _load_model(modified: float):
    return ml_detector.ContextModel.load()


def get_model():
    path = ml_detector.MODEL_PATH
    return _load_model(path.stat().st_mtime) if path.exists() else None


def _regions(index, page, text, spans, detections) -> list[dict]:
    return [
        {"page_index": index, "type": d.entity_type, "text": d.text, "box": box,
         "score": d.score, "source": d.source, "selected": True}
        for d in detections
        for box in span_to_boxes(d.start, d.end, spans, page.image.size)
    ]


def find_regions(pages: list, model=None) -> list[dict]:
    """Regex plus ML on every page. Phase 12 will replace this simple union."""
    regions = []
    for index, (page, words) in enumerate(pages):
        text, spans = build_text(words)
        found = detect_in_text(text)
        if model:   # skip ML hits already inside a regex hit
            found += [m for m in model.detect(text)
                      if not any(r.start <= m.start and m.end <= r.end for r in found)]
        regions += _regions(index, page, text, spans, found)
    return regions


def find_typed_text(pages: list, query: str) -> list[dict]:
    """Manual redaction of every occurrence of the typed text."""
    if not query.strip():
        return []
    pattern = re.compile(r"\s+".join(map(re.escape, query.split())), re.IGNORECASE)
    regions = []
    for index, (page, words) in enumerate(pages):
        text, spans = build_text(words)
        found = [ml_detector.Detection("MANUAL", m.group(), m.start(), m.end(), 1.0, "user")
                 for m in pattern.finditer(text)]
        regions += _regions(index, page, text, spans, found)
    return regions


def render_preview(pages: list, file_id: str, dpi: int, lang: str) -> None:
    """pages = [(PageImage, [OCRWord]), ...] from the OCR step."""
    st.subheader("Step 3 · Review and redact")
    model = get_model()
    if model is None:
        st.warning("Names and addresses are NOT detected yet. Run: python -m detection.train_ml")

    store = st.session_state.setdefault("regions", {})
    fingerprint = (file_id, tuple(len(words) for _, words in pages), model is not None)
    if fingerprint not in store:
        store[fingerprint] = find_regions(pages, model)
    regions = store[fingerprint]

    with st.form(f"manual_{file_id}", clear_on_submit=True):
        query = st.text_input("Missed something? Type the text exactly as it appears")
        if st.form_submit_button("Add to redaction list"):
            added = find_typed_text(pages, query)
            regions.extend(added)
            if not added:
                st.warning("That text was not found in the OCR result.")

    method = st.radio("Redaction style", list(METHODS), horizontal=True)
    if method != "solid":
        st.warning("Blur and pixelation can sometimes be reversed. Use solid for real documents.")

    if regions:
        rows = [{"Redact": r["selected"], "Page": r["page_index"] + 1, "Type": r["type"],
                 "Value": mask(r["text"]), "Score": round(r["score"], 2), "Source": r["source"]}
                for r in regions]
        edited = st.data_editor(
            rows, key=f"table_{file_id}_{len(regions)}", hide_index=True, width="stretch",
            disabled=["Page", "Type", "Value", "Score", "Source"])
        for region, row in zip(regions, edited):
            region["selected"] = bool(row["Redact"])
    else:
        st.info("Nothing was detected. Check the document yourself before sharing it.")

    redacted = [
        redact_image(page.image,
                     [r["box"] for r in regions if r["page_index"] == i and r["selected"]],
                     method)
        for i, (page, _) in enumerate(pages)
    ]

    index = 0
    if len(pages) > 1:
        index = int(st.number_input("Preview page", 1, len(pages), 1)) - 1
    left, right = st.columns(2)
    left.image(pages[index][0].image, caption="Original", width="stretch")
    right.image(redacted[index], caption="Redacted", width="stretch")

    # A result is valid only for the exact choices it was produced from.
    state = (fingerprint, method, tuple(r["selected"] for r in regions))
    if st.button("Export and verify", type="primary"):
        try:
            with st.spinner("Exporting and checking the output..."):
                pdf = export_pdf(redacted, dpi)
                report = check_leakage(
                    pdf,
                    removed_values=[r["text"] for r in regions if r["selected"]],
                    kept_values=[r["text"] for r in regions if not r["selected"]],
                    extra_detector=model.detect if model else None,
                    lang=lang,
                )
            st.session_state.export = (state, pdf, report)
        except Exception:
            st.session_state.pop("export", None)
            st.error("Export or verification failed, so no file is offered.")

    export = st.session_state.get("export")
    if export and export[0] == state:
        _, pdf, report = export
        if report.passed:
            st.success("No leftover data was found. Still review the file before sharing it.")
            st.download_button("Download redacted PDF", pdf, "redacted.pdf", "application/pdf")
        else:
            st.error("Verification FAILED. Download is blocked.")
            st.dataframe(report.rows(), hide_index=True, width="stretch")
