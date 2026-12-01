"""Entry point of the application.

Run with:  python -m streamlit run app.py
"""
import streamlit as st

from backend.config import get_settings
from backend.ocr_engine import configure_tesseract, get_tesseract_version
from frontend.ocr_panel import render_ocr_panel
from frontend.upload_panel import render_upload_panel


@st.cache_data(show_spinner=False)
def _cached_tesseract_version(tesseract_cmd: str) -> str | None:
    """Checking Tesseract starts a small process, so do it only once."""
    return get_tesseract_version(tesseract_cmd)


def main() -> None:
    st.set_page_config(
        page_title="Secure Document Redaction",
        page_icon="🔒",
        layout="wide",
    )
    settings = get_settings()
    configure_tesseract(settings.tesseract_cmd)
    tesseract_version = _cached_tesseract_version(settings.tesseract_cmd)

    st.title("🔒 Secure Document Redaction")
    st.caption(
        "Research prototype. Documents are processed on this computer. "
        "Use synthetic test documents only."
    )

    with st.sidebar:
        st.header("Settings")
        st.write(f"**Max file size:** {settings.max_upload_mb} MB")
        st.write("**Allowed types:** " + ", ".join(settings.allowed_extensions))
        st.write(f"**Max PDF pages:** {settings.max_pdf_pages}")
        st.write(f"**OCR resolution:** {settings.ocr_dpi} DPI")
        st.divider()
        if tesseract_version:
            st.success(f"Tesseract {tesseract_version} found")
        else:
            st.error("Tesseract not found")

    st.subheader("Step 1 · Upload documents")
    accepted = render_upload_panel(settings)

    if accepted:
        st.divider()
        render_ocr_panel(accepted, settings, tesseract_version)


if __name__ == "__main__":
    main()