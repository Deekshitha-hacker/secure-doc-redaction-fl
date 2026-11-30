"""Entry point of the application.

Run with:  streamlit run app.py
"""
import streamlit as st

from backend.config import get_settings
from frontend.upload_panel import render_upload_panel


def main() -> None:
    st.set_page_config(
        page_title="Secure Document Redaction",
        page_icon="🔒",
        layout="wide",
    )
    settings = get_settings()

    st.title("🔒 Secure Document Redaction")
    st.caption(
        "Research prototype. Documents are processed on this computer. "
        "Use synthetic test documents only."
    )

    with st.sidebar:
        st.header("Settings")
        st.write(f"**Max file size:** {settings.max_upload_mb} MB")
        st.write("**Allowed types:** " + ", ".join(settings.allowed_extensions))

    accepted = render_upload_panel(settings)

    if accepted:
        st.success(
            f"{len(accepted)} file(s) passed validation. "
            "OCR and redaction will be added in the next phases."
        )


if __name__ == "__main__":
    main()