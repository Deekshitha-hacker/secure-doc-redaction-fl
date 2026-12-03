"""Streamlit UI for uploading and validating documents."""
from __future__ import annotations

import streamlit as st

from backend.config import Settings
from backend.file_validation import ValidationResult, validate_upload


def _init_state() -> None:
    """Create session variables the first time the page loads."""
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def reset_session() -> None:
    """Forget all uploaded files and results for this browser session."""
    next_key = st.session_state.get("uploader_key", 0) + 1
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    # A new key gives us a brand-new, empty upload widget.
    st.session_state.uploader_key = next_key


def render_upload_panel(settings: Settings) -> list[tuple[ValidationResult, bytes]]:
    """Show the uploader, validate files, and return the accepted ones."""
    _init_state()

    uploaded_files = st.file_uploader(
        "Upload documents (PDF, PNG, JPEG)",
        type=list(settings.allowed_extensions),
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        help=f"Maximum {settings.max_upload_mb} MB per file. Use synthetic test documents only.",
    )

    st.button("🧹 Clear session", on_click=reset_session)

    if not uploaded_files:
        st.info("No documents uploaded yet. Drag and drop files above to begin.")
        return []

    accepted: list[tuple[ValidationResult, bytes]] = []
    rows = []

    for uploaded in uploaded_files:
        data = uploaded.getvalue()
        result = validate_upload(
            filename=uploaded.name,
            data=data,
            max_bytes=settings.max_upload_bytes,
            allowed_extensions=settings.allowed_extensions,
        )
        if result.is_valid:
            accepted.append((result, data))

        rows.append(
            {
                "File": result.filename,
                "Size (KB)": round(result.size_bytes / 1024, 1),
                "Detected type": result.detected_type or "unknown",
                "SHA-256 (first 16)": result.sha256[:16],
                "Status": "✅ Accepted" if result.is_valid else "❌ Rejected",
                "Problems": "; ".join(result.errors) if result.errors else "-",
            }
        )

    col1, col2 = st.columns(2)
    col1.metric("Accepted", len(accepted))
    col2.metric("Rejected", len(rows) - len(accepted))

    # A table displays file names as plain text, so a malicious file name
    # cannot inject formatting or links into the page.
    st.dataframe(rows, width="stretch", hide_index=True)
    return accepted