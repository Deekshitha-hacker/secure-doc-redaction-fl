# Secure Document Redaction with Federated Learning

Final-year Cybersecurity Engineering project.

**Title:** Design and Implementation of a Secure Full-Stack Web Platform for
Localized Document Redaction and Privacy Compliance

**Research extension:** Federated Context-Aware Sensitive Information Detection
with Leakage-Aware Redaction Verification

## Status
Phase 1 (environment and project setup) in progress.

## Planned features
- Local processing of PDF, PNG and JPEG documents (no external AI APIs)
- Offline OCR with word-level coordinates
- Rule-based and federated-learning-based sensitive information detection
- Blur, pixelation and solid-mask redaction
- Post-redaction re-scan and residual-leakage verification
- Evaluation framework with reproducible experiments

## Data policy
Only synthetic, fake data is used in this repository.
Real personal documents must never be committed.

## Setup (Windows)
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Limitations
This is a research prototype. It is not production-ready and does not by itself
make any organisation compliant with DPDP, GDPR or similar laws.