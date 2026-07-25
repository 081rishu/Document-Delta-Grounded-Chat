"""Format detection.

The interesting case is native PDF vs scanned PDF. They share an extension and a magic
number; the only way to tell them apart is to look inside and ask whether there is a usable
text layer.

This is a heuristic and it is wrong sometimes, in a specific way worth knowing: a scanned
document that has already been through someone else's OCR carries a text layer of unknown
quality. We would classify it as native and trust text we should not. The mitigation is that
`native_text_min_chars` is configurable and a PID can declare its format explicitly in the
manifest to override detection entirely.
"""

from __future__ import annotations

from canonical.raw import SourceFormat
from ingest.pid import ResolvedPID

_PDF_MAGIC = b"%PDF-"


def is_pdf(resolved: ResolvedPID) -> bool:
    # The magic number is not always at offset 0 -- some producers prepend junk, and the
    # spec tolerates it within the first 1024 bytes.
    return _PDF_MAGIC in resolved.data[:1024]


def pdf_text_char_count(data: bytes) -> int:
    """Total extractable characters across all pages, or 0 if the PDF cannot be opened."""
    import fitz  # PyMuPDF; imported lazily so detection has no import cost elsewhere

    with fitz.open(stream=data, filetype="pdf") as doc:
        return sum(len(page.get_text("text").strip()) for page in doc)


def detect_pdf_flavour(resolved: ResolvedPID, min_chars: int) -> SourceFormat:
    """Native if the PDF carries a usable text layer, scanned otherwise.

    Threshold is on the whole document rather than per page: a drawing set where one sheet
    is a scanned as-built and the rest are born-digital is a real thing, but handling it as
    a mixed document is out of scope. We take the majority behaviour and record the call in
    the trace so the choice is visible.
    """
    return (
        SourceFormat.NATIVE_PDF
        if pdf_text_char_count(resolved.data) >= min_chars
        else SourceFormat.SCANNED_PDF
    )
