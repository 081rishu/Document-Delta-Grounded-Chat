"""Scanned PDF adapter: raster pages with no reliable text layer.

Deliberately thin. It renders, deskews, and hands the page to the shared OCR service as a
single image region covering the whole sheet. It does not recognise text itself -- OCR is a
region-level service, and a scanned page is simply the degenerate case where one region
covers everything.

That framing is what keeps the two PDF paths from diverging. The alternative, an adapter
that owns its own OCR, ends up with recognition logic in one place for scans and nowhere at
all for the figures embedded in born-digital PDFs.

What this adapter does *not* do:

  * No text extraction. Anything in the text layer of a document that reached this adapter
    is by definition below the detection threshold, and a scan that has been through
    someone else's OCR carries text of unknown quality that we would rather re-read than
    silently trust.
  * No registration. Straightening one page against its own baselines is single-document
    work; aligning revision B to revision A is a two-document operation and belongs in the
    alignment engine.
"""

from __future__ import annotations

import io

import fitz
from PIL import Image

from canonical.geometry import BBox
from canonical.ids import hash_bytes
from canonical.raw import RawDocument, RawImage, RawPage, SourceFormat
from ingest.base import AdapterContext, FormatAdapter, UnsupportedFormat, registry
from ingest.deskew import deskew
from ingest.detect import detect_pdf_flavour, is_pdf
from ingest.pid import ResolvedPID
from observability.logging import fields, get_logger

logger = get_logger(__name__)


@registry.register
class ScannedPDFAdapter(FormatAdapter):
    source_format = SourceFormat.SCANNED_PDF
    #: Above the native adapter: when a PDF has no usable text layer, this one wins.
    priority = 6

    @classmethod
    def can_handle(cls, resolved: ResolvedPID) -> bool:
        if not is_pdf(resolved):
            return False
        if resolved.declared_format:
            return resolved.declared_format == SourceFormat.SCANNED_PDF.value
        from config import Config

        return detect_pdf_flavour(resolved, Config().native_text_min_chars) is (
            SourceFormat.SCANNED_PDF
        )

    def parse(self, resolved: ResolvedPID, ctx: AdapterContext) -> RawDocument:
        try:
            doc = fitz.open(stream=resolved.data, filetype="pdf")
        except Exception as exc:
            raise UnsupportedFormat(
                f"PID {resolved.pid!r} could not be opened as a PDF: {exc}"
            ) from exc

        try:
            pages = [
                self._parse_page(index, page, resolved, ctx) for index, page in enumerate(doc)
            ]
            metadata = {
                **(doc.metadata or {}),
                "page_count": doc.page_count,
                "adapter": type(self).__name__,
                "render_dpi": ctx.config.render_dpi,
                **resolved.metadata,
            }
        finally:
            doc.close()

        return RawDocument(
            pid=resolved.pid,
            source_format=self.source_format,
            revision_label=resolved.revision_label,
            pages=pages,
            metadata=metadata,
        )

    def _parse_page(
        self, index: int, page: fitz.Page, resolved: ResolvedPID, ctx: AdapterContext
    ) -> RawPage:
        width, height = page.rect.width, page.rect.height

        with ctx.tracer.span("ingest.page", page=index, format=self.source_format.value) as span:
            pixmap = page.get_pixmap(dpi=ctx.config.render_dpi)
            image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("L")

            corrected, angle = deskew(image)
            payload = _to_png(corrected)
            content_hash = hash_bytes(payload)

            # Config-insensitive: the rendered pixels depend on the source and the DPI, not
            # on any matching threshold, and re-rendering on every tuning run is waste.
            key = ctx.store.key(
                "raster",
                f"{resolved.content_hash}:{index}:{ctx.config.render_dpi}:deskewed",
                config_sensitive=False,
            )
            if not ctx.store.path_for(key, ".bin").exists():
                ctx.store.put_bytes(key, payload)

            span.set(
                skew_corrected_deg=angle,
                pixels=f"{corrected.width}x{corrected.height}",
                content_hash=content_hash,
            )
            if angle:
                logger.info(
                    "corrected page skew",
                    extra=fields(page=index, angle_deg=angle, pid=resolved.pid),
                )

        return RawPage(
            index=index,
            width_pt=width,
            height_pt=height,
            # No text blocks. The OCR service fills them in, and their `source` marks them
            # as recovered rather than extracted so confidence flows correctly downstream.
            text_blocks=[],
            images=[
                RawImage(
                    bbox=BBox(0.0, 0.0, 1.0, 1.0),
                    artifact_key=key,
                    width=corrected.width,
                    height=corrected.height,
                    content_hash=content_hash,
                    area_fraction=1.0,
                    # Always: a scanned page is the whole reason this adapter exists.
                    needs_ocr=True,
                )
            ],
            raster_key=key,
        )


def _to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
