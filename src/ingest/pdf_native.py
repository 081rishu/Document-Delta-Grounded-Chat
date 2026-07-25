"""Native PDF adapter: born-digital PDFs with an extractable text layer.

Extracts and normalises. Does not interpret -- no classification, no segmentation, no
decision about what a word *means*. That is the understanding engine's job, shared by every
format, and keeping it out of here is what stops the abstraction from becoming PDF-shaped.

Three choices worth knowing:

*Word-level text.* `rawdict` extraction gives per-character boxes, so words are assembled
with exact geometry and their span's typography, and the document's own block/line grouping
is preserved. The understanding engine regroups rather than guesses.

*Vectors are bboxes, not paths.* These P&IDs carry ~5,000 vector paths per sheet. Full point
geometry is never used downstream -- geometry is aggregated per region, and genuine visual
change detection happens on rendered pixels -- so storing every point would inflate every
cached artifact for nothing. Kind and bounding box is the useful projection.

*Image regions are found here, read later.* A born-digital PDF can embed figures whose
labels exist only as pixels: the sample datasheet has a package diagram whose pin numbers
are invisible to text extraction. The adapter locates and hashes those regions and applies
the cheap structural gate (area); the shared OCR service decides the rest. Treating OCR as
something only the scanned adapter does would silently miss every label inside every figure.

A note for the understanding engine: tables are extracted here because they are part of what
the file contains, but their cells must NOT become canonical objects. Every cell's text is
already present as a text block, so promoting cells would create a second object for the
same content and double-count every change to it. `find_tables()` also over-detects on
drawings -- on the sample P&ID it reports the sheet's grid zone markers as a table. Tables
belong downstream as region structure: they tell the understanding engine that a region is
tabular and let it attach row/column as attributes to the text objects falling inside.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Any

import fitz

from canonical.geometry import BBox
from canonical.raw import (
    RawDocument,
    RawImage,
    RawPage,
    RawTable,
    RawTableCell,
    RawTextBlock,
    RawVector,
    SourceFormat,
    TextSource,
)
from ingest.base import AdapterContext, FormatAdapter, UnsupportedFormat, registry
from ingest.detect import detect_pdf_flavour, is_pdf
from ingest.pid import ResolvedPID
from observability.logging import fields, get_logger

logger = get_logger(__name__)

#: PyMuPDF block types.
_TEXT_BLOCK = 0

#: Characters that separate words within a span.
_WORD_BREAK = {" ", "\t", "\n", "\r", "\xa0"}


@registry.register
class NativePDFAdapter(FormatAdapter):
    source_format = SourceFormat.NATIVE_PDF
    #: Below the scanned adapter, which claims PDFs that have no usable text layer.
    priority = 5

    @classmethod
    def can_handle(cls, resolved: ResolvedPID) -> bool:
        if not is_pdf(resolved):
            return False
        if resolved.declared_format:
            # The manifest may state the format outright, which overrides sniffing. Useful
            # when a document has been through someone else's OCR and carries a text layer
            # we do not want to trust.
            return resolved.declared_format == SourceFormat.NATIVE_PDF.value
        from config import Config

        return detect_pdf_flavour(resolved, Config().native_text_min_chars) is (
            SourceFormat.NATIVE_PDF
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
                self._parse_page(doc, index, page, resolved, ctx)
                for index, page in enumerate(doc)
            ]
            metadata = {
                **(doc.metadata or {}),
                "page_count": doc.page_count,
                "adapter": type(self).__name__,
                **resolved.metadata,
            }
        finally:
            doc.close()

        return RawDocument(
            pid=resolved.pid,
            source_format=self.source_format,
            # Revision label comes from the PID manifest, not from sniffing the titleblock.
            # A wrong guess here would mislabel every change in the report.
            revision_label=resolved.revision_label,
            pages=pages,
            metadata=metadata,
        )

    # -- per page -----------------------------------------------------------

    def _parse_page(
        self,
        doc: Any,
        index: int,
        page: Any,
        resolved: ResolvedPID,
        ctx: AdapterContext,
    ) -> RawPage:
        width, height = page.rect.width, page.rect.height

        with ctx.tracer.span("ingest.page", page=index, format=self.source_format.value) as span:
            text_blocks = list(_extract_words(page, width, height))
            images = list(_extract_images(doc, page, width, height, ctx))
            vectors = list(_extract_vectors(page, width, height))
            tables = list(_extract_tables(page, width, height)) if ctx.config.extract_tables else []
            raster_key = _render_page(page, index, resolved, ctx)

            span.set(
                words=len(text_blocks),
                images=len(images),
                images_for_ocr=sum(1 for i in images if i.needs_ocr),
                vectors=len(vectors),
                tables=len(tables),
            )

        return RawPage(
            index=index,
            width_pt=width,
            height_pt=height,
            text_blocks=text_blocks,
            images=images,
            tables=tables,
            vectors=vectors,
            raster_key=raster_key,
        )


# -- text -------------------------------------------------------------------


def _extract_words(page: Any, width: float, height: float) -> Iterable[RawTextBlock]:
    """Assemble words from per-character geometry.

    `rawdict` rather than `words` because it carries typography and writing direction
    alongside the characters. Font size distinguishes a heading from body text, and
    direction keeps vertical drawing annotations from being merged with the horizontal text
    they happen to sit beside.
    """
    raw = page.get_text("rawdict")

    for block_index, block in enumerate(raw.get("blocks", [])):
        if block.get("type") != _TEXT_BLOCK:
            continue

        for line_index, line in enumerate(block.get("lines", [])):
            angle = _angle_of(line.get("dir", (1.0, 0.0)))
            word_index = 0

            for span in line.get("spans", []):
                font_size = span.get("size")
                font_name = span.get("font")

                for text, bbox in _split_span_into_words(span):
                    yield RawTextBlock(
                        text=text,
                        bbox=BBox.from_points(*bbox, width, height),
                        source=TextSource.TEXT_LAYER,
                        confidence=1.0,  # a text layer is exact, by definition
                        font_size=font_size,
                        font_name=font_name,
                        block_index=block_index,
                        line_index=line_index,
                        word_index=word_index,
                        angle_deg=angle,
                    )
                    word_index += 1


def _split_span_into_words(span: dict) -> Iterable[tuple[str, tuple[float, float, float, float]]]:
    """Group a span's characters into words, each with the union of its character boxes."""
    chars: list[str] = []
    box: list[float] | None = None

    for char in span.get("chars", []):
        glyph = char.get("c", "")
        if glyph in _WORD_BREAK:
            if chars and box:
                yield "".join(chars), tuple(box)  # type: ignore[misc]
            chars, box = [], None
            continue

        chars.append(glyph)
        x0, y0, x1, y1 = char["bbox"]
        if box is None:
            box = [x0, y0, x1, y1]
        else:
            box = [min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)]

    if chars and box:
        yield "".join(chars), tuple(box)  # type: ignore[misc]


def _angle_of(direction: Iterable[float]) -> float:
    import math

    dx, dy = tuple(direction)[:2]
    return round(math.degrees(math.atan2(dy, dx)), 2)


# -- images -----------------------------------------------------------------


def _extract_images(
    doc: Any, page: Any, width: float, height: float, ctx: AdapterContext
) -> Iterable[RawImage]:
    """Locate image regions, hash their pixels, and stage them for the OCR service."""
    page_area = width * height
    min_fraction = ctx.config.ocr_min_image_area_fraction

    for info in page.get_image_info(xrefs=True):
        rect = fitz.Rect(info["bbox"])
        if rect.is_empty or rect.is_infinite:
            continue

        area_fraction = (rect.width * rect.height) / page_area if page_area else 0.0
        xref = info.get("xref") or 0

        payload, content_hash = _image_payload(doc, xref)
        artifact_key = None
        if payload is not None and content_hash is not None:
            # Config-insensitive: the pixels of an embedded image cannot change because a
            # threshold moved, and re-extracting them on every tuning run is wasted work.
            artifact_key = ctx.store.key("image", content_hash, config_sensitive=False)
            if ctx.store.path_for(artifact_key, ".bin").exists() is False:
                ctx.store.put_bytes(artifact_key, payload)

        yield RawImage(
            bbox=BBox.from_points(rect.x0, rect.y0, rect.x1, rect.y1, width, height),
            artifact_key=artifact_key,
            width=info.get("width"),
            height=info.get("height"),
            content_hash=content_hash,
            area_fraction=round(area_fraction, 5),
            # Structural gate only. The OCR service still inspects the pixels and may
            # decline; both decisions are recorded on the trace.
            needs_ocr=area_fraction >= min_fraction,
        )


def _image_payload(doc: Any, xref: int) -> tuple[bytes | None, str | None]:
    """Decoded image bytes and their content hash, or (None, None) if unreadable.

    An image we cannot extract is not fatal -- the region is still recorded, just without
    pixels to recognise, and the trace shows why.
    """
    if not xref:
        return None, None
    try:
        payload = doc.extract_image(xref)["image"]
    except Exception as exc:
        logger.warning(
            "could not extract embedded image", extra=fields(xref=xref, error=str(exc))
        )
        return None, None
    return payload, hashlib.sha256(payload).hexdigest()[:16]


# -- vectors and tables -----------------------------------------------------


def _extract_vectors(page: Any, width: float, height: float) -> Iterable[RawVector]:
    """Vector paths as kind plus bounding box. See the module docstring on why not points."""
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None or rect.is_empty or rect.is_infinite:
            continue
        yield RawVector(
            kind=_vector_kind(drawing),
            bbox=BBox.from_points(rect.x0, rect.y0, rect.x1, rect.y1, width, height),
            stroke_width=drawing.get("width"),
        )


def _vector_kind(drawing: dict) -> str:
    """Coarse shape label from the path's primitives."""
    kinds = {item[0] for item in drawing.get("items", [])}
    if kinds == {"re"}:
        return "rect"
    if kinds == {"l"}:
        return "line"
    if kinds & {"c", "qu"}:
        return "curve"
    return "path"


def _extract_tables(page: Any, width: float, height: float) -> Iterable[RawTable]:
    """Tables, with per-cell geometry. Failure here is non-fatal and logged.

    The geometry is the whole point. Table cells never become canonical objects -- their
    text is already present as text blocks, and duplicating it would report every change
    twice. Instead the understanding engine uses each cell's box to attach `row` and `col`
    to the words that fall inside it.

    That matters for alignment, not just tidiness: insert a row into a 34-row table and
    every cell below shifts, degrading spatial matching across the whole table, while
    "row 12, column 3" still identifies the same logical cell across revisions.

    Empty cells are kept. A cell with no text still defines a location, and a word appearing
    in a previously empty cell is exactly the kind of change we want attributed correctly.
    """
    try:
        found = page.find_tables()
    except Exception as exc:  # table finding is best-effort
        logger.warning("table extraction failed", extra=fields(error=str(exc)))
        return

    for table in found.tables:
        rect = fitz.Rect(table.bbox)
        extracted = table.extract()
        cells: list[RawTableCell] = []

        for row_index, row in enumerate(table.rows):
            values = extracted[row_index] if row_index < len(extracted) else []
            for col_index, cell_box in enumerate(row.cells):
                # A None box is a merged cell covered by its neighbour, not a location.
                if cell_box is None:
                    continue
                value = values[col_index] if col_index < len(values) else None
                cells.append(
                    RawTableCell(
                        text=str(value).strip() if value else "",
                        bbox=BBox.from_points(*cell_box, width, height),
                        row=row_index,
                        col=col_index,
                    )
                )

        if cells:
            yield RawTable(
                bbox=BBox.from_points(rect.x0, rect.y0, rect.x1, rect.y1, width, height),
                cells=cells,
            )


# -- rasterisation ----------------------------------------------------------


def _render_page(page: Any, index: int, resolved: ResolvedPID, ctx: AdapterContext) -> str:
    """Render the page once and cache it.

    Needed downstream by registration, by visual comparison of image regions, and by markup.
    Rendering is the slowest thing ingestion does, so it is cached on the document's content
    hash and the DPI -- and deliberately not on the rest of the config, so tuning a matching
    threshold does not re-render every page.
    """
    key = ctx.store.key(
        "raster", f"{resolved.content_hash}:{index}:{ctx.config.render_dpi}", config_sensitive=False
    )
    if not ctx.store.path_for(key, ".png").exists():
        pixmap = page.get_pixmap(dpi=ctx.config.render_dpi)
        ctx.store.put_bytes(key, pixmap.tobytes("png"), suffix=".png")
    return key
