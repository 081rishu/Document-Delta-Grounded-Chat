"""Raw representation -- what a format adapter emits.

This is deliberately a *separate* model from the canonical representation. The split is the
core of the pipeline design:

    adapter  ->  RawDocument       "what the file literally gave us"
    understanding engine -> CanonicalDocument  "what it means"

Adapters stay dumb: they extract, normalize coordinates, and report confidence. They do not
classify, segment, or interpret. All semantics live in one shared place downstream, so
adding a format means writing an extractor, not re-implementing understanding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from canonical.geometry import BBox


class SourceFormat(str, Enum):
    NATIVE_PDF = "native_pdf"
    SCANNED_PDF = "scanned_pdf"
    DWG = "dwg"


class TextSource(str, Enum):
    """Where a piece of text came from -- drives how much we trust it."""

    TEXT_LAYER = "text_layer"  # extracted from a born-digital PDF; exact
    OCR = "ocr"  # recovered from pixels; approximate


@dataclass
class RawTextBlock:
    """One word, with everything needed to reassemble it into something larger.

    Word-level is the finest granularity both PDF extraction and OCR can offer, so it is
    what adapters emit. Deciding whether a word, a line, or a paragraph is the right unit to
    compare is interpretation, and interpretation belongs to the understanding engine -- a
    drawing wants tag-per-object, a specification wants line-per-object, and neither
    preference should be baked into an adapter.

    `block_index` / `line_index` / `word_index` preserve the document's own grouping so that
    reassembly is a regrouping rather than a guess.
    """

    text: str
    bbox: BBox
    source: TextSource
    confidence: float = 1.0
    font_size: float | None = None
    font_name: str | None = None
    block_index: int = 0
    line_index: int = 0
    word_index: int = 0
    #: Baseline direction in degrees. P&IDs set a lot of text vertically along pipe runs,
    #: and text at 90 degrees should not be joined to its horizontal neighbours.
    angle_deg: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bbox": self.bbox.to_list(),
            "source": self.source.value,
            "confidence": self.confidence,
            "font_size": self.font_size,
            "font_name": self.font_name,
            "block_index": self.block_index,
            "line_index": self.line_index,
            "word_index": self.word_index,
            "angle_deg": self.angle_deg,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawTextBlock:
        return cls(
            text=d["text"],
            bbox=BBox.from_list(d["bbox"]),
            source=TextSource(d["source"]),
            confidence=d.get("confidence", 1.0),
            font_size=d.get("font_size"),
            font_name=d.get("font_name"),
            block_index=d.get("block_index", 0),
            line_index=d.get("line_index", 0),
            word_index=d.get("word_index", 0),
            angle_deg=d.get("angle_deg", 0.0),
        )


@dataclass
class RawImage:
    """An image region: pixels on a page that the text layer cannot see inside.

    This is the unit OCR operates on, which is why a scanned page and a figure embedded in
    a born-digital PDF are the same kind of thing here. A scanned page is simply an image
    region covering the whole sheet.

    `content_hash` identifies the pixels, so the same logo repeated on twenty pages is
    recognised once, and so OCR results survive across runs and revisions.
    """

    bbox: BBox
    artifact_key: str | None = None  # the pixels, in the artifact store
    width: int | None = None
    height: int | None = None
    content_hash: str | None = None
    #: Fraction of the page this region covers. Drives the cheap structural gate: inline
    #: glyphs and rules are not worth a recognition call.
    area_fraction: float = 0.0
    #: Set by the adapter on structural grounds only. The OCR service applies the further
    #: content-based checks (uniformity) and has the final say.
    needs_ocr: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": self.bbox.to_list(),
            "artifact_key": self.artifact_key,
            "width": self.width,
            "height": self.height,
            "content_hash": self.content_hash,
            "area_fraction": self.area_fraction,
            "needs_ocr": self.needs_ocr,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawImage:
        return cls(
            bbox=BBox.from_list(d["bbox"]),
            artifact_key=d.get("artifact_key"),
            width=d.get("width"),
            height=d.get("height"),
            content_hash=d.get("content_hash"),
            area_fraction=d.get("area_fraction", 0.0),
            needs_ocr=d.get("needs_ocr", False),
        )


@dataclass
class RawTableCell:
    text: str
    bbox: BBox
    row: int
    col: int

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "bbox": self.bbox.to_list(), "row": self.row, "col": self.col}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawTableCell:
        return cls(text=d["text"], bbox=BBox.from_list(d["bbox"]), row=d["row"], col=d["col"])


@dataclass
class RawTable:
    bbox: BBox
    cells: list[RawTableCell] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"bbox": self.bbox.to_list(), "cells": [c.to_dict() for c in self.cells]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawTable:
        return cls(
            bbox=BBox.from_list(d["bbox"]),
            cells=[RawTableCell.from_dict(c) for c in d.get("cells", [])],
        )


@dataclass
class RawVector:
    """A drawing primitive. `points` are normalized page coordinates."""

    kind: str  # "line" | "rect" | "curve" | "polygon"
    bbox: BBox
    points: list[tuple[float, float]] = field(default_factory=list)
    stroke_width: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "bbox": self.bbox.to_list(),
            "points": [list(p) for p in self.points],
            "stroke_width": self.stroke_width,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawVector:
        return cls(
            kind=d["kind"],
            bbox=BBox.from_list(d["bbox"]),
            points=[tuple(p) for p in d.get("points", [])],
            stroke_width=d.get("stroke_width"),
        )


@dataclass
class RawPage:
    index: int  # 0-based
    width_pt: float
    height_pt: float
    text_blocks: list[RawTextBlock] = field(default_factory=list)
    images: list[RawImage] = field(default_factory=list)
    tables: list[RawTable] = field(default_factory=list)
    vectors: list[RawVector] = field(default_factory=list)
    raster_key: str | None = None  # rendered page image in the artifact store
    label: str | None = None  # sheet number if the document declares one

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "width_pt": self.width_pt,
            "height_pt": self.height_pt,
            "text_blocks": [b.to_dict() for b in self.text_blocks],
            "images": [i.to_dict() for i in self.images],
            "tables": [t.to_dict() for t in self.tables],
            "vectors": [v.to_dict() for v in self.vectors],
            "raster_key": self.raster_key,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawPage:
        return cls(
            index=d["index"],
            width_pt=d["width_pt"],
            height_pt=d["height_pt"],
            text_blocks=[RawTextBlock.from_dict(b) for b in d.get("text_blocks", [])],
            images=[RawImage.from_dict(i) for i in d.get("images", [])],
            tables=[RawTable.from_dict(t) for t in d.get("tables", [])],
            vectors=[RawVector.from_dict(v) for v in d.get("vectors", [])],
            raster_key=d.get("raster_key"),
            label=d.get("label"),
        )


@dataclass
class RawDocument:
    pid: str
    source_format: SourceFormat
    revision_label: str | None = None
    pages: list[RawPage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "source_format": self.source_format.value,
            "revision_label": self.revision_label,
            "pages": [p.to_dict() for p in self.pages],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RawDocument:
        return cls(
            pid=d["pid"],
            source_format=SourceFormat(d["source_format"]),
            revision_label=d.get("revision_label"),
            pages=[RawPage.from_dict(p) for p in d.get("pages", [])],
            metadata=d.get("metadata", {}),
        )
