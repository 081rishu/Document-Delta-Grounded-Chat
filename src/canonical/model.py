"""Canonical representation -- the format-agnostic model everything downstream reads.

Contract: nothing below the understanding engine (alignment, delta, report, retrieval, chat)
may branch on `source_format`. If a component needs to know whether the source was a native
PDF or a scan, that information has to arrive as *data* -- confidence, attributes -- not as a
type check. That is what makes the seam real rather than decorative.

Shape: Page -> Region -> Object. The region tier exists because alignment is hierarchical:
matching regions first shrinks the object correspondence problem from O(all objects) to
O(objects within a matched region), and it gives changes a human-meaningful location
("the titleblock", "the notes") instead of a bare coordinate.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from canonical.geometry import BBox
from canonical.ids import normalize_text
from canonical.raw import SourceFormat


class ObjectType(str, Enum):
    """What a thing is. Assigned by the understanding engine, not by adapters."""

    TEXT = "text"  # generic prose / label
    NOTE = "note"  # a numbered or bulleted note
    DIMENSION = "dimension"  # a measurement with a value and units
    TITLEBLOCK_FIELD = "titleblock_field"  # key/value in the titleblock
    TABLE_CELL = "table_cell"
    SYMBOL = "symbol"  # tagged equipment, valve, instrument bubble
    IMAGE = "image"  # raster region with no recovered text
    GEOMETRY = "geometry"  # vector content


class RegionType(str, Enum):
    TITLEBLOCK = "titleblock"
    REVISION_TABLE = "revision_table"
    NOTES = "notes"
    DRAWING_AREA = "drawing_area"
    TABLE = "table"
    HEADING = "heading"
    BODY = "body"
    UNKNOWN = "unknown"


@dataclass
class CanonicalObject:
    """The atom the delta engine compares.

    `content` is the comparable payload -- text for textual objects, a stable descriptor for
    non-textual ones. `attributes` carries type-specific structure that alignment can use as
    extra matching signal and that the delta engine can diff field-by-field (e.g. a
    dimension's numeric value separately from its rendered string).
    """

    id: str
    type: ObjectType
    bbox: BBox
    content: str
    attributes: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    source_ref: str | None = None  # back-pointer into the raw representation

    @property
    def normalized_content(self) -> str:
        return normalize_text(self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type.value,
            "bbox": self.bbox.to_list(),
            "content": self.content,
            "attributes": self.attributes,
            "confidence": self.confidence,
            "source_ref": self.source_ref,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CanonicalObject:
        return cls(
            id=d["id"],
            type=ObjectType(d["type"]),
            bbox=BBox.from_list(d["bbox"]),
            content=d["content"],
            attributes=d.get("attributes", {}),
            confidence=d.get("confidence", 1.0),
            source_ref=d.get("source_ref"),
        )


@dataclass
class Region:
    id: str
    type: RegionType
    bbox: BBox
    objects: list[CanonicalObject] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type.value,
            "bbox": self.bbox.to_list(),
            "objects": [o.to_dict() for o in self.objects],
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Region:
        return cls(
            id=d["id"],
            type=RegionType(d["type"]),
            bbox=BBox.from_list(d["bbox"]),
            objects=[CanonicalObject.from_dict(o) for o in d.get("objects", [])],
            confidence=d.get("confidence", 1.0),
        )


@dataclass
class Page:
    index: int  # 0-based
    width_pt: float
    height_pt: float
    regions: list[Region] = field(default_factory=list)
    label: str | None = None  # sheet number, e.g. "A-101"
    raster_key: str | None = None  # rendered page image, for registration and markup

    @property
    def display_label(self) -> str:
        """What a citation shows a human. Sheet number if we have one, else page number."""
        return self.label or str(self.index + 1)

    def objects(self) -> Iterator[CanonicalObject]:
        for region in self.regions:
            yield from region.objects

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "width_pt": self.width_pt,
            "height_pt": self.height_pt,
            "regions": [r.to_dict() for r in self.regions],
            "label": self.label,
            "raster_key": self.raster_key,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Page:
        return cls(
            index=d["index"],
            width_pt=d["width_pt"],
            height_pt=d["height_pt"],
            regions=[Region.from_dict(r) for r in d.get("regions", [])],
            label=d.get("label"),
            raster_key=d.get("raster_key"),
        )


@dataclass
class CanonicalDocument:
    pid: str
    source_format: SourceFormat
    revision_label: str | None = None
    pages: list[Page] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def objects(self) -> Iterator[tuple[Page, Region, CanonicalObject]]:
        """Every object with the page and region it belongs to."""
        for page in self.pages:
            for region in page.regions:
                for obj in region.objects:
                    yield page, region, obj

    def object_count(self) -> int:
        return sum(len(r.objects) for p in self.pages for r in p.regions)

    def find_object(self, object_id: str) -> tuple[Page, Region, CanonicalObject] | None:
        for page, region, obj in self.objects():
            if obj.id == object_id:
                return page, region, obj
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "source_format": self.source_format.value,
            "revision_label": self.revision_label,
            "pages": [p.to_dict() for p in self.pages],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CanonicalDocument:
        return cls(
            pid=d["pid"],
            source_format=SourceFormat(d["source_format"]),
            revision_label=d.get("revision_label"),
            pages=[Page.from_dict(p) for p in d.get("pages", [])],
            metadata=d.get("metadata", {}),
        )
