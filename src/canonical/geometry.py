"""Geometry primitives shared by the raw and canonical representations.

Coordinate convention (see CLAUDE.md): every bbox is normalized to [0, 1] relative to its
page, with the origin at the TOP-LEFT and y increasing downward. This is the image/OCR
convention, not the PDF convention -- adapters are responsible for converting.

Normalizing at the adapter boundary is what lets a 200-DPI scan and a 72-DPI native PDF be
compared without any downstream component knowing the difference.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box in normalized page coordinates, top-left origin."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"degenerate bbox: {self}")

    # -- constructors -------------------------------------------------------

    @classmethod
    def from_points(
        cls, x0: float, y0: float, x1: float, y1: float, page_w: float, page_h: float
    ) -> BBox:
        """Build from absolute coordinates that are already top-left origin."""
        if page_w <= 0 or page_h <= 0:
            raise ValueError(f"bad page size: {page_w}x{page_h}")
        lo_x, hi_x = sorted((x0, x1))
        lo_y, hi_y = sorted((y0, y1))
        return cls(
            _clamp(lo_x / page_w),
            _clamp(lo_y / page_h),
            _clamp(hi_x / page_w),
            _clamp(hi_y / page_h),
        )

    @classmethod
    def from_pdf_points(
        cls, x0: float, y0: float, x1: float, y1: float, page_w: float, page_h: float
    ) -> BBox:
        """Build from PDF user-space coordinates (bottom-left origin, y up)."""
        return cls.from_points(x0, page_h - y1, x1, page_h - y0, page_w, page_h)

    # -- derived properties -------------------------------------------------

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    # -- relations ----------------------------------------------------------

    def intersection(self, other: BBox) -> float:
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        h = min(self.y1, other.y1) - max(self.y0, other.y0)
        return w * h if w > 0 and h > 0 else 0.0

    def iou(self, other: BBox) -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains(self, other: BBox, tolerance: float = 0.0) -> bool:
        """True if `other` sits inside this box, allowing a small slack."""
        return (
            other.x0 >= self.x0 - tolerance
            and other.y0 >= self.y0 - tolerance
            and other.x1 <= self.x1 + tolerance
            and other.y1 <= self.y1 + tolerance
        )

    def center_distance(self, other: BBox) -> float:
        (ax, ay), (bx, by) = self.center, other.center
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

    def union(self, other: BBox) -> BBox:
        return BBox(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )

    # -- serialisation ------------------------------------------------------

    def to_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]

    @classmethod
    def from_list(cls, values: list[float] | tuple[float, ...]) -> BBox:
        return cls(*values)

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Map back to pixel coordinates for rendering/markup."""
        return (
            round(self.x0 * width),
            round(self.y0 * height),
            round(self.x1 * width),
            round(self.y1 * height),
        )


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))
