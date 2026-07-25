"""Scoring how alike two objects are.

This is the heart of alignment, and the assignment says so: matching is the hard part, not
diffing. Once two objects are correctly paired, deciding what changed between them is
comparison; the difficulty is deciding they are the same object at all when their text
differs, their position moved, or both.

Four signals, each answering a different question:

  text        do they say the same thing?
  spatial     are they in the same place?
  type        are they the same kind of thing?
  structural  do they occupy the same cell of the same table?

The weights are configuration, but the *relative* weighting is a judgement worth stating.
Text dominates because content identifies an object far better than position does: a note
that moved is still recognisably that note, whereas two different labels at the same
coordinate are not the same object. Position breaks ties -- and on a P&ID, where "26" appears
in dozens of places, it is what stops them collapsing into each other.

Two adjustments matter more than the base weights:

*Confidence reweighting.* A vision model recovers text well and geometry poorly. When either
object came from OCR, weight shifts from spatial to text in proportion to how little we trust
the extraction. Without this, the scanned path is matched largely on coordinates we know are
approximate.

*Structural override.* When both objects sit in a table cell, (row, column) agreement carries
most of the score. Insert a row into a 34-row table and every cell below it shifts, so spatial
similarity collapses -- but "row 12, column 3" still identifies the same logical cell. This is
the one place where a document's own structure beats geometry outright.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rapidfuzz import fuzz

from canonical.ids import normalize_text
from canonical.model import CanonicalObject

#: Centre separation, in normalized page units, at which spatial similarity falls to ~1/e.
#: Roughly 5% of the page: generous enough to survive a nudged label, tight enough that two
#: unrelated objects on opposite sides of a sheet score near zero.
_DISTANCE_DECAY = 0.05

#: Two objects of different types can still be the same object -- a value that gained a unit
#: changes type. Partial credit rather than a veto.
_TYPE_MISMATCH_CREDIT = 0.3

#: Share of the score handed to table structure when both objects have it.
_STRUCTURAL_SHARE = 0.35


@dataclass(frozen=True)
class Score:
    """A match score and the evidence behind it, so a trace can explain any pairing."""

    total: float
    text: float
    spatial: float
    type: float
    structural: float | None = None

    def describe(self) -> dict[str, float | None]:
        return {
            "total": round(self.total, 4),
            "text": round(self.text, 4),
            "spatial": round(self.spatial, 4),
            "type": round(self.type, 4),
            "structural": None if self.structural is None else round(self.structural, 4),
        }


def text_similarity(a: CanonicalObject, b: CanonicalObject) -> float:
    """Normalized edit similarity in [0, 1].

    Case and whitespace are folded; digits and punctuation are not. A dimension changing
    from 12.5 to 12,5 is a real change, and normalising it away would hide it.
    """
    left, right = normalize_text(a.content), normalize_text(b.content)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return fuzz.ratio(left, right) / 100.0


def spatial_similarity(a: CanonicalObject, b: CanonicalObject, dx: float, dy: float) -> float:
    """Positional agreement, after carrying B into A's frame.

    Overlap and centre distance are combined rather than one or the other: overlap is the
    stronger signal when boxes are comparable in size, but goes to zero the moment they stop
    touching, at which point distance still distinguishes "just nudged" from "elsewhere".
    """
    shifted = _shift(b, dx, dy)
    overlap = a.bbox.iou(shifted.bbox)
    distance = a.bbox.center_distance(shifted.bbox)
    proximity = math.exp(-distance / _DISTANCE_DECAY)
    return 0.6 * overlap + 0.4 * proximity


def type_similarity(a: CanonicalObject, b: CanonicalObject) -> float:
    return 1.0 if a.type is b.type else _TYPE_MISMATCH_CREDIT


def structural_similarity(a: CanonicalObject, b: CanonicalObject) -> float | None:
    """Table-cell agreement, or None when either object is not in a table."""
    a_row, a_col = a.attributes.get("table_row"), a.attributes.get("table_col")
    b_row, b_col = b.attributes.get("table_row"), b.attributes.get("table_col")
    if a_row is None or b_row is None or a_col is None or b_col is None:
        return None
    if a_row == b_row and a_col == b_col:
        return 1.0
    if a_col == b_col:
        # Same column, different row: a row was probably inserted or removed above. Still
        # meaningful evidence, since columns are far more stable than rows.
        return 0.5
    return 0.0


def score(
    a: CanonicalObject,
    b: CanonicalObject,
    *,
    weight_text: float,
    weight_spatial: float,
    weight_type: float,
    dx: float = 0.0,
    dy: float = 0.0,
    same_region: bool = False,
    max_displacement: float | None = None,
) -> Score:
    """Overall similarity of two objects, with its components."""
    text = text_similarity(a, b)
    spatial = spatial_similarity(a, b, dx, dy)
    kind = type_similarity(a, b)

    # A locality gate, not a soft penalty. Confidence reweighting makes matching
    # text-dominant on OCR content, at which point a short repeated string matches an
    # identical one anywhere on the sheet -- and a high text score drowns out however bad
    # the spatial term is. A revision relocates a label; it does not teleport it.
    if (
        max_displacement is not None
        and a.bbox.center_distance(_shift(b, dx, dy).bbox) > max_displacement
    ):
        return Score(total=0.0, text=text, spatial=spatial, type=kind)

    w_text, w_spatial = _reweight_for_confidence(a, b, weight_text, weight_spatial)
    total = w_text * text + w_spatial * spatial + weight_type * kind

    structural = structural_similarity(a, b)
    if structural is not None:
        total = (1.0 - _STRUCTURAL_SHARE) * total + _STRUCTURAL_SHARE * structural

    if same_region:
        # A soft nudge, not a gate. Region segmentation is itself a heuristic, so making
        # matching *depend* on it would let one segmentation error silently destroy real
        # matches. As a tie-breaker it helps; as a precondition it would be fragile.
        total = min(1.0, total * 1.05)

    return Score(total=total, text=text, spatial=spatial, type=kind, structural=structural)


def _reweight_for_confidence(
    a: CanonicalObject, b: CanonicalObject, weight_text: float, weight_spatial: float
) -> tuple[float, float]:
    """Shift weight from position to content when extraction was uncertain.

    OCR recovers what a label says far better than where it is. Trusting its geometry as
    much as a text layer's would match scanned objects largely on coordinates we already
    know are approximate.
    """
    trust = min(a.confidence, b.confidence)
    if trust >= 0.95:
        return weight_text, weight_spatial

    moved = weight_spatial * (1.0 - trust)
    return weight_text + moved, weight_spatial - moved


def _shift(obj: CanonicalObject, dx: float, dy: float) -> CanonicalObject:
    if dx == 0.0 and dy == 0.0:
        return obj
    from canonical.geometry import BBox

    box = obj.bbox
    return CanonicalObject(
        id=obj.id,
        type=obj.type,
        bbox=BBox(
            max(0.0, min(1.0, box.x0 + dx)),
            max(0.0, min(1.0, box.y0 + dy)),
            max(0.0, min(1.0, box.x1 + dx)),
            max(0.0, min(1.0, box.y1 + dy)),
        ),
        content=obj.content,
        attributes=obj.attributes,
        confidence=obj.confidence,
        source_ref=obj.source_ref,
    )
