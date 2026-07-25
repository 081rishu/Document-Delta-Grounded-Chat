"""Applying scripted edits to a native PDF to produce revision B.

Mechanics that matter:

*Redaction, not white boxes.* Covering text with a filled rectangle looks right but leaves
the original string in the text layer, so the delta engine would extract the old value and
find no change. `add_redact_annot` + `apply_redactions` genuinely removes the content.

*Line art must survive.* These P&IDs are ~5,000 vector paths. Redaction defaults to erasing
graphics inside the rectangle, which would punch holes in the drawing and manufacture
changes we never labelled. `PDF_REDACT_LINE_ART_NONE` preserves them (verified: 4,595
vectors in, 4,595 out).

*Batch per page.* All redactions for a page are applied in one pass before any text is
inserted -- otherwise a later redaction can erase text an earlier edit just wrote.

Known artifact, documented in provenance: replacement text is drawn in Helvetica rather than
the document's original face, because the original fonts are not guaranteed to be embedded
in a re-usable form. This gives edited words a subtly different typeface. It is deliberately
*not* used as a matching signal anywhere in the pipeline -- doing so would let the delta
engine cheat by detecting the generator rather than the change.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Any

import fitz
import numpy as np

from canonical.geometry import BBox
from canonical.model import ObjectType
from delta.types import ChangeType
from samples.groundtruth import GroundTruthChange
from samples.mutations import describe, mutate
from samples.targets import EditTarget

#: Font used for all inserted text. See the module docstring.
_INSERT_FONT = "helv"

#: Baseline sits this fraction of the font size above the bottom of the word box. Derived
#: empirically against the sample P&IDs; keeps replacements visually aligned with neighbours.
_BASELINE_RATIO = 0.19

#: Plausible content for an added annotation, in the register of a real P&ID markup.
_ADDITION_TEMPLATES = [
    "NOTE {n}",
    "HOLD {n}",
    "SEE DWG {n}",
    "TYP. {n} PLCS",
]


class EditOp(str, Enum):
    MODIFY = "modify_text"
    DELETE = "delete_text"
    ADD = "add_text"
    MOVE = "move_text"
    RERENDER = "rerender_text"  # near-miss probe: removed and redrawn unchanged


@dataclass
class PlannedEdit:
    op: EditOp
    target: EditTarget | None  # None only for ADD, which invents its own location
    new_text: str | None = None
    new_rect: tuple[float, float, float, float] | None = None


class EditApplicationError(RuntimeError):
    """An edit could not be applied. Never silently skipped -- a skipped edit that still
    appears in ground truth would be scored as a change the engine failed to find."""


def apply_edits(doc: Any, edits: list[PlannedEdit]) -> list[GroundTruthChange]:
    """Apply planned edits in place and return the ground truth they represent.

    Ground truth is derived from what was *actually applied*, not from what was planned.
    """
    changes: list[GroundTruthChange] = []
    by_page: dict[int, list[PlannedEdit]] = {}
    for edit in edits:
        page_index = edit.target.page_index if edit.target else _page_of(edit)
        by_page.setdefault(page_index, []).append(edit)

    for page_index, page_edits in sorted(by_page.items()):
        page = doc[page_index]
        page_w, page_h = page.rect.width, page.rect.height

        # Phase 1 -- remove. Everything that vacates space does so before anything is drawn.
        for edit in page_edits:
            if edit.op in (EditOp.MODIFY, EditOp.DELETE, EditOp.MOVE, EditOp.RERENDER):
                assert edit.target is not None
                page.add_redact_annot(fitz.Rect(*edit.target.rect), cross_out=False)

        if any(
            e.op in (EditOp.MODIFY, EditOp.DELETE, EditOp.MOVE, EditOp.RERENDER)
            for e in page_edits
        ):
            page.apply_redactions(
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                images=fitz.PDF_REDACT_IMAGE_NONE,
            )

        # Phase 2 -- draw.
        for edit in page_edits:
            changes.extend(_draw_and_record(page, edit, page_index, page_w, page_h))

    return changes


def _draw_and_record(
    page: Any, edit: PlannedEdit, page_index: int, page_w: float, page_h: float
) -> list[GroundTruthChange]:
    target = edit.target
    gt_id = _gt_id(edit, page_index)

    if edit.op is EditOp.DELETE:
        assert target is not None
        return [
            GroundTruthChange(
                gt_id=gt_id,
                change_type=ChangeType.REMOVED,
                object_type=target.object_type,
                page_a=page_index,
                before=target.text,
                bbox_a=_bbox(target.rect, page_w, page_h),
                description=f"{target.kind.value} {target.text!r} deleted",
                edit_op=edit.op.value,
            )
        ]

    if edit.op is EditOp.MODIFY:
        assert target is not None and edit.new_text is not None
        rect = _insert(page, target.rect, edit.new_text, target.font_size)
        return [
            GroundTruthChange(
                gt_id=gt_id,
                change_type=ChangeType.MODIFIED,
                object_type=target.object_type,
                page_a=page_index,
                page_b=page_index,
                before=target.text,
                after=edit.new_text,
                bbox_a=_bbox(target.rect, page_w, page_h),
                bbox_b=_bbox(rect, page_w, page_h),
                description=describe(target.kind, target.text, edit.new_text),
                edit_op=edit.op.value,
            )
        ]

    if edit.op is EditOp.MOVE:
        assert target is not None and edit.new_rect is not None
        rect = _insert(page, edit.new_rect, target.text, target.font_size)
        return [
            GroundTruthChange(
                gt_id=gt_id,
                change_type=ChangeType.MOVED,
                object_type=target.object_type,
                page_a=page_index,
                page_b=page_index,
                before=target.text,
                after=target.text,
                bbox_a=_bbox(target.rect, page_w, page_h),
                bbox_b=_bbox(rect, page_w, page_h),
                description=f"{target.kind.value} {target.text!r} relocated on the sheet",
                edit_op=edit.op.value,
            )
        ]

    if edit.op is EditOp.ADD:
        assert edit.new_text is not None and edit.new_rect is not None
        size = edit.target.font_size if edit.target else 6.0
        rect = _insert(page, edit.new_rect, edit.new_text, size)
        return [
            GroundTruthChange(
                gt_id=gt_id,
                change_type=ChangeType.ADDED,
                object_type=ObjectType.NOTE,
                page_b=page_index,
                after=edit.new_text,
                bbox_b=_bbox(rect, page_w, page_h),
                description=f"annotation {edit.new_text!r} added",
                edit_op=edit.op.value,
            )
        ]

    if edit.op is EditOp.RERENDER:
        # Removed and redrawn with identical content. The typeface and metrics shift very
        # slightly; a correct engine reports nothing. Recorded as a probe, not a change.
        assert target is not None
        rect = _insert(page, target.rect, target.text, target.font_size)
        return [
            GroundTruthChange(
                gt_id=gt_id,
                change_type=ChangeType.UNCHANGED,
                object_type=target.object_type,
                page_a=page_index,
                page_b=page_index,
                before=target.text,
                after=target.text,
                bbox_a=_bbox(target.rect, page_w, page_h),
                bbox_b=_bbox(rect, page_w, page_h),
                description=(
                    f"{target.text!r} re-rendered without semantic change "
                    f"-- reporting this is a false positive"
                ),
                edit_op=edit.op.value,
            )
        ]

    raise EditApplicationError(f"unhandled edit op {edit.op}")


def _insert(
    page: Any, rect: tuple[float, float, float, float], text: str, font_size: float
) -> tuple[float, float, float, float]:
    """Draw text at a word box's position and return the box it actually occupies."""
    x0, _, _, y1 = rect
    baseline = fitz.Point(x0, y1 - font_size * _BASELINE_RATIO)
    inserted = page.insert_text(
        baseline, text, fontname=_INSERT_FONT, fontsize=font_size, color=(0, 0, 0)
    )
    if inserted < 0:
        raise EditApplicationError(f"could not insert {text!r} at {rect}")

    width = fitz.get_text_length(text, fontname=_INSERT_FONT, fontsize=font_size)
    return (x0, y1 - font_size, x0 + width, y1)


def _bbox(rect: tuple[float, float, float, float], page_w: float, page_h: float) -> BBox:
    # PyMuPDF page coordinates are already top-left origin, matching our convention.
    return BBox.from_points(rect[0], rect[1], rect[2], rect[3], page_w, page_h)


def _gt_id(edit: PlannedEdit, page_index: int) -> str:
    from canonical.ids import content_id

    anchor = edit.target.text if edit.target else (edit.new_text or "")
    rect = edit.target.rect if edit.target else (edit.new_rect or (0, 0, 0, 0))
    return content_id("gt", edit.op.value, page_index, anchor, *(round(v, 1) for v in rect))


def _page_of(edit: PlannedEdit) -> int:
    if edit.target is not None:
        return edit.target.page_index
    raise EditApplicationError("edit has no page anchor")


# -- free space -------------------------------------------------------------


class OccupancyGrid:
    """Map of where a page already has ink.

    Additions and relocations need somewhere empty to land. Drawing a new note on top of
    existing content would create visual changes we never labelled, which the engine would
    correctly report and the scorecard would wrongly count as false positives.

    Built by rendering the page at low resolution and looking for ink, rather than by
    unioning element bounding boxes. On a P&ID a single long polyline's bounding rectangle
    covers half the sheet, so the bbox approach marks almost the whole page as occupied and
    no free space is ever found. Actual pixels do not have that problem.
    """

    def __init__(self, page: Any, dpi: int = 60, ink_threshold: int = 250) -> None:
        self.page_w, self.page_h = page.rect.width, page.rect.height
        pixmap = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
        samples = np.frombuffer(pixmap.samples, dtype=np.uint8)
        self.ink = samples.reshape(pixmap.height, pixmap.width) < ink_threshold
        self.rows, self.cols = self.ink.shape

    def _col(self, x: float) -> int:
        return max(0, min(self.cols - 1, int(x / self.page_w * self.cols)))

    def _row(self, y: float) -> int:
        return max(0, min(self.rows - 1, int(y / self.page_h * self.rows)))

    def is_free(self, x0: float, y0: float, x1: float, y1: float, margin: float = 2.0) -> bool:
        c0, c1 = self._col(x0 - margin), self._col(x1 + margin)
        r0, r1 = self._row(y0 - margin), self._row(y1 + margin)
        return not bool(self.ink[r0 : r1 + 1, c0 : c1 + 1].any())

    def find_spot(
        self, width: float, height: float, rng: random.Random, attempts: int = 400
    ) -> tuple[float, float, float, float] | None:
        """A free rectangle of the requested size, or None if the page is too full."""
        for _ in range(attempts):
            x0 = rng.uniform(0.03, 0.95) * self.page_w
            y0 = rng.uniform(0.03, 0.95) * self.page_h
            if x0 + width > self.page_w * 0.98 or y0 + height > self.page_h * 0.98:
                continue
            if self.is_free(x0, y0, x0 + width, y0 + height):
                return (x0, y0, x0 + width, y0 + height)
        return None

    def find_spot_near(
        self,
        rect: tuple[float, float, float, float],
        rng: random.Random,
        max_offset: float = 0.06,
    ) -> tuple[float, float, float, float] | None:
        """Free space within `max_offset` of a rectangle -- used to relocate a label.

        A move should stay in the same neighbourhood: shifting a tag to the far side of the
        sheet is not a move an engineer makes, and it would let a naive matcher off the hook
        by making the displacement obvious.
        """
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        span_x, span_y = max_offset * self.page_w, max_offset * self.page_h
        for _ in range(200):
            dx = rng.uniform(-span_x, span_x)
            dy = rng.uniform(-span_y, span_y)
            if abs(dx) < w and abs(dy) < h:
                continue  # too small a shift to be a move at all
            x0, y0 = rect[0] + dx, rect[1] + dy
            if not (x0 > 0 and x0 + w < self.page_w and y0 > 0 and y0 + h < self.page_h):
                continue
            if self.is_free(x0, y0, x0 + w, y0 + h):
                return (x0, y0, x0 + w, y0 + h)
        return None


def addition_text(rng: random.Random) -> str:
    return rng.choice(_ADDITION_TEMPLATES).format(n=rng.randint(20, 99))


__all__ = [
    "EditApplicationError",
    "EditOp",
    "OccupancyGrid",
    "PlannedEdit",
    "addition_text",
    "apply_edits",
    "mutate",
]
