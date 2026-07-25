"""Segmenting a page into regions.

Regions do two jobs, and both shape how this is built.

*They give a change a human location.* "The titleblock changed" is what a reader wants; "an
object at (0.83, 0.91) changed" is not.

*They bound the matching problem.* Alignment is hierarchical -- match regions, then match
objects within matched regions -- which turns object correspondence from every-object-against
-every-object into something local. On a sheet with 1,300 labels that is the difference
between tractable and not.

Every region here is evidence-based. There is no fixed "the titleblock is the bottom-right
corner" rule, because the sample P&IDs put line numbers and grid markers there and a fixed
zone would confidently mislabel them. A titleblock exists when titleblock *keys* are present;
otherwise the page simply has no titleblock region, which is a truthful answer.

Page character is decided by content, not by format. A page dense in vector paths is a
drawing; a page that is mostly text is prose. That is a legitimate branch -- it reads what is
on the page -- unlike branching on whether the source was a PDF or a scan, which the
canonical seam forbids.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass

from canonical.geometry import BBox
from canonical.model import RegionType
from canonical.raw import RawPage
from understanding.assemble import TextRun

#: Whole-run titleblock keys. Matched exactly so that "REV" qualifies and a sentence
#: containing the word does not.
_TITLEBLOCK_KEYS = re.compile(
    r"^(rev(ision)?|dwg( no)?|drawing (no|number)|sheet|scale|date|drawn|checked|"
    r"approved|title|project|client|doc(ument)? no|job no|contract)[\s:.\-]*$",
    re.IGNORECASE,
)

_NOTES_HEADING = re.compile(r"^NOTES?[\s:.\-]*$", re.IGNORECASE)
_NUMBERED_NOTE = re.compile(r"^\d{1,3}[.)]\s+\S")

#: A titleblock is a cluster of keys, not one stray "DATE". Below this it is coincidence.
_MIN_TITLEBLOCK_KEYS = 3

#: Padding applied around an evidence-derived region, in normalized units, so the values
#: beside their keys are included.
_TITLEBLOCK_PAD = 0.03


@dataclass
class RegionPlan:
    """A candidate region: what it is and where. Objects are assigned to it later."""

    type: RegionType
    bbox: BBox
    #: Higher wins when regions overlap. Specific beats general -- a table inside a drawing
    #: area is a table.
    priority: int = 0


def left_alignment(runs: list[TextRun]) -> float:
    """Fraction of runs sharing the most common left edge.

    Prose returns to a margin line after line; a drawing's labels sit wherever the geometry
    puts them. Measured on the sample set: the native P&ID scores 0.09 and the scanned one
    0.18, while prose pages score 0.36 to 0.81.
    """
    if not runs:
        return 1.0
    edges = Counter(round(run.bbox.x0, 2) for run in runs)
    return edges.most_common(1)[0][1] / len(runs)


def table_coverage(page: RawPage) -> float:
    """Fraction of the page covered by detected tables (overlaps not deducted)."""
    return min(1.0, sum(table.bbox.area for table in page.tables))


def is_drawing_page(
    page: RawPage, runs: list[TextRun], *, align_max: float, table_max: float
) -> bool:
    """Whether this page is spatially laid out rather than flowing prose.

    Deliberately *not* vector count. A scanned drawing has no vector layer at all, so
    counting paths would classify every scan as prose -- and the whole point of the
    canonical seam is that nothing below it may branch on where the content came from. Text
    layout survives rasterisation; vector geometry does not.

    The table guard exists because a dense table also scatters text -- cells sit in columns
    rather than at a margin -- and would otherwise read as a drawing.

    Naming, stated honestly: what this measures is "text does not return to a margin", which
    is true of a P&ID and equally true of a datasheet page built around a characteristic
    curve or a timing diagram. Such pages are classified DRAWING_AREA, and on the sample
    datasheet that is most of the technical content while the pure legal-notice pages come
    out as prose. That is the right split for the purpose the region serves -- bounding the
    matching problem and locating a change for a reader -- even though "drawing" overclaims
    for a figure on a datasheet page.
    """
    if table_coverage(page) >= table_max:
        return False
    return left_alignment(runs) < align_max


def segment(
    page: RawPage, runs: list[TextRun], *, align_max: float, table_max: float
) -> list[RegionPlan]:
    """Plan the regions for a page, most specific first."""
    drawing = is_drawing_page(page, runs, align_max=align_max, table_max=table_max)
    plans: list[RegionPlan] = []

    plans.extend(_table_regions(page))
    titleblock = _titleblock_region(runs)
    if titleblock is not None:
        plans.append(titleblock)
    plans.extend(_notes_regions(runs))

    # The catch-all, always last and always present, so no object is ever homeless.
    plans.append(
        RegionPlan(
            type=RegionType.DRAWING_AREA if drawing else RegionType.BODY,
            bbox=BBox(0.0, 0.0, 1.0, 1.0),
            priority=-1,
        )
    )
    return plans


def _table_regions(page: RawPage) -> list[RegionPlan]:
    """Tables the adapter found. Their cells never become objects -- see pdf_native -- but
    their extent is a region, and their per-cell geometry gives row/col attribution."""
    return [RegionPlan(RegionType.TABLE, table.bbox, priority=10) for table in page.tables]


def _titleblock_region(runs: list[TextRun]) -> RegionPlan | None:
    """The titleblock, if the page has one.

    Located by finding its keys and taking their extent, rather than by assuming a corner.
    The sample P&IDs have line numbers and grid markers in the bottom-right, so a positional
    rule would label those a titleblock and every change there would be reported in the
    wrong place.
    """
    keys = [run for run in runs if _TITLEBLOCK_KEYS.match(run.text.strip())]
    if len(keys) < _MIN_TITLEBLOCK_KEYS:
        return None

    box = keys[0].bbox
    for run in keys[1:]:
        box = box.union(run.bbox)

    # Keys sprayed across the whole sheet are not a titleblock, they are a coincidence of
    # vocabulary. A real one is compact.
    if box.width > 0.6 and box.height > 0.6:
        return None

    padded = BBox(
        max(0.0, box.x0 - _TITLEBLOCK_PAD),
        max(0.0, box.y0 - _TITLEBLOCK_PAD),
        min(1.0, box.x1 + _TITLEBLOCK_PAD),
        min(1.0, box.y1 + _TITLEBLOCK_PAD),
    )
    return RegionPlan(RegionType.TITLEBLOCK, padded, priority=8)


def _notes_regions(runs: list[TextRun]) -> list[RegionPlan]:
    """Blocks of numbered notes, optionally introduced by a NOTES heading.

    Notes are their own kind of content: a revision that renumbers or deletes one is a
    routine change, and grouping them means the report can say "note 19 was removed" rather
    than naming a coordinate.
    """
    numbered = [run for run in runs if _NUMBERED_NOTE.match(run.text.strip())]
    if len(numbered) < 2:
        return []

    box = numbered[0].bbox
    for run in numbered[1:]:
        box = box.union(run.bbox)

    # Pull in a NOTES heading sitting immediately above the block.
    for run in runs:
        if _NOTES_HEADING.match(run.text.strip()) and run.bbox.y1 <= box.y0 + 0.05:
            box = box.union(run.bbox)
            break

    return [RegionPlan(RegionType.NOTES, box, priority=5)]


def heading_threshold(runs: list[TextRun], ratio: float) -> float | None:
    """Font size above which a run reads as a heading, or None if type sizes are uniform.

    Relative to the page's own median, because absolute point sizes mean nothing across
    documents -- a P&ID's body text is 5.8pt and the datasheet's is 9pt.
    """
    sizes = [run.font_size for run in runs if run.font_size]
    if len(sizes) < 5:
        return None
    median = statistics.median(sizes)
    if median <= 0:
        return None
    return median * ratio


def assign(plans: list[RegionPlan], box: BBox) -> RegionPlan:
    """The region an object belongs to: the highest-priority plan containing its centre.

    Centre rather than full containment, because a run straddling a table border should
    still land in the table rather than falling through to the catch-all.
    """
    cx, cy = box.center
    point = BBox(cx, cy, cx, cy)
    candidates = [plan for plan in plans if plan.bbox.contains(point)]
    if not candidates:
        return plans[-1]  # the catch-all covers the whole page
    return max(candidates, key=lambda plan: (plan.priority, -plan.bbox.area))
