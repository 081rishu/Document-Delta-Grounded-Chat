"""The understanding engine: raw representation in, canonical representation out.

This is the seam. Above it, adapters know about PDFs and pixels. Below it, nothing does --
alignment, the delta engine, the report and chat all read `CanonicalDocument` and cannot tell
whether a word was extracted from a text layer or recovered from a scan, except through the
`confidence` that travels with it.

Everything here is deterministic. There is no model in this stage, by choice: assembling
words into runs is geometry, typing them is notation, and locating regions is layout. All
three are exact and free, and a model would introduce cost and drift for a slightly worse
answer. The LLM's place in the delta path is later, judging whether a detected change
*matters* -- which is the question no rule can answer.

Vector geometry is aggregated per region rather than promoted to per-path objects. Matching
3,300 anonymous line segments against 3,300 others is both intractable and meaningless, since
a line segment has no identity to match on. One geometry object per region carries the
summary, with a stable descriptor as its content and the counts as attributes, so a small
difference in path count is a matter for the delta engine's tolerance rather than an
automatic "modified".
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from canonical.geometry import BBox
from canonical.ids import content_id, normalize_text
from canonical.model import (
    CanonicalDocument,
    CanonicalObject,
    ObjectType,
    Page,
    Region,
    RegionType,
)
from canonical.raw import RawDocument, RawPage, RawVector, TextSource
from config import Config
from observability.tracing import Tracer
from understanding.assemble import TextRun, assemble_runs
from understanding.classify import classify
from understanding.regions import RegionPlan, assign, heading_threshold, segment


@dataclass
class _Cell:
    bbox: BBox
    row: int
    col: int


class UnderstandingEngine:
    def __init__(self, config: Config, tracer: Tracer) -> None:
        self.config = config
        self.tracer = tracer

    def understand(self, document: RawDocument) -> CanonicalDocument:
        with self.tracer.span("understand", pid=document.pid) as span:
            pages = [self._page(page) for page in document.pages]
            span.set(
                pages=len(pages),
                objects=sum(len(r.objects) for p in pages for r in p.regions),
                regions=sum(len(p.regions) for p in pages),
                drawing_pages=sum(
                    1 for p in pages for r in p.regions if r.type is RegionType.DRAWING_AREA
                ),
            )

        return CanonicalDocument(
            pid=document.pid,
            source_format=document.source_format,
            revision_label=document.revision_label,
            pages=pages,
            metadata=document.metadata,
        )

    # -- one page -----------------------------------------------------------

    def _page(self, raw: RawPage) -> Page:
        runs = assemble_runs(raw, self.config.assembly_gap_ratio)
        plans = segment(
            raw,
            runs,
            align_max=self.config.drawing_align_max,
            table_max=self.config.drawing_max_table_coverage,
        )
        threshold = heading_threshold(runs, self.config.heading_font_ratio)
        cells = _cells(raw)

        grouped: dict[int, list[CanonicalObject]] = {index: [] for index in range(len(plans))}
        seen: Counter[str] = Counter()

        for run in runs:
            index = plans.index(assign(plans, run.bbox))
            plan = plans[index]
            cell = _cell_for(cells, run.bbox)
            is_heading = bool(threshold and run.font_size and run.font_size >= threshold)

            object_type, type_confidence = classify(
                run.text,
                region_type=plan.type,
                in_table_cell=cell is not None,
                is_heading=is_heading,
            )
            grouped[index].append(
                _build_object(run, raw, object_type, type_confidence, cell, is_heading, seen)
            )

        for index, plan in enumerate(plans):
            geometry = _geometry_object(raw, plan, seen)
            if geometry is not None:
                grouped[index].append(geometry)

        regions = [
            Region(
                id=content_id("reg", raw.index, plan.type.value, *_coarse(plan.bbox)),
                type=plan.type,
                bbox=plan.bbox,
                objects=grouped[index],
                confidence=1.0,
            )
            for index, plan in enumerate(plans)
            if grouped[index]  # an empty region is noise in the report and in matching
        ]

        return Page(
            index=raw.index,
            width_pt=raw.width_pt,
            height_pt=raw.height_pt,
            regions=regions,
            label=raw.label,
            raster_key=raw.raster_key,
        )


# -- objects ----------------------------------------------------------------


def _build_object(
    run: TextRun,
    raw: RawPage,
    object_type: ObjectType,
    type_confidence: float,
    cell: _Cell | None,
    is_heading: bool,
    seen: Counter[str],
) -> CanonicalObject:
    attributes: dict[str, object] = {}
    if run.font_size:
        attributes["font_size"] = round(run.font_size, 2)
    if run.angle_deg:
        attributes["angle_deg"] = run.angle_deg
    if is_heading:
        attributes["heading"] = True
    if cell is not None:
        # (row, column) is a stronger matching key than position: inserting a row shifts
        # every cell below it, but "row 12, column 3" identifies the same logical cell
        # across revisions.
        attributes["table_row"] = cell.row
        attributes["table_col"] = cell.col

    # Type confidence is metadata about the *label*, not about the text. Keeping it out of
    # `confidence` is not tidiness -- combining them was a real bug. A line number types at
    # 0.9, which dragged the object below the "extraction is exact" bar, so the delta engine
    # applied the OCR noise floor to text-layer content and silently swallowed genuine
    # changes: 4"-PV-26-9021-FC11S-38 to 6"-PV-26-9021-FC11S-38 scores 0.955 similarity and
    # was written off as jitter.
    attributes["type_confidence"] = round(type_confidence, 3)

    return CanonicalObject(
        id=_object_id(raw.index, object_type, run, seen),
        type=object_type,
        bbox=run.bbox,
        content=run.text,
        attributes=attributes,
        # Extraction confidence only: how much do we trust that this text is what the
        # document says. 1.0 from a PDF text layer, lower from OCR. Everything downstream
        # that reasons about trust -- the noise floor, confidence reweighting in matching,
        # delta confidence -- means this and only this.
        confidence=run.confidence,
        source_ref=run.source.value,
    )


def _object_id(page_index: int, object_type: ObjectType, run: TextRun, seen: Counter[str]) -> str:
    """A content-derived id, stable across runs and across revisions.

    Location is included but deliberately coarse (1% of the page), so an unchanged object
    gets the same id in both revisions -- useful when reading a trace -- while two different
    objects rarely collide. Where they do, an occurrence counter disambiguates, so ids stay
    unique without becoming positional.
    """
    base = content_id(
        "obj",
        page_index,
        object_type.value,
        normalize_text(run.text),
        *_coarse(run.bbox),
    )
    seen[base] += 1
    return base if seen[base] == 1 else f"{base}#{seen[base]}"


def _coarse(box: BBox) -> tuple[float, float]:
    return round(box.x0, 2), round(box.y0, 2)


# -- tables -----------------------------------------------------------------


def _cells(raw: RawPage) -> list[_Cell]:
    return [
        _Cell(bbox=cell.bbox, row=cell.row, col=cell.col)
        for table in raw.tables
        for cell in table.cells
    ]


def _cell_for(cells: list[_Cell], box: BBox) -> _Cell | None:
    """The table cell containing a run's centre, if any.

    Smallest containing cell wins: `find_tables` sometimes reports nested or overlapping
    structures, and the tightest one is the real cell.
    """
    cx, cy = box.center
    point = BBox(cx, cy, cx, cy)
    matches = [cell for cell in cells if cell.bbox.contains(point)]
    if not matches:
        return None
    return min(matches, key=lambda cell: cell.bbox.area)


# -- geometry ---------------------------------------------------------------


def _geometry_object(raw: RawPage, plan: RegionPlan, seen: Counter[str]) -> CanonicalObject | None:
    """One object summarising the vector content of a region.

    Content is a stable descriptor, not the counts. If the counts were the content, two
    revisions differing by a single path would compare as modified text and be reported as a
    change with no tolerance possible. As attributes they are numbers the delta engine can
    compare with a threshold -- which is the difference between noticing a redrawn pipe run
    and reporting noise.

    Only meaningful where vectors exist, so a scanned page produces none. That asymmetry is
    real: a scan has no vector layer, and pretending otherwise would invent a signal.
    """
    inside = [vector for vector in raw.vectors if _centre_in(vector, plan.bbox)]
    if not inside:
        return None

    kinds = Counter(vector.kind for vector in inside)
    box = inside[0].bbox
    for vector in inside[1:]:
        box = box.union(vector.bbox)

    base = content_id("obj", raw.index, "geometry", plan.type.value, *_coarse(plan.bbox))
    seen[base] += 1

    return CanonicalObject(
        id=base if seen[base] == 1 else f"{base}#{seen[base]}",
        type=ObjectType.GEOMETRY,
        bbox=box,
        content=f"geometry:{plan.type.value}",
        attributes={
            "vector_count": len(inside),
            "kind_counts": dict(sorted(kinds.items())),
        },
        confidence=1.0,
        source_ref=TextSource.TEXT_LAYER.value,
    )


def _centre_in(vector: RawVector, box: BBox) -> bool:
    cx, cy = vector.bbox.center
    return box.x0 <= cx <= box.x1 and box.y0 <= cy <= box.y1
