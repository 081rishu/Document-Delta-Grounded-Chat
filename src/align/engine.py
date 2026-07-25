"""The alignment engine: two canonical documents in, a correspondence out.

Deliberately stops short of deciding what changed. Its answer is "this object in revision A
is that object in revision B, and here is how sure I am" -- the delta engine turns that into
added, removed, modified and moved. Keeping the two apart matters because they fail
differently: an alignment failure invents changes that do not exist, while a classification
failure mislabels changes that do. Traces distinguish them, and so does the eval.

Region matching runs, but only to produce evidence. Its output is a set of matched region
pairs handed to object scoring as a tie-breaker, never as a filter -- see matching.py for
why making object correspondence depend on segmentation would be fragile.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from align import registration
from align.matching import (
    ObjectMatch,
    ObjectRef,
    PageMatch,
    Unmatched,
    match_objects,
    match_pages,
)
from align.registration import Registration
from canonical.model import CanonicalDocument, Page, Region
from config import Config
from observability.tracing import Tracer
from store.artifacts import ArtifactStore


@dataclass
class PageAlignment:
    """Everything discovered about one pair of matched sheets."""

    page_a: Page
    page_b: Page
    similarity: float
    registration: Registration
    matches: list[ObjectMatch] = field(default_factory=list)
    unmatched_a: list[Unmatched] = field(default_factory=list)
    unmatched_b: list[Unmatched] = field(default_factory=list)


@dataclass
class Alignment:
    """The full correspondence between two revisions."""

    pid_a: str
    pid_b: str
    pages: list[PageAlignment] = field(default_factory=list)
    #: Sheets present in one revision only. Every object on them is an addition or a
    #: removal, but recorded at sheet level so the report can say so once instead of
    #: repeating it for a thousand objects.
    pages_only_in_a: list[Page] = field(default_factory=list)
    pages_only_in_b: list[Page] = field(default_factory=list)

    @property
    def matches(self) -> list[ObjectMatch]:
        return [match for page in self.pages for match in page.matches]

    @property
    def unmatched_a(self) -> list[Unmatched]:
        return [ref for page in self.pages for ref in page.unmatched_a]

    @property
    def unmatched_b(self) -> list[Unmatched]:
        return [ref for page in self.pages for ref in page.unmatched_b]

    def summary(self) -> dict[str, object]:
        return {
            "pages_matched": len(self.pages),
            "pages_only_in_a": len(self.pages_only_in_a),
            "pages_only_in_b": len(self.pages_only_in_b),
            "objects_matched": len(self.matches),
            "objects_only_in_a": len(self.unmatched_a),
            "objects_only_in_b": len(self.unmatched_b),
            "sheet_reordering": any(
                page.page_a.index != page.page_b.index for page in self.pages
            ),
        }


class AlignmentEngine:
    def __init__(self, config: Config, tracer: Tracer, store: ArtifactStore) -> None:
        self.config = config
        self.tracer = tracer
        self.store = store

    def align(self, a: CanonicalDocument, b: CanonicalDocument) -> Alignment:
        with self.tracer.span("align", pid_a=a.pid, pid_b=b.pid) as span:
            page_matches, only_a, only_b = self._match_pages(a, b)

            result = Alignment(
                pid_a=a.pid,
                pid_b=b.pid,
                pages_only_in_a=only_a,
                pages_only_in_b=only_b,
            )
            for page_match in page_matches:
                result.pages.append(self._align_pages(page_match))

            span.set(**result.summary())
            return result

    # -- pages --------------------------------------------------------------

    def _match_pages(
        self, a: CanonicalDocument, b: CanonicalDocument
    ) -> tuple[list[PageMatch], list[Page], list[Page]]:
        with self.tracer.span("align.pages") as span:
            matches, only_a, only_b = match_pages(a, b, self.config.page_match_threshold)
            span.set(
                matched=len(matches),
                only_in_a=len(only_a),
                only_in_b=len(only_b),
                pairs=[
                    {
                        "a": m.page_a.display_label,
                        "b": m.page_b.display_label,
                        "similarity": round(m.similarity, 3),
                    }
                    for m in matches
                ],
            )
            return matches, only_a, only_b

    def _align_pages(self, page_match: PageMatch) -> PageAlignment:
        page_a, page_b = page_match.page_a, page_match.page_b

        with self.tracer.span(
            "align.page", page_a=page_a.display_label, page_b=page_b.display_label
        ) as span:
            transform = self._register(page_a, page_b)
            region_pairs = _match_regions(page_a, page_b)

            refs_a = _refs(page_a)
            refs_b = _refs(page_b)

            matches, unmatched_a, unmatched_b = match_objects(
                refs_a,
                refs_b,
                weight_text=self.config.weight_text,
                weight_spatial=self.config.weight_spatial,
                weight_type=self.config.weight_type,
                threshold=self.config.match_threshold,
                dx=transform.dx,
                dy=transform.dy,
                block_radius=self.config.block_radius,
                max_candidates=self.config.block_max_candidates,
                common_token_fraction=self.config.block_common_token_fraction,
                max_displacement=self.config.max_match_displacement,
                region_pairs=region_pairs,
            )

            span.set(
                objects_a=len(refs_a),
                objects_b=len(refs_b),
                matched=len(matches),
                unmatched_a=len(unmatched_a),
                unmatched_b=len(unmatched_b),
                registration=transform.describe(),
                regions_matched=len(region_pairs),
                # A low median margin means the sheet is full of near-identical candidates
                # and the pairings are shaky, even where each one individually cleared the
                # threshold. Worth seeing in a trace before trusting the delta.
                median_margin=_median([m.margin for m in matches]),
            )

            return PageAlignment(
                page_a=page_a,
                page_b=page_b,
                similarity=page_match.similarity,
                registration=transform,
                matches=matches,
                unmatched_a=unmatched_a,
                unmatched_b=unmatched_b,
            )

    def _register(self, page_a: Page, page_b: Page) -> Registration:
        raster_a = self.store.get_bytes(page_a.raster_key, ".png") if page_a.raster_key else None
        raster_b = self.store.get_bytes(page_b.raster_key, ".png") if page_b.raster_key else None
        # Scanned pages are stored as .bin by their adapter; native ones as .png. Try both
        # rather than teaching the alignment engine which adapter produced what.
        if raster_a is None and page_a.raster_key:
            raster_a = self.store.get_bytes(page_a.raster_key)
        if raster_b is None and page_b.raster_key:
            raster_b = self.store.get_bytes(page_b.raster_key)
        return registration.estimate(raster_a, raster_b)


# -- regions ----------------------------------------------------------------


def _match_regions(page_a: Page, page_b: Page) -> set[tuple[str, str]]:
    """Pair regions by type and overlap. Evidence for object scoring, not a constraint.

    Greedy rather than global: with a handful of regions per page the optimal assignment and
    the greedy one almost always agree, and the result is only ever a tie-breaker.
    """
    pairs: set[tuple[str, str]] = set()
    taken: set[str] = set()

    for region_a in page_a.regions:
        best: Region | None = None
        best_overlap = 0.0
        for region_b in page_b.regions:
            if region_b.id in taken or region_b.type is not region_a.type:
                continue
            overlap = region_a.bbox.iou(region_b.bbox)
            if overlap > best_overlap:
                best, best_overlap = region_b, overlap
        if best is not None and best_overlap > 0.3:
            pairs.add((region_a.id, best.id))
            taken.add(best.id)

    return pairs


def _refs(page: Page) -> list[ObjectRef]:
    return [
        ObjectRef(page=page, region=region, obj=obj)
        for region in page.regions
        for obj in region.objects
    ]


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    import statistics

    return round(statistics.median(values), 4)
