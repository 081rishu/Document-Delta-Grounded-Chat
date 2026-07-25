"""The delta engine: a correspondence in, typed changes out.

Alignment already did the hard part. What remains is classification -- and it is worth being
precise about how little of this is a diff. Nothing here compares document A to document B.
It compares *paired objects*, which is a different problem with different failure modes.

Classification, in order:

  unmatched in A                                  -> REMOVED
  unmatched in B                                  -> ADDED
  matched, content differs beyond the noise floor -> MODIFIED
  matched, content identical, centre displaced    -> MOVED
  matched, otherwise                              -> UNCHANGED, and not reported

The noise floor is the subtle one, and applying it uniformly would be a bug. It exists to
absorb OCR jitter, but a one-character edit inside a fifty-character sentence scores ~0.98
similarity -- so a flat 0.95 threshold would swallow real changes in prose while doing its
job on scans. It therefore applies only where extraction was inexact. Text from a PDF text
layer is exact by construction, so any difference at all is a change.

Confidence answers "how sure are we this reported change is real", and it is assembled from
things the pipeline actually measured rather than asserted:

  extraction confidence   how much we trust the text (1.0 text layer, lower for OCR)
  match score             how strongly the pair matched
  runner-up margin        whether the match was unambiguous or a coin toss
  near-miss score         for unmatched objects, how close they came to matching

That last one matters most for precision. An object whose best candidate scored 0.54 against
a 0.55 threshold is *probably* a match we missed, not a deletion -- reporting it with the
same confidence as an object that scored 0.05 would be a claim the matcher cannot support.

The LLM is not in this file. Structural classification is deterministic and reproducible;
narration and materiality live in narrate.py and can be switched off entirely. That split is
the answer to "where is the LLM in your delta path": nowhere that changes what is reported,
only in what is said about it.
"""

from __future__ import annotations

from align.engine import Alignment, PageAlignment
from align.matching import ObjectMatch, Unmatched
from align.similarity import text_similarity
from canonical.ids import content_id, normalize_text
from canonical.model import CanonicalDocument, CanonicalObject, ObjectType, Page
from config import Config
from delta.model import Delta, DeltaEntry
from delta.types import ChangeType
from observability.tracing import Tracer
from samples.groundtruth import Granularity


class DeltaEngine:
    def __init__(self, config: Config, tracer: Tracer) -> None:
        self.config = config
        self.tracer = tracer

    def compute(
        self, a: CanonicalDocument, b: CanonicalDocument, alignment: Alignment
    ) -> Delta:
        with self.tracer.span("delta", pid_a=a.pid, pid_b=b.pid) as span:
            entries: list[DeltaEntry] = []

            for page in alignment.pages:
                entries.extend(self._page_entries(page))

            entries.extend(_sheet_entries(alignment))
            entries.sort(key=_sort_key)

            delta = Delta(
                pid_a=a.pid,
                pid_b=b.pid,
                revision_a=a.revision_label,
                revision_b=b.revision_label,
                entries=entries,
                metadata={
                    "source_format_a": a.source_format.value,
                    "source_format_b": b.source_format.value,
                    "pages_a": a.page_count,
                    "pages_b": b.page_count,
                    "objects_a": a.object_count(),
                    "objects_b": b.object_count(),
                    "alignment": alignment.summary(),
                    "narrated": False,
                    "thresholds": {
                        "match": self.config.match_threshold,
                        "move": self.config.move_threshold,
                        "noise_floor": self.config.noise_floor,
                    },
                },
            )

            span.set(
                total=len(entries),
                **{f"count_{k}": v for k, v in delta.counts().items()},
                low_confidence=len(delta.low_confidence()),
            )
            return delta

    # -- one page -----------------------------------------------------------

    def _page_entries(self, page: PageAlignment) -> list[DeltaEntry]:
        entries: list[DeltaEntry] = []

        for match in page.matches:
            entry = self._classify_match(match, page)
            if entry is not None:
                entries.append(entry)

        for unmatched in page.unmatched_a:
            entries.append(self._classify_unmatched(unmatched, page, removed=True))
        for unmatched in page.unmatched_b:
            entries.append(self._classify_unmatched(unmatched, page, removed=False))

        return entries

    def _classify_match(self, match: ObjectMatch, page: PageAlignment) -> DeltaEntry | None:
        a, b = match.a.obj, match.b.obj

        if a.type is ObjectType.GEOMETRY or b.type is ObjectType.GEOMETRY:
            return self._classify_geometry(match, page)

        similarity = text_similarity(a, b)
        identical = normalize_text(a.content) == normalize_text(b.content)

        if not identical and similarity < self._noise_floor_for(a, b):
            return self._entry(
                ChangeType.MODIFIED,
                match,
                page,
                description=f"{_label(a.type)} changed from {a.content!r} to {b.content!r}",
            )

        # Content is the same (or differs only within extraction noise). Position decides --
        # but only where position is actually measurable.
        #
        # Moves are not reported on content recovered by OCR. Word boxes inside a recognised
        # line are apportioned by character count, which is an approximation, so the same
        # word's box shifts between revisions by more than the threshold that defines a
        # move. Measured on the scanned pair: median displacement of accepted "moves" was
        # 12% of the sheet against a 2% threshold. Those were not moves, they were our own
        # positional error. Reporting them would be inventing changes, so identical content
        # on inexact extraction is called unchanged and the limitation is stated instead.
        if min(a.confidence, b.confidence) < self.config.exact_extraction_confidence:
            return None

        displacement = a.bbox.center_distance(_shift(b.bbox, page))
        if displacement > self.config.move_threshold:
            return self._entry(
                ChangeType.MOVED,
                match,
                page,
                description=(
                    f"{_label(a.type)} {a.content!r} moved "
                    f"{displacement * 100:.1f}% of the sheet"
                ),
                extra_evidence={"displacement": round(displacement, 4)},
            )

        return None  # unchanged: not a change, not reported

    def _classify_geometry(self, match: ObjectMatch, page: PageAlignment) -> DeltaEntry | None:
        """Vector content, compared by count with a tolerance.

        Counts live in attributes rather than in content precisely so this comparison can
        have a tolerance. Two revisions differing by a single re-rendered path are not a
        redrawn pipe run, and reporting them as one would be noise dressed as a finding.
        """
        before = int(match.a.obj.attributes.get("vector_count", 0))
        after = int(match.b.obj.attributes.get("vector_count", 0))
        if before == 0 and after == 0:
            return None

        change = abs(after - before) / max(before, after, 1)
        if change <= self.config.geometry_change_tolerance:
            return None

        return self._entry(
            ChangeType.MODIFIED,
            match,
            page,
            description=(
                f"drawing geometry changed: {before} vector paths became {after} "
                f"({change * 100:.1f}% difference)"
            ),
            extra_evidence={"vector_count_a": before, "vector_count_b": after},
        )

    def _classify_unmatched(
        self, unmatched: Unmatched, page: PageAlignment, *, removed: bool
    ) -> DeltaEntry:
        ref = unmatched.ref
        obj = ref.obj
        change = ChangeType.REMOVED if removed else ChangeType.ADDED
        verb = "removed" if removed else "added"

        return DeltaEntry(
            id=content_id("dlt", change.value, ref.page_index, obj.id),
            change_type=change,
            object_type=obj.type,
            granularity=Granularity.OBJECT,
            page_a=ref.page_index if removed else None,
            page_b=None if removed else ref.page_index,
            bbox_a=obj.bbox if removed else None,
            bbox_b=None if removed else obj.bbox,
            region=ref.region.type.value,
            before=obj.content if removed else None,
            after=None if removed else obj.content,
            confidence=self._unmatched_confidence(obj, unmatched.best_score),
            description=f"{_label(obj.type)} {obj.content!r} {verb}",
            evidence={
                "near_miss_score": round(unmatched.best_score, 4),
                "match_threshold": self.config.match_threshold,
                "extraction_confidence": round(obj.confidence, 3),
            },
            object_id_a=obj.id if removed else None,
            object_id_b=None if removed else obj.id,
        )

    # -- entry construction -------------------------------------------------

    def _entry(
        self,
        change: ChangeType,
        match: ObjectMatch,
        page: PageAlignment,
        *,
        description: str,
        extra_evidence: dict[str, object] | None = None,
    ) -> DeltaEntry:
        a, b = match.a.obj, match.b.obj
        return DeltaEntry(
            id=content_id("dlt", change.value, match.a.page_index, a.id, b.id),
            change_type=change,
            object_type=b.type,
            granularity=Granularity.OBJECT,
            page_a=match.a.page_index,
            page_b=match.b.page_index,
            bbox_a=a.bbox,
            bbox_b=b.bbox,
            region=match.b.region.type.value,
            before=a.content,
            after=b.content,
            confidence=self._matched_confidence(match),
            description=description,
            evidence={
                **match.score.describe(),
                "margin": round(match.margin, 4),
                "extraction_confidence": round(min(a.confidence, b.confidence), 3),
                "registration": page.registration.describe(),
                **(extra_evidence or {}),
            },
            object_id_a=a.id,
            object_id_b=b.id,
        )

    # -- confidence ---------------------------------------------------------

    def _matched_confidence(self, match: ObjectMatch) -> float:
        """How sure we are that a change between two paired objects is real.

        Three factors, all measured: how far we trust the extracted text, how strongly the
        pair matched, and whether the pairing was unambiguous. A high-scoring match that
        barely beat its runner-up is a coin toss, and saying so is more useful than a
        confident number.
        """
        extraction = min(match.a.obj.confidence, match.b.obj.confidence)
        strength = 0.5 + 0.5 * match.score.total
        # Margin saturates quickly: beating the alternative by 0.15 is already decisive.
        # The floor is 0.75 rather than something lower because a small margin means the
        # pairing was contested, not that it was wrong -- global assignment still had to
        # prefer it over every alternative. Halving confidence for that pushed genuine
        # moves on a repetitive drawing below the review threshold.
        ambiguity = min(1.0, 0.75 + match.margin * 1.7)
        return round(max(0.0, min(1.0, extraction * strength * ambiguity)), 4)

    def _unmatched_confidence(self, obj: CanonicalObject, best_score: float) -> float:
        """How sure we are that an unmatched object is genuinely an addition or removal.

        The near miss is the signal, but only in one direction, and getting that backwards
        made every true removal on a dense sheet look doubtful.

        A best score *above* the match threshold does not mean we nearly matched it. It means
        its best candidate scored well and was then claimed by an even better match during
        global assignment -- the assignment resolving contention, which is the aligner working
        rather than hesitating. On a P&ID almost every deleted line number has a near-identical
        sibling, so penalising this put all three real removals below the review threshold.

        Genuine doubt is narrower: the best candidate sat just *under* the threshold and no
        one else took it. That is a match we may simply have missed.
        """
        threshold = max(self.config.match_threshold, 1e-6)

        if best_score >= threshold:
            return round(min(1.0, obj.confidence * 0.9), 4)

        shortfall = (threshold - best_score) / threshold
        return round(max(0.0, min(1.0, obj.confidence * (0.35 + 0.65 * shortfall))), 4)

    def _noise_floor_for(self, a: CanonicalObject, b: CanonicalObject) -> float:
        """The similarity above which a difference is treated as extraction noise.

        Exact extraction gets no tolerance at all: if a PDF text layer says the string
        changed, it changed. Only recovered text -- OCR -- earns the benefit of the doubt,
        because there the difference may be the reader rather than the document.
        """
        trust = min(a.confidence, b.confidence)
        if trust >= self.config.exact_extraction_confidence:
            return 1.0  # any difference is real
        return self.config.noise_floor


# -- sheet-level changes ----------------------------------------------------


def _sheet_entries(alignment: Alignment) -> list[DeltaEntry]:
    """Whole sheets present in one revision only.

    Reported once, at page granularity. A sheet carrying 1,400 objects is not 1,400
    additions -- it is one addition, and saying it the other way would bury every other
    change in the report.
    """
    entries: list[DeltaEntry] = []

    for page, removed in [(p, True) for p in alignment.pages_only_in_a] + [
        (p, False) for p in alignment.pages_only_in_b
    ]:
        change = ChangeType.REMOVED if removed else ChangeType.ADDED
        verb = "removed from" if removed else "added to"
        objects = sum(len(region.objects) for region in page.regions)
        entries.append(
            DeltaEntry(
                id=content_id("dlt", change.value, "sheet", page.index),
                change_type=change,
                object_type=ObjectType.TEXT,
                granularity=Granularity.PAGE,
                page_a=page.index if removed else None,
                page_b=None if removed else page.index,
                region="whole sheet",
                before=_sheet_summary(page) if removed else None,
                after=None if removed else _sheet_summary(page),
                # A sheet with no counterpart is about as unambiguous as this pipeline gets:
                # page matching considered every other sheet and found nothing close.
                confidence=0.95,
                description=(
                    f"sheet {page.display_label} {verb} the revision "
                    f"({objects} objects)"
                ),
                evidence={"objects_on_sheet": objects},
            )
        )

    return entries


def _sheet_summary(page: Page, limit: int = 12) -> str:
    """A short readable stand-in for a whole sheet's content."""
    texts = [
        obj.content
        for region in page.regions
        for obj in region.objects
        if obj.type is not ObjectType.GEOMETRY and obj.content.strip()
    ]
    head = ", ".join(texts[:limit])
    return f"{head}..." if len(texts) > limit else head


# -- helpers ----------------------------------------------------------------


def _shift(box, page: PageAlignment):
    """Carry a revision B box into revision A's frame before measuring displacement."""
    from canonical.geometry import BBox

    dx, dy = page.registration.dx, page.registration.dy
    if dx == 0.0 and dy == 0.0:
        return box
    return BBox(
        max(0.0, min(1.0, box.x0 + dx)),
        max(0.0, min(1.0, box.y0 + dy)),
        max(0.0, min(1.0, box.x1 + dx)),
        max(0.0, min(1.0, box.y1 + dy)),
    )


def _label(object_type: ObjectType) -> str:
    return {
        ObjectType.DIMENSION: "dimension",
        ObjectType.NOTE: "note",
        ObjectType.SYMBOL: "tagged item",
        ObjectType.TITLEBLOCK_FIELD: "titleblock field",
        ObjectType.TABLE_CELL: "table cell",
        ObjectType.GEOMETRY: "geometry",
        ObjectType.IMAGE: "image",
        ObjectType.TEXT: "text",
    }[object_type]


def _sort_key(entry: DeltaEntry) -> tuple:
    """Most significant first: sheet-level changes, then by page, then by confidence."""
    page = entry.page_b if entry.page_b is not None else (entry.page_a or 0)
    granularity_rank = {Granularity.PAGE: 0, Granularity.SECTION: 1, Granularity.OBJECT: 2}
    return (granularity_rank[entry.granularity], page, -entry.confidence, entry.id)
