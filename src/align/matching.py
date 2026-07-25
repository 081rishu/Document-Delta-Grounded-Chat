"""Stage 2: correspondence. Which sheet is which sheet, and which object is which object.

Two levels, and the relationship between them is a deliberate choice.

*Pages are matched first, and hard.* Sheets get inserted, deleted and reordered between
revisions, and a delta engine that assumes sheet i maps to sheet i is wrong in a way that
produces a confident, entirely fictional answer -- every object on the sheet reported as
removed and every object on its replacement reported as added. Matching is by content
fingerprint, so reordering is handled by construction.

*Objects are matched page-wide, with region agreement as a signal rather than a gate.* The
architecture describes hierarchical alignment -- page, then region, then object -- and the
bounding argument is sound. But regions come from a heuristic, and if object matching
*depended* on region matching, a single segmentation disagreement between revisions would
strand every object in that region and report it as an add plus a remove. So the hierarchy
is kept as scoring evidence and dropped as a precondition. Blocking, not region membership,
is what keeps the problem tractable.

Assignment is global (Hungarian), not greedy. On a sheet where "26" appears eighty times,
greedy nearest-match cascades: one wrong pairing displaces the next, and the error walks
across the sheet. Solving the whole page at once costs more and is right more often.

Every match carries its runner-up margin. A pairing that beat its alternative by 0.4 is
worth more than one that beat it by 0.01, and the delta engine turns that into confidence
rather than reporting both as equally certain.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from align.similarity import Score, score
from canonical.ids import normalize_text
from canonical.model import CanonicalDocument, CanonicalObject, Page, Region


@dataclass(frozen=True)
class ObjectRef:
    """An object together with where it lives, so a change can be located."""

    page: Page
    region: Region
    obj: CanonicalObject

    @property
    def page_index(self) -> int:
        return self.page.index


@dataclass
class ObjectMatch:
    a: ObjectRef
    b: ObjectRef
    score: Score
    #: How far this pairing beat the next-best alternative for the same object in A.
    #: A large margin means an unambiguous match; a small one means a coin toss.
    margin: float

    def describe(self) -> dict[str, object]:
        return {
            "a": self.a.obj.id,
            "b": self.b.obj.id,
            "margin": round(self.margin, 4),
            **self.score.describe(),
        }


@dataclass
class Unmatched:
    """An object with no partner, and how close it came to having one.

    The near-miss score is what separates "this was certainly deleted" from "this almost
    matched and we may have just missed it". Without it every unmatched object would be
    reported as an addition or removal with the same confidence, which is a claim the
    matcher cannot actually support.
    """

    ref: ObjectRef
    best_score: float  # the highest score it achieved against any candidate, below threshold


@dataclass
class PageMatch:
    page_a: Page
    page_b: Page
    similarity: float


def match_pages(
    a: CanonicalDocument, b: CanonicalDocument, threshold: float
) -> tuple[list[PageMatch], list[Page], list[Page]]:
    """Pair up sheets by content, never by position."""
    if not a.pages or not b.pages:
        return [], list(a.pages), list(b.pages)

    fingerprints_a = [_fingerprint(page) for page in a.pages]
    fingerprints_b = [_fingerprint(page) for page in b.pages]

    matrix = np.zeros((len(a.pages), len(b.pages)), dtype=np.float64)
    for i, fa in enumerate(fingerprints_a):
        for j, fb in enumerate(fingerprints_b):
            matrix[i, j] = _weighted_jaccard(fa, fb)

    rows, cols = linear_sum_assignment(matrix, maximize=True)

    matches: list[PageMatch] = []
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    for i, j in zip(rows, cols, strict=True):
        if matrix[i, j] < threshold:
            continue
        matches.append(PageMatch(a.pages[i], b.pages[j], float(matrix[i, j])))
        matched_a.add(i)
        matched_b.add(j)

    return (
        matches,
        [page for i, page in enumerate(a.pages) if i not in matched_a],
        [page for j, page in enumerate(b.pages) if j not in matched_b],
    )


def _fingerprint(page: Page) -> Counter[str]:
    """Bag of normalized tokens. Content identifies a sheet; its position does not."""
    tokens: Counter[str] = Counter()
    for region in page.regions:
        for obj in region.objects:
            tokens.update(normalize_text(obj.content).split())
    return tokens


def _weighted_jaccard(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    intersection = sum(min(a[k], b[k]) for k in keys)
    union = sum(max(a[k], b[k]) for k in keys)
    return intersection / union if union else 0.0


# -- objects ----------------------------------------------------------------


def match_objects(
    refs_a: list[ObjectRef],
    refs_b: list[ObjectRef],
    *,
    weight_text: float,
    weight_spatial: float,
    weight_type: float,
    threshold: float,
    dx: float = 0.0,
    dy: float = 0.0,
    block_radius: float = 0.08,
    max_candidates: int = 60,
    common_token_fraction: float = 0.05,
    max_displacement: float | None = None,
    region_pairs: set[tuple[str, str]] | None = None,
) -> tuple[list[ObjectMatch], list[Unmatched], list[Unmatched]]:
    """Pair objects between two sheets, globally and with a runner-up margin."""
    if not refs_a or not refs_b:
        return (
            [],
            [Unmatched(ref, 0.0) for ref in refs_a],
            [Unmatched(ref, 0.0) for ref in refs_b],
        )

    candidates = _candidates(
        refs_a, refs_b, block_radius, max_candidates, common_token_fraction
    )

    matrix = np.zeros((len(refs_a), len(refs_b)), dtype=np.float64)
    scores: dict[tuple[int, int], Score] = {}

    for i, indices in candidates.items():
        for j in indices:
            same_region = bool(
                region_pairs and (refs_a[i].region.id, refs_b[j].region.id) in region_pairs
            )
            result = score(
                refs_a[i].obj,
                refs_b[j].obj,
                weight_text=weight_text,
                weight_spatial=weight_spatial,
                weight_type=weight_type,
                dx=dx,
                dy=dy,
                same_region=same_region,
                max_displacement=max_displacement,
            )
            matrix[i, j] = result.total
            scores[(i, j)] = result

    rows, cols = linear_sum_assignment(matrix, maximize=True)

    matches: list[ObjectMatch] = []
    matched_a: set[int] = set()
    matched_b: set[int] = set()

    for i, j in zip(rows, cols, strict=True):
        if matrix[i, j] < threshold:
            continue
        matches.append(
            ObjectMatch(
                a=refs_a[i],
                b=refs_b[j],
                score=scores[(i, j)],
                margin=_margin(matrix, i, j),
            )
        )
        matched_a.add(i)
        matched_b.add(j)

    return (
        matches,
        [
            Unmatched(ref, float(matrix[i].max()) if matrix.shape[1] else 0.0)
            for i, ref in enumerate(refs_a)
            if i not in matched_a
        ],
        [
            Unmatched(ref, float(matrix[:, j].max()) if matrix.shape[0] else 0.0)
            for j, ref in enumerate(refs_b)
            if j not in matched_b
        ],
    )


def _margin(matrix: np.ndarray, i: int, j: int) -> float:
    """How much better this pairing was than the next-best for the same object in A."""
    row = matrix[i]
    best = row[j]
    if row.size < 2:
        return float(best)
    runner_up = float(np.max(np.delete(row, j)))
    return float(best - runner_up)


def _candidates(
    refs_a: list[ObjectRef],
    refs_b: list[ObjectRef],
    radius: float,
    max_candidates: int,
    common_token_fraction: float,
) -> dict[int, set[int]]:
    """Plausible partners for each object in A.

    Two ways in, because either alone loses real matches. Shared tokens catch an object that
    moved across the sheet but still reads the same; spatial proximity catches one that was
    rewritten in place and now shares no tokens at all. A modification that both moved *and*
    rewrote is beyond blocking, and beyond alignment generally -- that is a documented limit,
    not a bug.
    """
    token_index: dict[str, list[int]] = defaultdict(list)
    for j, ref in enumerate(refs_b):
        for token in set(normalize_text(ref.obj.content).split()):
            token_index[token].append(j)

    # Tokens on more than a few percent of the sheet narrow nothing down and would make
    # blocking quadratic again.
    common_cutoff = max(2, int(len(refs_b) * common_token_fraction))
    grid = _spatial_grid(refs_b, radius)

    candidates: dict[int, set[int]] = {}
    for i, ref in enumerate(refs_a):
        tokens = set(normalize_text(ref.obj.content).split())
        by_token: Counter[int] = Counter()
        for token in tokens:
            postings = token_index.get(token, ())
            if len(postings) > common_cutoff:
                continue
            by_token.update(postings)

        nearby = _grid_lookup(grid, ref.obj.bbox.center, radius)

        # Token matches first, ranked by how many rare tokens they share; then neighbours.
        ranked = [j for j, _ in by_token.most_common(max_candidates)]
        chosen = set(ranked)
        for j in nearby:
            if len(chosen) >= max_candidates:
                break
            chosen.add(j)

        if chosen:
            candidates[i] = chosen

    return candidates


def _spatial_grid(refs: list[ObjectRef], cell: float) -> dict[tuple[int, int], list[int]]:
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    size = max(cell, 1e-6)
    for j, ref in enumerate(refs):
        cx, cy = ref.obj.bbox.center
        grid[(int(cx / size), int(cy / size))].append(j)
    return grid


def _grid_lookup(
    grid: dict[tuple[int, int], list[int]], centre: tuple[float, float], cell: float
) -> list[int]:
    size = max(cell, 1e-6)
    gx, gy = int(centre[0] / size), int(centre[1] / size)
    found: list[int] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            found.extend(grid.get((gx + dx, gy + dy), ()))
    return found
