"""Ground truth for a genuine revision pair.

The scripted pairs give exact object-level labels but are synthetic. This module handles the
opposite trade: real revision history, labelled by hand at the granularity the change
actually happened.

Why not object-level here. When a page of legal boilerplate is replaced wholesale, the
object-level delta is hundreds of additions and removals. Enumerating them by hand would
take hours and *any one missed* would be scored as a false positive against an engine that
correctly found it. A page-level label is a weaker claim, so it is recorded as one -- see
`Granularity`.

Hand-written labels rot silently when the underlying files change. So every label is paired
with a structural claim (this page is identical, that page differs, this page exists only in
B) which is verified against the actual documents at build time. If ROHM reissues the
datasheet under the same filename, generation fails loudly instead of scoring against
labels that no longer describe reality.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import fitz

from canonical.ids import content_id
from canonical.model import ObjectType
from delta.types import ChangeType
from samples.groundtruth import Granularity, GroundTruthChange, GroundTruthPair


class ClaimViolation(RuntimeError):
    """A hand-written label's structural claim does not hold against the actual documents."""


@dataclass(frozen=True)
class PageLabel:
    """One hand-written label, with the structural claim it depends on."""

    change_type: ChangeType
    description: str
    page_a: int | None = None
    page_b: int | None = None
    granularity: Granularity = Granularity.PAGE


def page_hashes(path: Path, dpi: int = 72) -> list[str]:
    """Render each page and hash the pixels.

    Rendered rather than text-compared: two pages can carry identical text while differing
    visually (a redrawn figure, a moved logo), and an "unchanged" label that only checked
    text would quietly excuse the engine from noticing.
    """
    hashes: list[str] = []
    with fitz.open(str(path)) as doc:
        for page in doc:
            pixmap = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
            hashes.append(hashlib.sha256(pixmap.samples).hexdigest())
    return hashes


def build_real_pair(
    rev_a_path: Path,
    rev_b_path: Path,
    *,
    pair_id: str,
    pid_a: str,
    pid_b: str,
    labels: list[PageLabel],
    title: str,
    provenance: str,
) -> GroundTruthPair:
    """Assemble ground truth from hand-written labels, verifying each one's claim."""
    hashes_a = page_hashes(rev_a_path)
    hashes_b = page_hashes(rev_b_path)

    changes: list[GroundTruthChange] = []
    probes: list[GroundTruthChange] = []

    for label in labels:
        _verify(label, hashes_a, hashes_b)
        change = GroundTruthChange(
            gt_id=content_id(
                "gt", pair_id, label.change_type.value, str(label.page_a), str(label.page_b)
            ),
            change_type=label.change_type,
            object_type=ObjectType.TEXT,
            granularity=label.granularity,
            page_a=label.page_a,
            page_b=label.page_b,
            description=label.description,
            edit_op="hand_labelled",
        )
        (probes if label.change_type is ChangeType.UNCHANGED else changes).append(change)

    return GroundTruthPair(
        pair_id=pair_id,
        pid_a=pid_a,
        pid_b=pid_b,
        source_format="native_pdf",
        changes=changes,
        unchanged_probes=probes,
        provenance={
            "title": title,
            "source": provenance,
            "method": (
                "Genuine revision pair. Labels are hand-written at page and section "
                "granularity, because the changes are structural (a notice page replaced, "
                "two appended) and object-level labelling would mean hundreds of entries "
                "with no way to guarantee completeness."
            ),
            "verification": (
                "Every label carries a structural claim -- pages identical, differing, or "
                "present in one revision only -- checked against rendered page hashes at "
                "build time. Stale labels fail the build rather than the scorecard."
            ),
            "caveat": (
                "Labels are weaker than the scripted pairs': they assert that a change "
                "exists on a page, not which objects changed. The eval harness scores them "
                "at the granularity claimed and reports them separately."
            ),
            "pages_revision_a": len(hashes_a),
            "pages_revision_b": len(hashes_b),
        },
    )


def _verify(label: PageLabel, hashes_a: list[str], hashes_b: list[str]) -> None:
    """Check the structural claim behind one label."""
    a, b = label.page_a, label.page_b

    if label.change_type is ChangeType.UNCHANGED:
        _require_page(a, hashes_a, "A", label)
        _require_page(b, hashes_b, "B", label)
        if hashes_a[a] != hashes_b[b]:  # type: ignore[index]
            raise ClaimViolation(
                f"label claims A p{a} and B p{b} are identical, but they render differently "
                f"-- {label.description!r}"
            )
        return

    if label.change_type is ChangeType.MODIFIED:
        _require_page(a, hashes_a, "A", label)
        _require_page(b, hashes_b, "B", label)
        if hashes_a[a] == hashes_b[b]:  # type: ignore[index]
            raise ClaimViolation(
                f"label claims A p{a} and B p{b} differ, but they render identically "
                f"-- {label.description!r}"
            )
        return

    if label.change_type is ChangeType.ADDED:
        if a is not None:
            raise ClaimViolation(f"an added page cannot have a revision A page: {label}")
        _require_page(b, hashes_b, "B", label)
        return

    if label.change_type is ChangeType.REMOVED:
        if b is not None:
            raise ClaimViolation(f"a removed page cannot have a revision B page: {label}")
        _require_page(a, hashes_a, "A", label)
        return

    raise ClaimViolation(f"unsupported change type for a page label: {label.change_type}")


def _require_page(index: int | None, hashes: list[str], side: str, label: PageLabel) -> None:
    if index is None:
        raise ClaimViolation(f"label needs a revision {side} page: {label}")
    if not 0 <= index < len(hashes):
        raise ClaimViolation(
            f"label references revision {side} page {index}, but that revision has "
            f"{len(hashes)} pages -- {label.description!r}"
        )


def rohm_labels(pages_a: int, pages_b: int) -> list[PageLabel]:
    """Hand-written labels for the ROHM BH1730FVC datasheet revision pair.

    What actually changed: the back-matter legal notices were replaced and expanded. The
    2012 single-page notice became a 2014 three-page set. Pages 0-19 -- the entire technical
    content -- are untouched.

    That profile makes this the most valuable pair in the set for *precision*: twenty pages
    of real, dense, unmodified content where any reported change is a false positive. The
    scripted pairs cannot test that, because their probes are individual words.

    Judgement call recorded for the follow-up: page 20 is labelled MODIFIED rather than
    REMOVED-plus-ADDED. Both revisions carry a notice page at that position and the content
    was replaced, which reads as a modification. An engine that instead reports a removal
    and an addition there is arguably also right -- so the eval scores this label at section
    granularity, where either reading counts as detecting the change.
    """
    if (pages_a, pages_b) != (21, 23):
        raise ClaimViolation(
            f"ROHM labels were written against a 21-page revision A and a 23-page "
            f"revision B; got {pages_a} and {pages_b}. The documents have changed and the "
            f"labels must be revisited."
        )

    labels = [
        PageLabel(
            change_type=ChangeType.UNCHANGED,
            page_a=i,
            page_b=i,
            description=f"page {i + 1} of the technical content is unchanged between revisions",
        )
        for i in range(20)
    ]

    labels.append(
        PageLabel(
            change_type=ChangeType.MODIFIED,
            page_a=20,
            page_b=20,
            granularity=Granularity.SECTION,
            description=(
                "notice page replaced: the 2012 'R1120A' notice giving copying restrictions "
                "and a support URL was superseded by the 2014 'Notice - GE' Rev.002, adding "
                "precautions on use in high-reliability applications"
            ),
        )
    )
    labels.append(
        PageLabel(
            change_type=ChangeType.ADDED,
            page_b=21,
            description=(
                "new page: 'Notice - GE' Rev.002, precautions regarding application "
                "examples and external circuits"
            ),
        )
    )
    labels.append(
        PageLabel(
            change_type=ChangeType.ADDED,
            page_b=22,
            description="new page: 'Notice - WE' Rev.001, general precautions",
        )
    )
    return labels
