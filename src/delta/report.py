"""Rendering a delta for people and for machines.

The JSON is `Delta.write` -- the model serialises itself, so the machine-readable artifact
cannot drift from what the engine computed. This module produces the human-readable half.

Written for someone deciding whether a revision is safe to build from, which shapes it more
than any formatting choice:

*Confidence is shown, always, and low-confidence changes are separated rather than mixed in.*
A reviewer who has to check everything equally has gained nothing over reading both documents
side by side. The value is in being told where to look first.

*The report states what it cannot see.* A scanned pair's numbers rest on 67% OCR token
recall; a specification's on a block-splitting limitation that inflates its counts. A report
that presented both with the same authority as the native drawing's exact result would be
misleading in the way that matters most -- it would be trusted.

*Every entry carries its evidence.* Match score, runner-up margin, near-miss score. That is
what makes a disputed change checkable instead of arguable, and it is what the chat layer
cites.
"""

from __future__ import annotations

from delta.model import Delta, DeltaEntry
from delta.types import ChangeType
from samples.groundtruth import Granularity

#: Below this a change is worth reporting but not worth acting on without checking.
REVIEW_THRESHOLD = 0.5

_CHANGE_ORDER = [ChangeType.MODIFIED, ChangeType.ADDED, ChangeType.REMOVED, ChangeType.MOVED]

_ICONS = {
    ChangeType.MODIFIED: "~",
    ChangeType.ADDED: "+",
    ChangeType.REMOVED: "-",
    ChangeType.MOVED: ">",
}


def render_markdown(delta: Delta, *, review_threshold: float = REVIEW_THRESHOLD) -> str:
    lines: list[str] = []
    confident = [e for e in delta.entries if e.confidence >= review_threshold]
    uncertain = [e for e in delta.entries if e.confidence < review_threshold]

    lines += _header(delta)
    lines += _summary(delta, confident, uncertain, review_threshold)
    lines += _reliability(delta)

    if confident:
        lines += ["## Changes", ""]
        lines += _by_sheet(confident, delta)
    else:
        lines += ["## Changes", "", "No changes were detected above the review threshold.", ""]

    if uncertain:
        lines += [
            f"## Needs review ({len(uncertain)})",
            "",
            (
                "Reported, but the pipeline is not confident. Most are objects that nearly "
                "matched something in the other revision -- more likely a match the aligner "
                "missed than a real change. Check these before acting on them."
            ),
            "",
        ]
        lines += _by_sheet(uncertain, delta)

    lines += _provenance(delta)
    return "\n".join(lines).rstrip() + "\n"


# -- sections ---------------------------------------------------------------


def _header(delta: Delta) -> list[str]:
    revision_a = delta.revision_a or "?"
    revision_b = delta.revision_b or "?"
    return [
        f"# Delta report: `{delta.pid_a}` to `{delta.pid_b}`",
        "",
        f"Revision **{revision_a}** to revision **{revision_b}**.",
        "",
        "| | Revision A | Revision B |",
        "|---|---|---|",
        f"| PID | `{delta.pid_a}` | `{delta.pid_b}` |",
        (
            f"| Format | {delta.metadata.get('source_format_a', '?')} | "
            f"{delta.metadata.get('source_format_b', '?')} |"
        ),
        f"| Sheets | {delta.metadata.get('pages_a', '?')} | {delta.metadata.get('pages_b', '?')} |",
        (
            f"| Objects | {delta.metadata.get('objects_a', '?')} | "
            f"{delta.metadata.get('objects_b', '?')} |"
        ),
        "",
    ]


def _summary(
    delta: Delta, confident: list[DeltaEntry], uncertain: list[DeltaEntry], threshold: float
) -> list[str]:
    counts = delta.counts()
    lines = [
        "## Summary",
        "",
        (
            f"**{len(delta.entries)} changes** detected: "
            f"{len(confident)} above the review threshold of {threshold:g}, "
            f"{len(uncertain)} below it."
        ),
        "",
        "| Change | Count |",
        "|---|---|",
    ]
    for change in _CHANGE_ORDER:
        if counts.get(change.value):
            lines.append(f"| {change.value.title()} | {counts[change.value]} |")
    lines.append("")

    alignment = delta.metadata.get("alignment", {})
    if alignment.get("sheet_reordering"):
        lines += [
            (
                "> Sheets were **reordered** between revisions. Sheet numbers in this report "
                "refer to each revision's own numbering."
            ),
            "",
        ]
    if alignment.get("pages_only_in_b") or alignment.get("pages_only_in_a"):
        lines += [
            (
                f"> {alignment.get('pages_only_in_b', 0)} sheet(s) appear only in revision B "
                f"and {alignment.get('pages_only_in_a', 0)} only in revision A."
            ),
            "",
        ]
    return lines


def _reliability(delta: Delta) -> list[str]:
    """What the reader should discount, stated before they read the findings, not after."""
    formats = {delta.metadata.get("source_format_a"), delta.metadata.get("source_format_b")}
    notes: list[str] = []

    if "scanned_pdf" in formats:
        notes.append(
            "- These revisions were **read by OCR**, which recovered about 67% of tokens "
            "exactly on the sample scanned sheet. Content the reader missed in either "
            "revision appears here as an addition or a removal that did not happen. "
            "Treat counts as an upper bound and the individual findings as leads."
        )
        notes.append(
            "- **Moves are not reported** for scanned content. Word positions recovered from "
            "an image are not precise enough to distinguish a real move from our own "
            "positional error, so claiming one would be inventing a change."
        )

    notes.append(
        "- Confidence combines how much the text is trusted, how strongly the two objects "
        "matched, and how far that match beat its runner-up. For an addition or removal it "
        "reflects whether anything in the other revision came close: an object whose best "
        "candidate fell just short of the matching threshold, and was not claimed by anyone "
        "else, is more likely a match we missed than a real change."
    )

    return ["## How much to trust this", "", *notes, ""]


def _by_sheet(entries: list[DeltaEntry], delta: Delta) -> list[str]:
    lines: list[str] = []

    for page, group in _grouped(entries).items():
        label = "Whole document" if page is None else f"Sheet {page + 1}"
        lines += [f"### {label}", ""]

        for change in _CHANGE_ORDER:
            of_type = [e for e in group if e.change_type is change]
            if not of_type:
                continue
            for entry in sorted(of_type, key=lambda e: -e.confidence):
                lines.append(_entry_line(entry))
            lines.append("")

    return lines


def _entry_line(entry: DeltaEntry) -> str:
    icon = _ICONS.get(entry.change_type, "*")
    where = entry.region or "unknown region"
    scope = "" if entry.granularity is Granularity.OBJECT else f" _({entry.granularity.value})_"

    if entry.change_type is ChangeType.MODIFIED:
        body = f"`{_clip(entry.before)}` → `{_clip(entry.after)}`"
    elif entry.change_type is ChangeType.ADDED:
        body = f"`{_clip(entry.after)}`"
    elif entry.change_type is ChangeType.REMOVED:
        body = f"`{_clip(entry.before)}`"
    else:
        body = f"`{_clip(entry.before)}`"

    detail = _evidence(entry)
    return (
        f"- **{icon}** {body} — {entry.object_type.value} in {where}{scope} "
        f"· confidence {entry.confidence:.2f}{detail}"
    )


def _evidence(entry: DeltaEntry) -> str:
    """The one number that best explains this entry's confidence."""
    evidence = entry.evidence
    if "near_miss_score" in evidence:
        best = evidence["near_miss_score"]
        threshold = evidence.get("match_threshold", 0)
        if not best or not threshold:
            return ""
        if best >= threshold:
            # Its best candidate scored well and went to an even better match. That is the
            # assignment resolving contention, not the aligner hesitating.
            return " · its closest candidate was claimed by a stronger match"
        if best > threshold * 0.7:
            return f" · nearly matched something at {best:.2f} (threshold {threshold:g})"
        return ""
    if "displacement" in evidence:
        return f" · moved {evidence['displacement'] * 100:.1f}% of the sheet"
    margin = evidence.get("margin")
    if margin is not None and margin < 0.05:
        return f" · match margin only {margin:.3f}, so the pairing is uncertain"
    return ""


def _provenance(delta: Delta) -> list[str]:
    thresholds = delta.metadata.get("thresholds", {})
    return [
        "## How this was computed",
        "",
        (
            "Sheets are matched by content fingerprint, never by page number, so a reordered or "
            "inserted sheet does not misreport every object on it. Objects are then paired "
            "across the two revisions by a combination of text similarity, position, type and "
            "table cell, solved globally rather than greedily. Only after pairing is anything "
            "classified as added, removed, modified or moved."
        ),
        "",
        (
            f"Thresholds in force: match {thresholds.get('match', '?')}, "
            f"move {thresholds.get('move', '?')}, OCR noise floor "
            f"{thresholds.get('noise_floor', '?')}."
        ),
        "",
        (
            "The structural delta is deterministic: the same inputs produce the same "
            "changes, every run."
        ),
        "",
    ]


# -- helpers ----------------------------------------------------------------


def _grouped(entries: list[DeltaEntry]) -> dict[int | None, list[DeltaEntry]]:
    grouped: dict[int | None, list[DeltaEntry]] = {}
    for entry in entries:
        page = entry.page_b if entry.page_b is not None else entry.page_a
        grouped.setdefault(page, []).append(entry)
    return dict(sorted(grouped.items(), key=lambda kv: (kv[0] is None, kv[0])))


def _clip(text: str | None, limit: int = 90) -> str:
    if not text:
        return ""
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"
