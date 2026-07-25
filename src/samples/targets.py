"""Finding things in a document that a real revision would plausibly change.

Edits are only useful as ground truth if they look like edits an engineer would actually
make. Randomly corrupting words would produce a delta the system could detect while telling
us nothing about whether it detects *revisions*. So targets are found by domain pattern:
setpoints, instrument tags, line numbers, note references, pipe sizes -- the things that
actually move between Rev A and Rev B on a P&ID, plus clause numbers and quantities for
specification documents.

Selection is deterministic: candidates are sorted by document position and drawn with a
seeded RNG, so regenerating the sample set produces byte-identical documents and identical
ground truth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from canonical.model import ObjectType


class TargetKind(str, Enum):
    """What kind of domain object a piece of text is. Drives how it gets mutated."""

    SETPOINT = "setpoint"  # 108.5, 1.2 -- a numeric value with engineering meaning
    INSTRUMENT_TAG = "instrument_tag"  # 26-PIT-9087, 27-PY-0001BB
    LINE_NUMBER = "line_number"  # 3"-DO-56-9002-AC21-00
    PIPE_SIZE = "pipe_size"  # 3", 3/4", 12mm
    NOTE_REF = "note_ref"  # the number in "NOTE 19"
    DOC_REF = "doc_ref"  # 26-000001-001
    SPEC_CODE = "spec_code"  # ASME B16.5, API 610
    QUANTITY = "quantity"  # a bare number in a spec document


#: Mapping to the canonical object vocabulary. Ground truth records this, but the eval
#: harness scores type agreement *separately* from detection -- otherwise a debatable label
#: would count as a missed change, and we would be grading taxonomy rather than the delta.
KIND_TO_OBJECT_TYPE: dict[TargetKind, ObjectType] = {
    TargetKind.SETPOINT: ObjectType.DIMENSION,
    TargetKind.INSTRUMENT_TAG: ObjectType.SYMBOL,
    TargetKind.LINE_NUMBER: ObjectType.TEXT,
    TargetKind.PIPE_SIZE: ObjectType.DIMENSION,
    TargetKind.NOTE_REF: ObjectType.NOTE,
    TargetKind.DOC_REF: ObjectType.TEXT,
    TargetKind.SPEC_CODE: ObjectType.TEXT,
    TargetKind.QUANTITY: ObjectType.DIMENSION,
}


# Patterns are anchored: a word either is one of these things or it is not. Ordered by
# specificity -- the first match wins, so a line number is not mistaken for a doc ref.
_PATTERNS: list[tuple[TargetKind, re.Pattern[str]]] = [
    # 3"-DO-56-9002-AC21-00 | 8"-PV-26-9007-FC11S-08 | 12mm-PV-26-9116-FD70X-00
    (
        TargetKind.LINE_NUMBER,
        re.compile(r'^\d+(?:/\d+)?(?:"|mm)-[A-Z]{1,3}-\d+-\d+-[A-Z0-9]+-\d+$'),
    ),
    # 26-PIT-9087 | 27-PY-0001BB | 26-FV-9038
    (TargetKind.INSTRUMENT_TAG, re.compile(r"^\d{2}-[A-Z]{2,5}-\d{3,5}[A-Z]{0,2}$")),
    # 26-000001-001 | 56-900001-006
    (TargetKind.DOC_REF, re.compile(r"^\d{2}-\d{6}-\d{3}$")),
    # 3/4"CBFC21JX -- size plus piping spec code
    (TargetKind.SPEC_CODE, re.compile(r'^\d+(?:/\d+)?"[A-Z0-9]{6,}$')),
    # 3" | 3/4" | 12mm
    (TargetKind.PIPE_SIZE, re.compile(r'^\d+(?:/\d+)?(?:"|mm)$')),
    # 108.5 | 1.2 | 0.7 -- a decimal carries engineering meaning; bare integers usually do
    # not (they are grid labels, sheet numbers, revision counters).
    (TargetKind.SETPOINT, re.compile(r"^\d{1,4}\.\d{1,2}$")),
]

#: Words that mark the *next* numeric word as a note reference.
_NOTE_MARKERS = {"note", "notes"}

#: Never edit these -- they are structural furniture, and changing them would produce a
#: "change" that is really a broken document.
_BLOCKLIST = {"rev", "sheet", "drawing", "scale", "date", "of", "no", "dwg"}


#: Words closer than this (points) to a target are at risk from its redaction rectangle.
#: Redaction removes every glyph intersecting the rect, so an edit next to a neighbour can
#: silently delete the neighbour -- an unlabelled change the engine would correctly report
#: and the scorecard would wrongly count against it.
ISOLATION_MARGIN_PT = 1.5


@dataclass
class EditTarget:
    """A word we could plausibly change, with everything needed to rewrite it in place."""

    page_index: int
    text: str
    kind: TargetKind
    rect: tuple[float, float, float, float]  # PDF points, top-left origin (PyMuPDF)
    font_size: float
    font_name: str

    @property
    def object_type(self) -> ObjectType:
        return KIND_TO_OBJECT_TYPE[self.kind]

    def describe(self) -> dict[str, Any]:
        return {
            "page": self.page_index,
            "text": self.text,
            "kind": self.kind.value,
            "rect": [round(v, 2) for v in self.rect],
        }


def classify_word(word: str, previous_word: str | None = None) -> TargetKind | None:
    """Return the domain kind of a word, or None if it is not a sensible edit target."""
    cleaned = word.strip()
    if not cleaned or cleaned.lower() in _BLOCKLIST:
        return None

    # "NOTE 19" -- the number is the reference, and it only means that in context.
    follows_note_marker = (
        previous_word is not None
        and previous_word.strip().lower().rstrip(":") in _NOTE_MARKERS
    )
    if follows_note_marker and re.fullmatch(r"\d{1,3}", cleaned):
        return TargetKind.NOTE_REF

    for kind, pattern in _PATTERNS:
        if pattern.fullmatch(cleaned):
            return kind
    return None


def find_targets(doc: Any, *, spec_mode: bool = False) -> list[EditTarget]:
    """Scan a PyMuPDF document for editable targets, in stable document order.

    `spec_mode` widens the net for prose documents, where the interesting values are bare
    quantities rather than tags. Drawing documents keep the narrow patterns, because a bare
    integer on a P&ID is almost always a grid label.

    Two filters exist to stop the generator manufacturing changes it does not label:

    *Horizontal text only.* P&IDs set a lot of text vertically along pipe runs. Replacement
    text is drawn horizontally, so editing a rotated word both looks obviously forged and
    lands in the wrong place. Vertical text still takes part in the document as unchanged
    content; it is simply never chosen as an edit target.

    *Isolated words only.* A redaction rectangle erases every glyph it touches, so editing a
    word with a close neighbour can delete the neighbour too.
    """
    targets: list[EditTarget] = []

    for page_index, page in enumerate(doc):
        words = page.get_text("words")  # (x0, y0, x1, y1, text, block, line, word_no)
        # Reading order, so target selection is independent of extraction order.
        words = sorted(words, key=lambda w: (w[5], w[6], w[7]))
        spans = _spans(page)
        rects = [(w[0], w[1], w[2], w[3]) for w in words]

        for i, word in enumerate(words):
            text = word[4]
            previous = words[i - 1][4] if i else None
            kind = classify_word(text, previous)

            if kind is None and spec_mode and re.fullmatch(r"\d{1,4}(?:\.\d{1,2})?", text.strip()):
                kind = TargetKind.QUANTITY
            if kind is None:
                continue

            rect = rects[i]
            font_size, font_name, horizontal = _typography(rect, spans)
            if not horizontal:
                continue
            # Text below ~3pt cannot be redacted and reinserted legibly, and text above
            # ~40pt is a title we should not be vandalising.
            if not 3.0 <= font_size <= 40.0:
                continue
            if not _is_isolated(i, rect, rects):
                continue

            targets.append(
                EditTarget(
                    page_index=page_index,
                    text=text,
                    kind=kind,
                    rect=rect,
                    font_size=font_size,
                    font_name=font_name,
                )
            )

    return targets


def _is_isolated(
    index: int,
    rect: tuple[float, float, float, float],
    rects: list[tuple[float, float, float, float]],
    margin: float = ISOLATION_MARGIN_PT,
) -> bool:
    """True if no other word sits within `margin` of this one."""
    x0, y0, x1, y1 = rect[0] - margin, rect[1] - margin, rect[2] + margin, rect[3] + margin
    for j, other in enumerate(rects):
        if j == index:
            continue
        if other[0] < x1 and other[2] > x0 and other[1] < y1 and other[3] > y0:
            return False
    return True


def _spans(page: Any) -> list[tuple[tuple[float, float, float, float], float, str, bool]]:
    """Span bboxes with font size, font name, and whether the line runs horizontally.

    `dir` on a line is the writing direction as (cos, sin); (1, 0) is left-to-right.
    """
    out = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            direction = line.get("dir", (1.0, 0.0))
            horizontal = abs(direction[0] - 1.0) < 1e-3 and abs(direction[1]) < 1e-3
            for span in line.get("spans", []):
                out.append((tuple(span["bbox"]), span["size"], span["font"], horizontal))
    return out


def _typography(
    rect: tuple[float, float, float, float],
    spans: list[tuple[tuple[float, float, float, float], float, str, bool]],
) -> tuple[float, str, bool]:
    """Font size, font name, and horizontality of the span containing this word.

    Word-level extraction does not carry typography, so we recover it by finding the span
    the word sits inside. Needed because a replacement drawn at the wrong size looks
    obviously forged and, worse, changes the bbox enough to confuse spatial matching.
    """
    cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    for bbox, size, name, horizontal in spans:
        if bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]:
            return size, name, horizontal
    # No enclosing span found. Fall back to the word's own height and refuse to treat it as
    # horizontal -- unknown orientation is not worth the risk of a forged-looking edit.
    return max(rect[3] - rect[1], 1.0), "helv", False
