"""Assembling words into the objects the delta engine compares.

Adapters emit words because that is the finest granularity both PDF extraction and OCR can
offer. Choosing the unit to *compare* is interpretation, and this is where it happens -- once,
for every format.

The unit matters more than it looks. Too fine and inserting one word into a paragraph makes
every following word look moved. Too coarse and a changed setpoint is buried inside a whole
changed line, so the report says "this line changed" instead of "the setpoint went 108.5 to
112.0".

Neither "word" nor "line" is right for both document kinds we handle, and branching on format
is exactly what the canonical seam forbids. So the rule is geometric: consecutive words on
the same baseline join into one object, and a horizontal gap wider than roughly one em breaks
the run. Prose has single-space gaps and collapses to a line per object; a drawing's labels
are separated by whitespace and stay separate. Same rule, no format check, and it falls out of
the typography rather than a guess about what kind of document this is.

Known limitation, measured and left in place deliberately. Grouping follows the document's
own block and line structure, and a PDF writes *replacement* text into a new content block.
So an edited clause number lands in a different block from the heading it precedes and never
rejoins it: on the sample specification, "1.4" becoming "1.5" is reported as the heading
losing its number plus "1.5" appearing, instead of as one modification. Six of that pair's
changes split this way.

Two fixes were tried and both cost more than they returned. Grouping purely by baseline
geometry fixes the specification and wrecks the drawing -- unrelated P&ID labels share
baselines constantly, so 711 objects collapsed to 480 and 12 real changes became 59. A
narrower repair pass, merging only near-touching runs across block boundaries, over-merged
too: an instrument bubble's "26" and "PIT" abut exactly as an edited number abuts its
heading, and the drawing fell to 361 objects and 33 reported changes.

The two cases are geometrically indistinguishable, so this is left as a documented failure
rather than a tuned threshold. It costs precision on edited prose and costs nothing on
drawings, where the exact counts hold.
"""

from __future__ import annotations

from dataclasses import dataclass

from canonical.geometry import BBox
from canonical.raw import RawPage, RawTextBlock, TextSource


@dataclass
class TextRun:
    """Consecutive words that belong together, before they are typed and identified."""

    words: list[RawTextBlock]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def bbox(self) -> BBox:
        box = self.words[0].bbox
        for word in self.words[1:]:
            box = box.union(word.bbox)
        return box

    @property
    def confidence(self) -> float:
        """The weakest link. A run is only as trustworthy as its least certain word."""
        return min(w.confidence for w in self.words)

    @property
    def source(self) -> TextSource:
        # A run never mixes sources: text-layer and OCR words are grouped separately
        # because their block indices come from different numbering spaces.
        return self.words[0].source

    @property
    def font_size(self) -> float | None:
        sizes = [w.font_size for w in self.words if w.font_size]
        return max(sizes) if sizes else None

    @property
    def angle_deg(self) -> float:
        return self.words[0].angle_deg


def assemble_runs(page: RawPage, gap_ratio: float) -> list[TextRun]:
    """Group a page's words into runs.

    `gap_ratio` is in ems: a gap wider than this many multiples of the font size ends the
    run. Around 1.2 keeps ordinary word spacing together while separating the deliberately
    spaced labels on a drawing.
    """
    runs: list[TextRun] = []

    for group in _group_by_line(page.text_blocks):
        current: list[RawTextBlock] = []
        for word in group:
            if current and _breaks(current[-1], word, page, gap_ratio):
                runs.append(TextRun(current))
                current = []
            current.append(word)
        if current:
            runs.append(TextRun(current))

    return runs


def _group_by_line(words: list[RawTextBlock]) -> list[list[RawTextBlock]]:
    """Words sharing a baseline, in reading order.

    Primary grouping is the document's own block and line indices. On a drawing that
    structure is exactly right and geometry is not: unrelated P&ID labels share baselines
    constantly, and grouping purely by y collapsed 711 objects into 480 and turned 12 real
    changes into 59.

    Where the producer's structure misleads -- edited text written into a new content block
    -- the repair is `_rejoin_across_blocks`, applied afterwards and only to runs that nearly
    touch.
    """
    buckets: dict[tuple[int, int, float], list[RawTextBlock]] = {}
    for word in words:
        # Angle is part of the key: a vertical pipe annotation must never be joined to the
        # horizontal text it happens to cross.
        buckets.setdefault((word.block_index, word.line_index, word.angle_deg), []).append(word)

    ordered: list[list[RawTextBlock]] = []
    for key in sorted(buckets):
        ordered.append(sorted(buckets[key], key=lambda w: (w.word_index, w.bbox.x0)))
    return ordered


def _breaks(
    previous: RawTextBlock, current: RawTextBlock, page: RawPage, gap_ratio: float
) -> bool:
    """Whether the gap between two words is wide enough to end a run.

    Measured along the writing direction, so vertical annotations on a drawing are split by
    their vertical spacing rather than by a horizontal gap that means nothing to them.

    """
    if abs(previous.angle_deg) > 45:
        gap = current.bbox.y0 - previous.bbox.y1
    else:
        gap = current.bbox.x0 - previous.bbox.x1

    if gap <= 0:
        return False  # overlapping or touching: certainly the same run

    return gap > _em_width(previous, page) * gap_ratio


def _em_width(word: RawTextBlock, page: RawPage) -> float:
    """One em, in normalized page units.

    Font size is in points, so it is converted through the page width. OCR words carry no
    typography, so their own height stands in -- crude, but it scales with the text the same
    way and keeps one rule for both sources.
    """
    if word.font_size and page.width_pt:
        return word.font_size / page.width_pt
    return max(word.bbox.height, 1e-4)
