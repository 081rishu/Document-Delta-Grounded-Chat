"""Scoring a predicted delta against ground truth.

The matching rule is the whole design, because it decides what counts as correct. Two
principles:

*Match on what a human would recognise, never on ids.* Ground truth describes changes
observably -- page, type, text before and after -- so the labels outlive any refactor of the
engine. Matching on internal ids would grade the engine against its own naming.

*Score each label at the granularity it claims.* An object-level label asserts which string
changed and is matched on that. A page-level label asserts only that a sheet was added, and
demanding object-level agreement from it would penalise a system for being right in a way the
label never described. Reporting them separately is what keeps a weak label from either
flattering or unfairly punishing the result.

Probes are scored separately and are the sharper half of precision. Recall alone rewards a
system that flags everything; the probes are content that provably did not change, so any
report against them is a false positive on data where the answer is certain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rapidfuzz import fuzz

from delta.model import DeltaEntry
from delta.types import ChangeType
from samples.groundtruth import Granularity, GroundTruthChange, GroundTruthPair

#: Text similarity at which a predicted string is accepted as describing the labelled one.
#: Not 1.0: the engine groups words into runs, so a labelled change to "1.4" may legitimately
#: surface inside "1.4 Pipe Wall Thickness Allowance".
_TEXT_MATCH = 0.75


@dataclass
class Score:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tp": self.true_positives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass
class DeltaScore:
    """One pair's result, with enough detail to explain any number in it."""

    pair_id: str
    source_format: str
    overall: Score = field(default_factory=Score)
    by_change_type: dict[str, Score] = field(default_factory=dict)
    probe_violations: int = 0
    probes: int = 0
    missed: list[str] = field(default_factory=list)
    spurious: list[str] = field(default_factory=list)
    granularities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "pair_id": self.pair_id,
            "source_format": self.source_format,
            "granularity": sorted(set(self.granularities)),
            "overall": self.overall.to_dict(),
            "by_change_type": {k: v.to_dict() for k, v in sorted(self.by_change_type.items())},
            "probes": {"total": self.probes, "violations": self.probe_violations},
            "missed": self.missed[:20],
            "spurious": self.spurious[:20],
        }


def score_delta(
    truth: GroundTruthPair,
    predicted: list[DeltaEntry],
    *,
    confidence_threshold: float = 0.0,
) -> DeltaScore:
    """Precision, recall and F1 for one pair.

    `confidence_threshold` filters predictions before scoring, so the scorecard can show what
    the system is worth at a given level of trust rather than only in the raw.
    """
    considered = [e for e in predicted if e.confidence >= confidence_threshold]
    result = DeltaScore(
        pair_id=truth.pair_id,
        source_format=truth.source_format,
        granularities=[c.granularity.value for c in truth.changes],
    )

    unclaimed = list(considered)
    for change in truth.changes:
        hits = _find_all(change, unclaimed)
        if not hits:
            result.overall.false_negatives += 1
            _bucket(result, change.change_type).false_negatives += 1
            result.missed.append(_describe_truth(change))
            continue

        # A coarse label absorbs every prediction it covers. "Page 21 was added" is a claim
        # about a whole sheet, so the forty object-level changes the engine reports there are
        # consistent with it, not forty false positives. Charging them as errors would
        # penalise the system for describing a change more precisely than the label does --
        # which is the opposite of what the label's granularity is recording.
        claimed = hits if change.granularity is not Granularity.OBJECT else hits[:1]
        for hit in claimed:
            unclaimed.remove(hit)

        result.overall.true_positives += 1
        _bucket(result, change.change_type).true_positives += 1

    for entry in unclaimed:
        result.overall.false_positives += 1
        _bucket(result, entry.change_type).false_positives += 1
        result.spurious.append(_describe_prediction(entry))

    result.probes = len(truth.unchanged_probes)
    result.probe_violations = sum(
        1 for probe in truth.unchanged_probes if _find(probe, considered) is not None
    )

    return result


# -- matching ---------------------------------------------------------------


def _find(change: GroundTruthChange, candidates: list[DeltaEntry]) -> DeltaEntry | None:
    """The first predicted entry that describes this labelled change, if any."""
    hits = _find_all(change, candidates)
    return hits[0] if hits else None


def _find_all(change: GroundTruthChange, candidates: list[DeltaEntry]) -> list[DeltaEntry]:
    """Every predicted entry consistent with this labelled change."""
    return [entry for entry in candidates if _matches(change, entry)]


def _matches(change: GroundTruthChange, entry: DeltaEntry) -> bool:
    if change.change_type is not entry.change_type and not _probe(change):
        return False
    if not _same_page(change, entry):
        return False

    if change.granularity is not Granularity.OBJECT:
        # A page- or section-level label claims only that something changed there, so any
        # change reported on that sheet is consistent with it. Demanding text agreement
        # would penalise the engine for being more specific than the label.
        return True

    return _text_agrees(change.before, entry.before) and _text_agrees(change.after, entry.after)


def _probe(change: GroundTruthChange) -> bool:
    return change.change_type is ChangeType.UNCHANGED


def _same_page(change: GroundTruthChange, entry: DeltaEntry) -> bool:
    """Pages must agree on whichever side the change exists.

    Compared per side rather than as one number, because sheets get reordered: a change on
    revision A's sheet 1 may legitimately be on revision B's sheet 2.
    """
    for truth_page, predicted_page in (
        (change.page_a, entry.page_a),
        (change.page_b, entry.page_b),
    ):
        if (
            truth_page is not None
            and predicted_page is not None
            and truth_page != predicted_page
        ):
            return False
    return True


def _text_agrees(expected: str | None, actual: str | None) -> bool:
    """Whether a predicted string describes the labelled one.

    Substring containment counts. The engine groups words into runs, so a labelled change to
    "1.4" can legitimately surface as a change to "1.4 Pipe Wall Thickness Allowance" -- the
    same fact, reported at a coarser grain. Refusing that would measure the grouping rule
    rather than the delta.
    """
    if not expected:
        return True  # the label makes no claim about this side
    if not actual:
        return False
    if expected in actual or actual in expected:
        return True
    return fuzz.ratio(expected.lower(), actual.lower()) / 100.0 >= _TEXT_MATCH


def _bucket(result: DeltaScore, change_type: ChangeType) -> Score:
    return result.by_change_type.setdefault(change_type.value, Score())


def _describe_truth(change: GroundTruthChange) -> str:
    return f"{change.change_type.value}: {change.before!r} -> {change.after!r}"


def _describe_prediction(entry: DeltaEntry) -> str:
    return (
        f"{entry.change_type.value}: {entry.before!r} -> {entry.after!r} "
        f"(confidence {entry.confidence:.2f})"
    )


# -- aggregation ------------------------------------------------------------


def aggregate(scores: list[DeltaScore]) -> dict[str, object]:
    """Totals, plus a split by source format.

    The split is not decoration. Native and scanned pairs differ by more than the averaged
    number would suggest, and presenting one figure would hide exactly the trade-off a
    reader needs to see.
    """
    overall = Score()
    by_format: dict[str, Score] = {}

    for score in scores:
        for target in (overall, by_format.setdefault(score.source_format, Score())):
            target.true_positives += score.overall.true_positives
            target.false_positives += score.overall.false_positives
            target.false_negatives += score.overall.false_negatives

    return {
        "overall": overall.to_dict(),
        "by_format": {k: v.to_dict() for k, v in sorted(by_format.items())},
        "probes": {
            "total": sum(s.probes for s in scores),
            "violations": sum(s.probe_violations for s in scores),
        },
    }
