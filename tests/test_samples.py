"""The sample set must be trustworthy before anything is measured against it.

Ground truth that lies is worse than no ground truth: an unlabelled change is a real change
the delta engine correctly finds, which the scorecard then counts as a false positive. These
tests assert the generated pairs differ in exactly the ways they claim to.
"""

from __future__ import annotations

import fitz
import pytest

from canonical.geometry import BBox
from canonical.model import ObjectType
from delta.types import ChangeType
from samples.generate import GroundTruthViolation, verify_pair
from samples.groundtruth import Granularity, GroundTruthChange, GroundTruthPair
from samples.mutations import MutationError, mutate
from samples.real_pairs import ClaimViolation, PageLabel, build_real_pair, rohm_labels
from samples.targets import TargetKind, classify_word

SAMPLES = pytest.importorskip("pathlib").Path("data/samples")


def _pairs() -> list:
    if not SAMPLES.exists():
        return []
    return sorted(SAMPLES.glob("*/ground_truth.json"))


pairs = _pairs()
requires_samples = pytest.mark.skipif(
    not pairs, reason="sample set not generated; run `make samples`"
)


# -- the generated corpus ---------------------------------------------------


@requires_samples
@pytest.mark.parametrize("gt_path", pairs, ids=lambda p: p.parent.name)
def test_revisions_differ_only_as_labelled(gt_path):
    """The whole guarantee of scripted samples, re-checked from disk.

    Only applies where every label is object-level. A hand-labelled real pair does not
    enumerate the words that changed -- that is the point of recording granularity -- so
    there is nothing for the multiset arithmetic to reconstruct.
    """
    truth = GroundTruthPair.read(gt_path)
    directory = gt_path.parent
    rev_a = directory / f"{truth.pair_id}_revA.pdf"
    rev_b = directory / f"{truth.pair_id}_revB.pdf"

    if truth.source_format == "scanned_pdf":
        pytest.skip("scanned pairs have no text layer to compare; covered separately")
    if any(c.granularity is not Granularity.OBJECT for c in truth.changes):
        pytest.skip("hand-labelled pair; claims are verified structurally at build time")

    verify_pair(rev_a, rev_b, [*truth.changes, *truth.unchanged_probes])


@requires_samples
@pytest.mark.parametrize("gt_path", pairs, ids=lambda p: p.parent.name)
def test_ground_truth_is_well_formed(gt_path):
    truth = GroundTruthPair.read(gt_path)
    assert truth.changes, "a pair with no labelled changes cannot score anything"

    for change in truth.changes:
        # Each change type must carry the sides it logically has, and only those. This
        # holds at every granularity -- an added page has no revision A page either.
        if change.change_type is ChangeType.ADDED:
            assert change.page_a is None and change.bbox_a is None
            assert change.page_b is not None
        elif change.change_type is ChangeType.REMOVED:
            assert change.page_b is None and change.bbox_b is None
            assert change.page_a is not None
        else:
            assert change.page_a is not None and change.page_b is not None

        assert change.description, "an unexplained label cannot be reviewed by a human"

        # Text and geometry are only required of object-level labels. Page- and
        # section-level labels deliberately claim less; see Granularity.
        if change.granularity is not Granularity.OBJECT:
            continue

        if change.change_type is ChangeType.ADDED:
            assert change.after
        elif change.change_type is ChangeType.REMOVED:
            assert change.before
        else:
            assert change.before and change.after

        if change.change_type is ChangeType.MODIFIED:
            assert change.before != change.after, "a modification that changes nothing"
        if change.change_type is ChangeType.MOVED:
            assert change.before == change.after, "a move must not alter content"
            assert change.bbox_a and change.bbox_b
            assert change.bbox_a.center_distance(change.bbox_b) > 0

    ids = [c.gt_id for c in truth.changes]
    assert len(ids) == len(set(ids)), "ground truth ids must be unique"


@requires_samples
@pytest.mark.parametrize("gt_path", pairs, ids=lambda p: p.parent.name)
def test_probes_are_present_and_unreported(gt_path):
    """Probes are the precision half of the eval: content redrawn without meaning change."""
    truth = GroundTruthPair.read(gt_path)
    assert truth.unchanged_probes, "without probes, flagging everything scores perfect recall"
    for probe in truth.unchanged_probes:
        assert probe.change_type is ChangeType.UNCHANGED
        assert probe.before == probe.after


@requires_samples
def test_scanned_pair_has_no_text_layer():
    """A 'scanned' PDF with extractable text would silently test the native path instead."""
    scanned = [p for p in pairs if GroundTruthPair.read(p).source_format == "scanned_pdf"]
    assert scanned, "the sample set must include a scanned pair"
    for gt_path in scanned:
        truth = GroundTruthPair.read(gt_path)
        for revision in ("A", "B"):
            path = gt_path.parent / f"{truth.pair_id}_rev{revision}.pdf"
            with fitz.open(str(path)) as doc:
                chars = sum(len(page.get_text("text").strip()) for page in doc)
            assert chars == 0, f"{path.name} has {chars} extractable characters"


@requires_samples
def test_sheet_reordering_pair_breaks_identity_page_mapping():
    """The pair that stops a delta engine assuming sheet i maps to sheet i."""
    reordered = [p for p in pairs if p.parent.name == "two-sheet-set"]
    if not reordered:
        pytest.skip("two-sheet pair not generated")
    truth = GroundTruthPair.read(reordered[0])
    both_sides = [c for c in truth.changes if c.page_a is not None and c.page_b is not None]
    assert any(c.page_a != c.page_b for c in both_sides), (
        "sheets were not actually reordered, so page matching is untested"
    )


# -- the verifier itself ----------------------------------------------------


def test_verifier_catches_an_unlabelled_change(tmp_path):
    """If the verifier cannot fail, it is not protecting anything."""
    rev_a = tmp_path / "a.pdf"
    rev_b = tmp_path / "b.pdf"

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(fitz.Point(72, 72), "ALPHA BRAVO", fontsize=12)
    doc.save(str(rev_a))
    doc.close()

    doc = fitz.open()
    page = doc.new_page()
    # BRAVO silently vanished, and nothing labels it -- the collateral-redaction bug.
    page.insert_text(fitz.Point(72, 72), "ALPHA", fontsize=12)
    doc.save(str(rev_b))
    doc.close()

    with pytest.raises(GroundTruthViolation, match="BRAVO"):
        verify_pair(rev_a, rev_b, [])


def test_verifier_accepts_a_correctly_labelled_change(tmp_path):
    rev_a = tmp_path / "a.pdf"
    rev_b = tmp_path / "b.pdf"

    for path, text in ((rev_a, "ALPHA BRAVO"), (rev_b, "ALPHA CHARLIE")):
        doc = fitz.open()
        doc.new_page().insert_text(fitz.Point(72, 72), text, fontsize=12)
        doc.save(str(path))
        doc.close()

    verify_pair(
        rev_a,
        rev_b,
        [
            GroundTruthChange(
                gt_id="gt_1",
                change_type=ChangeType.MODIFIED,
                object_type=ObjectType.TEXT,
                page_a=0,
                page_b=0,
                before="BRAVO",
                after="CHARLIE",
                bbox_a=BBox(0.1, 0.1, 0.2, 0.12),
                bbox_b=BBox(0.1, 0.1, 0.2, 0.12),
            )
        ],
    )


# -- the real revision pair -------------------------------------------------


@requires_samples
def test_real_pair_is_mostly_unchanged_pages():
    """The value of the genuine pair: twenty real pages where any report is a false positive."""
    path = SAMPLES / "rohm-datasheet" / "ground_truth.json"
    if not path.exists():
        pytest.skip("genuine revision pair not generated")
    truth = GroundTruthPair.read(path)

    assert len(truth.unchanged_probes) == 20
    assert all(p.page_a == p.page_b for p in truth.unchanged_probes)
    # Its labels must be honest about claiming less than the scripted pairs do.
    assert all(c.granularity is not Granularity.OBJECT for c in truth.changes)
    assert {c.change_type for c in truth.changes} == {ChangeType.ADDED, ChangeType.MODIFIED}


def test_hand_written_labels_fail_when_the_documents_change(tmp_path):
    """Stale labels must break the build, not silently mis-score the system."""
    rev_a, rev_b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    for path, text in ((rev_a, "SAME"), (rev_b, "SAME")):
        doc = fitz.open()
        doc.new_page().insert_text(fitz.Point(72, 72), text, fontsize=12)
        doc.save(str(path))
        doc.close()

    # Claims the pages differ. They do not.
    with pytest.raises(ClaimViolation, match="render identically"):
        build_real_pair(
            rev_a,
            rev_b,
            pair_id="fake",
            pid_a="A",
            pid_b="B",
            labels=[
                PageLabel(
                    change_type=ChangeType.MODIFIED,
                    page_a=0,
                    page_b=0,
                    description="claims a change that is not there",
                )
            ],
            title="t",
            provenance="p",
        )


def test_rohm_labels_refuse_a_different_document():
    """The labels were written against specific page counts and say so."""
    with pytest.raises(ClaimViolation, match="labels must be revisited"):
        rohm_labels(pages_a=21, pages_b=24)


# -- domain classification and mutation -------------------------------------


@pytest.mark.parametrize(
    "word,expected",
    [
        ('3"-DO-56-9002-AC21-00', TargetKind.LINE_NUMBER),
        ('8"-PV-26-9007-FC11S-08', TargetKind.LINE_NUMBER),
        ("26-PIT-9087", TargetKind.INSTRUMENT_TAG),
        ("27-PY-0001BB", TargetKind.INSTRUMENT_TAG),
        ("26-000001-001", TargetKind.DOC_REF),
        ('3/4"CBFC21JX', TargetKind.SPEC_CODE),
        ('3"', TargetKind.PIPE_SIZE),
        ("108.5", TargetKind.SETPOINT),
        ("REV", None),  # structural furniture, never edited
        ("COMPRESSOR", None),
        ("12", None),  # a bare integer on a drawing is a grid label
    ],
)
def test_domain_words_are_classified(word, expected):
    assert classify_word(word) is expected


def test_note_reference_needs_its_context():
    assert classify_word("19") is None
    assert classify_word("19", previous_word="NOTE") is TargetKind.NOTE_REF


@pytest.mark.parametrize(
    "text,kind",
    [
        ("108.5", TargetKind.SETPOINT),
        ("26-PIT-9087", TargetKind.INSTRUMENT_TAG),
        ('4"-PV-26-9021-FC11S-38', TargetKind.LINE_NUMBER),
        ('3"', TargetKind.PIPE_SIZE),
        ("26-000001-001", TargetKind.DOC_REF),
        ('3/4"CBFC21JX', TargetKind.SPEC_CODE),
    ],
)
def test_mutations_change_the_value_and_are_deterministic(text, kind):
    import random

    first = mutate(text, kind, random.Random(7))
    second = mutate(text, kind, random.Random(7))
    assert first == second, "same seed must give the same revision"
    assert first != text, "an edit that changes nothing would be labelled as a change"


def test_mutation_refuses_rather_than_faking_it():
    import random

    with pytest.raises(MutationError):
        mutate("not-a-number", TargetKind.SETPOINT, random.Random(1))


def test_instrument_tag_keeps_its_function_code():
    """Re-tagging changes the loop number; a PIT does not become an FV."""
    import random

    result = mutate("26-PIT-9087", TargetKind.INSTRUMENT_TAG, random.Random(3))
    assert result.startswith("26-PIT-")
    assert result != "26-PIT-9087"
