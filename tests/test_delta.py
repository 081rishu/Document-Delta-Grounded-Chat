"""Delta engine: classification, thresholds, confidence.

Three of these guard bugs that were actually shipped and caught by running against the real
documents. They are marked, because a regression test for a mistake you made is worth more
than one for a mistake you imagined.
"""

from __future__ import annotations

import pytest

from align.engine import AlignmentEngine
from canonical.geometry import BBox
from canonical.model import (
    CanonicalDocument,
    CanonicalObject,
    ObjectType,
    Page,
    Region,
    RegionType,
)
from canonical.raw import SourceFormat
from config import Config
from delta import DeltaEngine
from delta.types import ChangeType
from observability.tracing import Tracer
from samples.groundtruth import Granularity
from store.artifacts import ArtifactStore


def _obj(text, x=0.3, y=0.3, *, kind=ObjectType.TEXT, confidence=1.0, w=0.1, h=0.02, **attrs):
    return CanonicalObject(
        id=f"obj_{text[:12]}_{x:.3f}_{y:.3f}",
        type=kind,
        bbox=BBox(x, y, x + w, y + h),
        content=text,
        attributes=attrs,
        confidence=confidence,
    )


#: Unchanged content present in both revisions. Without it a fixture page has zero token
#: overlap with its counterpart, page matching correctly refuses to pair them, and the test
#: silently measures sheet-level add/remove instead of whatever it meant to measure. Real
#: sheets carry hundreds of shared tokens; a one-object page is not a realistic input.
def _context(count=8):
    return [_obj(f"CONTEXT LABEL {i}", 0.02, 0.02 + i * 0.05, w=0.06) for i in range(count)]


def _doc(objects, pid="P", index=0):
    return CanonicalDocument(
        pid=pid,
        source_format=SourceFormat.NATIVE_PDF,
        pages=[
            Page(
                index=index,
                width_pt=600,
                height_pt=800,
                regions=[
                    Region(
                        id=f"reg{index}",
                        type=RegionType.DRAWING_AREA,
                        bbox=BBox(0, 0, 1, 1),
                        objects=objects,
                    )
                ],
            )
        ],
    )


def _delta(objects_a, objects_b, tmp_path, **overrides):
    config = Config(runs_dir=tmp_path / "runs", artifacts_dir=tmp_path / "a", **overrides)
    tracer = Tracer(config.runs_dir)
    store = ArtifactStore(config.artifacts_dir, "cfg")
    a = _doc([*objects_a, *_context()], "A")
    b = _doc([*objects_b, *_context()], "B")
    with tracer.trace("t"):
        alignment = AlignmentEngine(config, tracer, store).align(a, b)
        return DeltaEngine(config, tracer).compute(a, b, alignment)


def _types(delta):
    return sorted(e.change_type.value for e in delta.entries)


# -- classification ---------------------------------------------------------


def test_the_four_change_types(tmp_path):
    delta = _delta(
        [_obj("KEEP", 0.1, 0.1), _obj("SP 108.5", 0.3, 0.3), _obj("GONE", 0.5, 0.5),
         _obj("TRAVELS", 0.7, 0.1)],
        [_obj("KEEP", 0.1, 0.1), _obj("SP 112.0", 0.3, 0.3), _obj("BRAND NEW", 0.9, 0.9),
         _obj("TRAVELS", 0.7, 0.25)],
        tmp_path,
    )
    assert _types(delta) == ["added", "modified", "moved", "removed"]


def test_unchanged_content_is_not_reported(tmp_path):
    delta = _delta([_obj("STABLE", 0.2, 0.2)], [_obj("STABLE", 0.2, 0.2)], tmp_path)
    assert delta.entries == []


def test_a_nudge_below_the_move_threshold_is_not_a_move(tmp_path):
    """Re-rendering shifts a glyph box slightly. Reporting that as a move would flood the
    report with changes no engineer made."""
    delta = _delta([_obj("LABEL", 0.20, 0.20)], [_obj("LABEL", 0.203, 0.201)], tmp_path)
    assert delta.entries == []


# -- the noise floor (regression: this bug shipped) --------------------------


def test_exact_extraction_gets_no_noise_tolerance(tmp_path):
    """REGRESSION. A line number types at 0.9 confidence, and object confidence was
    originally min(extraction, type) -- which dropped it below the 'exact' bar, so the OCR
    noise floor was applied to text-layer content. 4"-PV-26-9021-FC11S-38 becoming
    6"-PV-26-9021-FC11S-38 scores 0.955 similarity and was silently swallowed as jitter.

    A PDF text layer is exact. If it says the string changed, it changed."""
    delta = _delta(
        [_obj('4"-PV-26-9021-FC11S-38', 0.3, 0.3)],
        [_obj('6"-PV-26-9021-FC11S-38', 0.3, 0.3)],
        tmp_path,
    )
    assert _types(delta) == ["modified"]


def test_a_single_character_edit_in_a_long_sentence_is_still_a_change(tmp_path):
    """The reason the noise floor cannot be flat: this scores ~0.98 similarity."""
    long_a = "The maximum allowable working pressure shall not exceed 150 bar at any time"
    long_b = "The maximum allowable working pressure shall not exceed 155 bar at any time"
    delta = _delta([_obj(long_a, 0.1, 0.1, w=0.8)], [_obj(long_b, 0.1, 0.1, w=0.8)], tmp_path)
    assert _types(delta) == ["modified"]


def test_ocr_jitter_is_absorbed(tmp_path):
    """The floor's actual purpose. On recovered text a one-character difference may be the
    reader rather than the document."""
    text_a = "TO HAZ. OPEN DRAIN HEADER SYSTEM NORTH"
    text_b = "TO HAZ. OPEN DRAlN HEADER SYSTEM NORTH"  # I misread as l
    delta = _delta(
        [_obj(text_a, 0.1, 0.1, w=0.6, confidence=0.85)],
        [_obj(text_b, 0.1, 0.1, w=0.6, confidence=0.85)],
        tmp_path,
    )
    assert delta.entries == []


# -- moves on inexact extraction (regression) --------------------------------


def test_moves_are_not_reported_on_recovered_text(tmp_path):
    """REGRESSION. Word boxes inside an OCR line are apportioned by character count, so the
    same word's box shifts between revisions by far more than the move threshold. Measured
    on the scanned pair: median displacement of accepted 'moves' was 12% of the sheet
    against a 2% threshold -- 143 reported moves that were our own positional error."""
    delta = _delta(
        [_obj("NOTE 19", 0.10, 0.10, confidence=0.85)],
        [_obj("NOTE 19", 0.10, 0.25, confidence=0.85)],
        tmp_path,
    )
    assert delta.entries == [], "position is not measurable enough here to claim a move"


def test_moves_are_still_reported_on_exact_extraction(tmp_path):
    delta = _delta([_obj("NOTE 19", 0.10, 0.10)], [_obj("NOTE 19", 0.10, 0.25)], tmp_path)
    assert _types(delta) == ["moved"]


# -- confidence -------------------------------------------------------------


def test_a_near_miss_is_reported_with_low_confidence(tmp_path):
    """An object whose best candidate almost cleared the threshold is more likely a match we
    failed to make than a real deletion. Saying so is the difference between a useful
    confidence and a decorative one."""
    # Right where the old object was, but saying something else: strong spatial evidence,
    # weak content evidence. Scores close to the threshold without clearing it.
    near = _delta(
        [_obj("ALPHA BRAVO CHARLIE", 0.30, 0.30, w=0.15)],
        [_obj("XRAY YANKEE ZULU", 0.32, 0.30, w=0.15)],
        tmp_path,
    )
    # Nothing near it and nothing like it: an unambiguous removal.
    clear = _delta([_obj("XQZJ WKVB", 0.30, 0.30)], [_obj("MNPR TYUO", 0.90, 0.92)], tmp_path)

    near_removal = next(e for e in near.entries if e.change_type is ChangeType.REMOVED)
    clear_removal = next(e for e in clear.entries if e.change_type is ChangeType.REMOVED)

    assert near_removal.evidence["near_miss_score"] > clear_removal.evidence["near_miss_score"]
    assert near_removal.confidence < clear_removal.confidence


def test_an_ambiguous_match_lowers_confidence(tmp_path):
    """Two near-identical candidates make the pairing a coin toss even when it scores well."""
    clear = _delta([_obj("UNIQUE LABEL HERE", 0.3, 0.3)],
                   [_obj("UNIQUE LABEL THERE", 0.3, 0.3)], tmp_path)
    murky = _delta(
        [_obj("PUMP A", 0.30, 0.30)],
        [_obj("PUMP B", 0.30, 0.30), _obj("PUMP C", 0.305, 0.30)],
        tmp_path,
    )
    clear_mod = next(e for e in clear.entries if e.change_type is ChangeType.MODIFIED)
    murky_mod = next(e for e in murky.entries if e.change_type is ChangeType.MODIFIED)
    assert murky_mod.confidence < clear_mod.confidence


def test_every_entry_carries_its_evidence(tmp_path):
    """A reported change has to be auditable, not asserted."""
    delta = _delta([_obj("SP 108.5", 0.3, 0.3)], [_obj("SP 112.0", 0.3, 0.3)], tmp_path)
    entry = delta.entries[0]
    assert entry.evidence["total"] > 0
    assert "margin" in entry.evidence
    assert "extraction_confidence" in entry.evidence
    assert entry.object_id_a and entry.object_id_b


def test_ocr_extraction_lowers_reported_confidence(tmp_path):
    exact = _delta([_obj("SP 108.5", 0.3, 0.3)], [_obj("SP 112.0", 0.3, 0.3)], tmp_path)
    recovered = _delta(
        [_obj("SP 108.5", 0.3, 0.3, confidence=0.7)],
        [_obj("SP 112.0", 0.3, 0.3, confidence=0.7)],
        tmp_path,
    )
    assert recovered.entries[0].confidence < exact.entries[0].confidence


# -- geometry ---------------------------------------------------------------


def test_small_vector_count_differences_are_tolerated(tmp_path):
    a = _obj("geometry:drawing_area", 0.0, 0.0, kind=ObjectType.GEOMETRY, w=1.0, h=1.0,
             vector_count=3303)
    b = _obj("geometry:drawing_area", 0.0, 0.0, kind=ObjectType.GEOMETRY, w=1.0, h=1.0,
             vector_count=3305)
    assert _delta([a], [b], tmp_path).entries == []


def test_a_substantial_geometry_change_is_reported(tmp_path):
    a = _obj("geometry:drawing_area", 0.0, 0.0, kind=ObjectType.GEOMETRY, w=1.0, h=1.0,
             vector_count=3303)
    b = _obj("geometry:drawing_area", 0.0, 0.0, kind=ObjectType.GEOMETRY, w=1.0, h=1.0,
             vector_count=2400)
    delta = _delta([a], [b], tmp_path)
    assert _types(delta) == ["modified"]
    assert delta.entries[0].object_type is ObjectType.GEOMETRY


# -- sheet level ------------------------------------------------------------


def test_an_added_sheet_is_one_page_level_entry(tmp_path):
    """A sheet carrying 1,400 objects is one addition, not 1,400. The other way is
    technically true and buries every other change in the report."""
    config = Config(runs_dir=tmp_path / "runs", artifacts_dir=tmp_path / "a")
    tracer = Tracer(config.runs_dir)
    store = ArtifactStore(config.artifacts_dir, "cfg")

    shared = [_obj(f"SHARED{i}", 0.1, 0.02 * i) for i in range(10)]
    extra = [_obj(f"WHOLLY NEW{i}", 0.1, 0.02 * i) for i in range(10)]

    a = _doc(shared, "A")
    b = _doc(shared, "B")
    b.pages.append(_doc(extra, "B", index=1).pages[0])

    with tracer.trace("t"):
        delta = DeltaEngine(config, tracer).compute(
            a, b, AlignmentEngine(config, tracer, store).align(a, b)
        )

    sheet_entries = [e for e in delta.entries if e.granularity is Granularity.PAGE]
    assert len(sheet_entries) == 1
    assert sheet_entries[0].change_type is ChangeType.ADDED
    assert sheet_entries[0].evidence["objects_on_sheet"] == 10
    assert not [e for e in delta.entries if e.granularity is Granularity.OBJECT]


# -- serialisation and reporting surface ------------------------------------


def test_delta_round_trips(tmp_path):
    delta = _delta(
        [_obj("KEEP", 0.1, 0.1), _obj("SP 108.5", 0.3, 0.3)],
        [_obj("KEEP", 0.1, 0.1), _obj("SP 112.0", 0.3, 0.3)],
        tmp_path,
    )
    from delta.model import Delta

    path = tmp_path / "delta.json"
    delta.write(path)
    assert Delta.read(path).to_dict() == delta.to_dict()


def test_entries_are_ordered_most_significant_first(tmp_path):
    delta = _delta(
        [_obj("A ONE", 0.1, 0.1), _obj("B TWO", 0.5, 0.5)],
        [_obj("A ONX", 0.1, 0.1), _obj("B TWX", 0.5, 0.5)],
        tmp_path,
    )
    confidences = [e.confidence for e in delta.entries]
    assert confidences == sorted(confidences, reverse=True)


def test_metadata_records_how_the_delta_was_computed(tmp_path):
    delta = _delta([_obj("X", 0.1, 0.1)], [_obj("Y", 0.9, 0.9)], tmp_path)
    assert delta.metadata["thresholds"]["match"] == pytest.approx(Config().match_threshold)
    assert delta.metadata["narrated"] is False
    assert "alignment" in delta.metadata
