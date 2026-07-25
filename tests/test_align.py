"""Alignment: registration and correspondence.

The assignment names this as the hard part, and these tests target the ways it goes wrong
rather than the happy path. An alignment failure does not produce a missing answer -- it
produces a confident, entirely fictional one, where an edited object is reported as a
deletion plus an unrelated insertion.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from align.engine import AlignmentEngine
from align.matching import ObjectRef, match_objects, match_pages
from align.registration import estimate
from align.similarity import score, structural_similarity, text_similarity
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
from observability.tracing import Tracer
from store.artifacts import ArtifactStore


def _obj(text, x, y, *, kind=ObjectType.TEXT, confidence=1.0, w=0.08, h=0.02, **attrs):
    return CanonicalObject(
        id=f"obj_{text}_{x:.3f}_{y:.3f}",
        type=kind,
        bbox=BBox(x, y, x + w, y + h),
        content=text,
        attributes=attrs,
        confidence=confidence,
    )


def _page(objects, index=0, region_type=RegionType.DRAWING_AREA):
    return Page(
        index=index,
        width_pt=600,
        height_pt=800,
        regions=[
            Region(
                id=f"reg_{index}",
                type=region_type,
                bbox=BBox(0, 0, 1, 1),
                objects=objects,
            )
        ],
    )


def _doc(pages, pid="P"):
    return CanonicalDocument(pid=pid, source_format=SourceFormat.NATIVE_PDF, pages=pages)


def _refs(page):
    return [ObjectRef(page=page, region=r, obj=o) for r in page.regions for o in r.objects]


def _match(page_a, page_b, **overrides):
    config = Config()
    return match_objects(
        _refs(page_a),
        _refs(page_b),
        weight_text=config.weight_text,
        weight_spatial=config.weight_spatial,
        weight_type=config.weight_type,
        threshold=overrides.pop("threshold", config.match_threshold),
        **overrides,
    )


# -- the failure that invents changes ---------------------------------------


def test_an_edited_value_stays_matched_rather_than_splitting_in_two():
    """The single most important behaviour. If a retuned setpoint fails to match, the delta
    reports a deletion and an unrelated insertion -- two fictions instead of one fact."""
    a = _page([_obj("SP 108.5", 0.30, 0.40)])
    b = _page([_obj("SP 112.0", 0.30, 0.40)])

    matches, unmatched_a, unmatched_b = _match(a, b)
    assert len(matches) == 1
    assert not unmatched_a and not unmatched_b


def test_a_relocated_label_stays_matched():
    """Content identifies an object; position only breaks ties. A note that moved is still
    that note."""
    a = _page([_obj("TO HAZ. OPEN DRAIN", 0.10, 0.10)])
    b = _page([_obj("TO HAZ. OPEN DRAIN", 0.60, 0.70)])

    matches, unmatched_a, unmatched_b = _match(a, b)
    assert len(matches) == 1
    assert not unmatched_a and not unmatched_b


def test_genuinely_different_objects_do_not_match():
    a = _page([_obj("COMPRESSOR SUCTION", 0.10, 0.10)])
    b = _page([_obj("26-PIT-9087", 0.80, 0.80, kind=ObjectType.SYMBOL)])

    matches, unmatched_a, unmatched_b = _match(a, b)
    assert not matches
    assert len(unmatched_a) == 1 and len(unmatched_b) == 1


def test_repeated_text_is_paired_by_position_not_collapsed():
    """A P&ID repeats "NOTE 19" all over the sheet. Matching on text alone would fold them
    into each other and report changes that never happened."""
    a = _page([_obj("NOTE 19", 0.10, 0.10), _obj("NOTE 19", 0.80, 0.80)])
    b = _page([_obj("NOTE 19", 0.10, 0.10), _obj("NOTE 19", 0.80, 0.80)])

    matches, unmatched_a, unmatched_b = _match(a, b)
    assert len(matches) == 2
    assert not unmatched_a and not unmatched_b
    for match in matches:
        assert match.a.obj.bbox.center_distance(match.b.obj.bbox) < 0.01


def test_global_assignment_beats_a_greedy_cascade():
    """Greedy matching lets one wrong pairing displace the next, and the error walks across
    the sheet. Solving the page at once is the reason for the Hungarian step."""
    a = _page([_obj("VALVE A", 0.10, 0.10), _obj("VALVE B", 0.20, 0.10)])
    b = _page([_obj("VALVE B", 0.20, 0.10), _obj("VALVE A", 0.10, 0.10)])

    matches, _, _ = _match(a, b)
    paired = {(m.a.obj.content, m.b.obj.content) for m in matches}
    assert paired == {("VALVE A", "VALVE A"), ("VALVE B", "VALVE B")}


# -- margin -----------------------------------------------------------------


def test_an_unambiguous_match_has_a_larger_margin_than_a_toss_up():
    """Margin is what separates 'certainly this one' from 'barely beat the alternative', and
    it is what the delta engine turns into confidence."""
    clear_a = _page([_obj("UNIQUE COMPRESSOR LABEL", 0.10, 0.10)])
    clear_b = _page([_obj("UNIQUE COMPRESSOR LABEL", 0.10, 0.10), _obj("ZZZZ", 0.90, 0.90)])
    clear, _, _ = _match(clear_a, clear_b)

    # Two near-identical candidates sitting almost on top of each other.
    murky_a = _page([_obj("PUMP", 0.50, 0.50)])
    murky_b = _page([_obj("PUMP", 0.50, 0.50), _obj("PUMP", 0.505, 0.50)])
    murky, _, _ = _match(murky_a, murky_b)

    assert clear[0].margin > murky[0].margin
    assert murky[0].margin < 0.05


# -- confidence reweighting -------------------------------------------------


def test_low_confidence_extraction_leans_on_text_over_position():
    """A vision model reads labels well and places them poorly. Weighting its geometry like
    a text layer's would match scanned objects on coordinates we know are approximate."""
    config = Config()
    kwargs = dict(
        weight_text=config.weight_text,
        weight_spatial=config.weight_spatial,
        weight_type=config.weight_type,
    )
    # Same text, badly displaced -- as an OCR box drifts.
    trusted = score(_obj("26-PIT-9087", 0.10, 0.10), _obj("26-PIT-9087", 0.30, 0.30), **kwargs)
    ocr = score(
        _obj("26-PIT-9087", 0.10, 0.10, confidence=0.6),
        _obj("26-PIT-9087", 0.30, 0.30, confidence=0.6),
        **kwargs,
    )
    assert ocr.total > trusted.total


# -- table structure --------------------------------------------------------


def test_table_cells_match_by_row_and_column_when_a_row_is_inserted():
    """Insert a row and every cell below shifts, so spatial similarity collapses. (row, col)
    survives it -- the one place a document's own structure beats geometry outright."""
    a = _obj("25.0", 0.40, 0.30, table_row=12, table_col=3)
    b_shifted = _obj("25.0", 0.40, 0.45, table_row=12, table_col=3)
    b_wrong_cell = _obj("25.0", 0.40, 0.31, table_row=4, table_col=1)

    assert structural_similarity(a, b_shifted) == 1.0
    assert structural_similarity(a, b_wrong_cell) == 0.0

    config = Config()
    kwargs = dict(
        weight_text=config.weight_text,
        weight_spatial=config.weight_spatial,
        weight_type=config.weight_type,
    )
    assert score(a, b_shifted, **kwargs).total > score(a, b_wrong_cell, **kwargs).total


def test_structural_similarity_is_absent_outside_tables():
    assert structural_similarity(_obj("x", 0.1, 0.1), _obj("x", 0.1, 0.1)) is None


# -- text similarity --------------------------------------------------------


def test_meaningful_characters_are_not_normalised_away():
    """Case and whitespace are noise; digits and punctuation are the change itself."""
    assert text_similarity(_obj("Pump P-101", 0.1, 0.1), _obj("PUMP  p-101", 0.1, 0.1)) == 1.0
    assert text_similarity(_obj("12.5", 0.1, 0.1), _obj("12,5", 0.1, 0.1)) < 1.0


# -- page matching ----------------------------------------------------------


def test_reordered_sheets_are_matched_by_content_not_index():
    """A delta engine that assumes sheet i maps to sheet i is wrong in the most expensive
    way: every object on both sheets reported as changed."""
    sheet_x = [_obj(f"ALPHA{i}", 0.1, 0.05 * i) for i in range(8)]
    sheet_y = [_obj(f"BRAVO{i}", 0.1, 0.05 * i) for i in range(8)]

    a = _doc([_page(sheet_x, 0), _page(sheet_y, 1)])
    b = _doc([_page(sheet_y, 0), _page(sheet_x, 1)])

    matches, only_a, only_b = match_pages(a, b, threshold=0.25)
    assert not only_a and not only_b
    assert {(m.page_a.index, m.page_b.index) for m in matches} == {(0, 1), (1, 0)}


def test_an_appended_sheet_is_reported_as_present_in_one_revision_only():
    shared = [_obj(f"SHARED{i}", 0.1, 0.05 * i) for i in range(8)]
    extra = [_obj(f"BRAND NEW{i}", 0.1, 0.05 * i) for i in range(8)]

    a = _doc([_page(shared, 0)])
    b = _doc([_page(shared, 0), _page(extra, 1)])

    matches, only_a, only_b = match_pages(a, b, threshold=0.25)
    assert len(matches) == 1
    assert not only_a
    assert [p.index for p in only_b] == [1]


def test_empty_documents_do_not_explode():
    matches, only_a, only_b = match_pages(_doc([]), _doc([]), threshold=0.25)
    assert not matches and not only_a and not only_b


# -- registration -----------------------------------------------------------


def _raster(shift=(0, 0), size=(240, 180)) -> bytes:
    array = np.full((size[1], size[0]), 255, dtype=np.uint8)
    for i in range(6):
        y = 20 + i * 22 + shift[1]
        x = 30 + (i % 3) * 50 + shift[0]
        array[y : y + 8, x : x + 40] = 0
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def test_registration_recovers_a_known_translation():
    """Asserted by effect, not by sign. The sign convention of a cross-power peak is easy to
    reason about backwards -- and getting it wrong does not disable registration, it makes
    it push revision B's coordinates the wrong way, which is worse than not registering."""
    shift_px = (6, 4)
    width, height = 240, 180
    result = estimate(_raster(), _raster(shift=shift_px))
    assert result.reason == "phase correlation"

    # A feature at x in revision B corresponds to x - shift in revision A. Applying the
    # transform to B's coordinate must land on A's.
    x_in_b, y_in_b = 0.5, 0.5
    x_mapped, y_mapped = result.apply(x_in_b, y_in_b)
    expected_x = x_in_b - shift_px[0] / width
    expected_y = y_in_b - shift_px[1] / height
    assert x_mapped == pytest.approx(expected_x, abs=0.01)
    assert y_mapped == pytest.approx(expected_y, abs=0.01)


def test_identical_pages_register_as_identity():
    result = estimate(_raster(), _raster())
    assert result.dx == pytest.approx(0.0, abs=1e-6)
    assert result.dy == pytest.approx(0.0, abs=1e-6)


def test_registration_refuses_rather_than_guessing():
    """A wrong transform is worse than none: an implausible shift almost always means the
    two pages are not the same sheet, and translating everything would destroy the matching
    that would otherwise have discovered exactly that."""
    assert estimate(None, _raster()).is_identity
    assert estimate(_raster(), _raster(size=(100, 100))).reason == "page shapes differ"
    assert estimate(b"not an image", _raster()).is_identity


def test_registration_never_takes_the_run_down():
    result = estimate(b"", b"")
    assert result.is_identity and result.reason


# -- end to end -------------------------------------------------------------


def test_alignment_records_everything_a_trace_needs(tmp_path):
    config = Config(runs_dir=tmp_path / "runs", artifacts_dir=tmp_path / "artifacts")
    tracer = Tracer(config.runs_dir)
    engine = AlignmentEngine(config, tracer, ArtifactStore(config.artifacts_dir, "cfg"))

    a = _doc([_page([_obj("KEEP", 0.1, 0.1), _obj("SP 108.5", 0.3, 0.3), _obj("GONE", 0.5, 0.5)])])
    b = _doc([_page([_obj("KEEP", 0.1, 0.1), _obj("SP 112.0", 0.3, 0.3), _obj("NEW", 0.7, 0.7)])])

    with tracer.trace("t") as trace:
        alignment = engine.align(a, b)

    summary = alignment.summary()
    assert summary["objects_matched"] == 2  # KEEP, and the retuned setpoint
    assert summary["objects_only_in_a"] == 1  # GONE
    assert summary["objects_only_in_b"] == 1  # NEW

    page_span = next(s for s in trace.spans if s.name == "align.page")
    assert "registration" in page_span.attributes
    assert page_span.attributes["median_margin"] is not None
