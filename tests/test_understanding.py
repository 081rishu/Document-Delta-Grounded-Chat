"""Understanding engine: assembly, classification, regions, geometry.

The seam's contract is that nothing below it can tell where content came from. The tests
that matter most here are the ones that would catch a format leak -- most sharply, that a
scanned drawing is still recognised as a drawing despite having no vector layer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from canonical.geometry import BBox
from canonical.model import ObjectType, RegionType
from canonical.raw import (
    RawDocument,
    RawPage,
    RawTable,
    RawTableCell,
    RawTextBlock,
    RawVector,
    SourceFormat,
    TextSource,
)
from config import Config
from observability.tracing import Tracer
from understanding.assemble import assemble_runs
from understanding.classify import classify
from understanding.engine import UnderstandingEngine
from understanding.regions import is_drawing_page, left_alignment, segment

SAMPLES = Path("data/samples")
requires_samples = pytest.mark.skipif(
    not (SAMPLES / "export-gas-pid").exists(), reason="run `make samples`"
)


def _word(text, x0, y0, x1, y1, *, size=10.0, block=0, line=0, index=0, angle=0.0, source=None):
    return RawTextBlock(
        text=text,
        bbox=BBox(x0, y0, x1, y1),
        source=source or TextSource.TEXT_LAYER,
        font_size=size,
        block_index=block,
        line_index=line,
        word_index=index,
        angle_deg=angle,
    )


def _page(words, **kwargs):
    return RawPage(index=0, width_pt=600.0, height_pt=800.0, text_blocks=words, **kwargs)


def _engine(tmp_path, **overrides):
    config = Config(runs_dir=tmp_path / "runs", artifacts_dir=tmp_path / "a", **overrides)
    return UnderstandingEngine(config, Tracer(config.runs_dir)), config


# -- assembly ---------------------------------------------------------------


def test_ordinary_word_spacing_joins_into_one_object(tmp_path):
    """Prose should collapse to a line per object, not a word per object."""
    _, config = _engine(tmp_path)
    # Words 10pt on a 600pt page: one em is ~0.017 normalized. Gaps here are ~0.005.
    words = [
        _word("TO", 0.10, 0.10, 0.13, 0.12, index=0),
        _word("HAZ.", 0.135, 0.10, 0.18, 0.12, index=1),
        _word("OPEN", 0.185, 0.10, 0.24, 0.12, index=2),
    ]
    runs = assemble_runs(_page(words), config.assembly_gap_ratio)
    assert len(runs) == 1
    assert runs[0].text == "TO HAZ. OPEN"


def test_a_wide_gap_separates_drawing_labels(tmp_path):
    """Same rule, opposite outcome: labels spaced across a sheet stay separate objects."""
    _, config = _engine(tmp_path)
    words = [
        _word("26-PIT-9087", 0.10, 0.10, 0.20, 0.12, index=0),
        _word("NOTE", 0.60, 0.10, 0.65, 0.12, index=1),
    ]
    runs = assemble_runs(_page(words), config.assembly_gap_ratio)
    assert [r.text for r in runs] == ["26-PIT-9087", "NOTE"]


def test_vertical_annotations_never_join_horizontal_text(tmp_path):
    """P&IDs set text along pipe runs. Merging it into neighbouring horizontal text would
    invent objects that exist in neither revision."""
    _, config = _engine(tmp_path)
    words = [
        _word("HORIZONTAL", 0.10, 0.10, 0.20, 0.12, index=0),
        _word("VERTICAL", 0.205, 0.10, 0.22, 0.20, index=1, angle=90.0),
    ]
    runs = assemble_runs(_page(words), config.assembly_gap_ratio)
    assert len(runs) == 2


def test_a_run_is_only_as_confident_as_its_weakest_word(tmp_path):
    _, config = _engine(tmp_path)
    words = [
        _word("GOOD", 0.10, 0.10, 0.14, 0.12, index=0),
        _word("BAD", 0.145, 0.10, 0.18, 0.12, index=1, source=TextSource.OCR),
    ]
    words[1].confidence = 0.4
    runs = assemble_runs(_page(words), config.assembly_gap_ratio)
    assert runs[0].confidence == pytest.approx(0.4)


# -- classification ---------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("26-PIT-9087", ObjectType.SYMBOL),
        ('3"-DO-56-9002-AC21-00', ObjectType.TEXT),
        ("SP 108.5", ObjectType.DIMENSION),
        ("HH : 1.2", ObjectType.DIMENSION),
        ('3/4"', ObjectType.DIMENSION),
        ("12mm", ObjectType.DIMENSION),
        ("NOTE 19", ObjectType.NOTE),
        ("COMPRESSOR", ObjectType.TEXT),
    ],
)
def test_notation_decides_the_type(text, expected):
    kind, _ = classify(text, region_type=RegionType.BODY, in_table_cell=False, is_heading=False)
    assert kind is expected


def test_region_context_disambiguates_a_bare_number():
    """"1" beside a pipe run is a grid label; in prose it is a value. Notation alone cannot
    tell them apart, so context has to."""
    in_prose, _ = classify(
        "12", region_type=RegionType.BODY, in_table_cell=False, is_heading=False
    )
    on_drawing, confidence = classify(
        "12", region_type=RegionType.DRAWING_AREA, in_table_cell=False, is_heading=False
    )
    assert in_prose is ObjectType.DIMENSION
    assert on_drawing is ObjectType.TEXT
    assert confidence <= 0.5, "an ambiguous call must carry low confidence, not a firm guess"


def test_table_membership_beats_notation():
    kind, _ = classify(
        "26-PIT-9087", region_type=RegionType.TABLE, in_table_cell=True, is_heading=False
    )
    assert kind is ObjectType.TABLE_CELL


# -- regions ----------------------------------------------------------------


def test_titleblock_is_found_by_its_keys_not_by_position(tmp_path):
    """A fixed 'bottom-right corner' rule would label the sample P&IDs' line numbers and
    grid markers a titleblock and report every change there in the wrong place."""
    _, config = _engine(tmp_path)
    words = [
        _word("REV", 0.70, 0.85, 0.74, 0.87, block=0, line=0),
        _word("SCALE", 0.70, 0.88, 0.76, 0.90, block=1, line=0),
        _word("SHEET", 0.70, 0.91, 0.76, 0.93, block=2, line=0),
    ]
    page = _page(words)
    runs = assemble_runs(page, config.assembly_gap_ratio)
    plans = segment(page, runs, align_max=config.drawing_align_max, table_max=0.4)
    assert any(p.type is RegionType.TITLEBLOCK for p in plans)


def test_no_titleblock_is_invented_when_the_keys_are_absent(tmp_path):
    _, config = _engine(tmp_path)
    words = [
        _word("3\"-DO-56-9002-AC21-00", 0.70, 0.85, 0.90, 0.87, block=0),
        _word("56-900001-006", 0.70, 0.88, 0.88, 0.90, block=1),
    ]
    page = _page(words)
    runs = assemble_runs(page, config.assembly_gap_ratio)
    plans = segment(page, runs, align_max=config.drawing_align_max, table_max=0.4)
    assert not any(p.type is RegionType.TITLEBLOCK for p in plans)


def test_every_object_lands_in_some_region(tmp_path):
    """The catch-all must be genuinely total, or objects vanish silently."""
    engine, _ = _engine(tmp_path)
    words = [_word("ANYWHERE", 0.95, 0.97, 0.99, 0.99)]
    document = RawDocument(pid="P", source_format=SourceFormat.NATIVE_PDF, pages=[_page(words)])
    canonical = engine.understand(document)
    assert canonical.object_count() == 1


# -- the format leak --------------------------------------------------------


def test_a_scanned_drawing_is_still_a_drawing(tmp_path):
    """The sharpest test of the seam. A scan has no vector layer, so a vector-count
    heuristic would call every scanned drawing prose -- silently breaking the assignment's
    own 'scanned as-built supersedes a drawing' case."""
    _, config = _engine(tmp_path)
    scattered = [
        _word(f"L{i}", 0.05 + (i * 0.13) % 0.9, 0.05 + (i * 0.07) % 0.9, 0.09 + (i * 0.13) % 0.9,
              0.07 + (i * 0.07) % 0.9, block=i, source=TextSource.OCR)
        for i in range(40)
    ]
    page = _page(scattered)  # no vectors at all
    runs = assemble_runs(page, config.assembly_gap_ratio)
    assert not page.vectors
    assert is_drawing_page(
        page, runs, align_max=config.drawing_align_max, table_max=0.4
    ), "vector count must not be what decides this"


def test_prose_is_not_mistaken_for_a_drawing(tmp_path):
    _, config = _engine(tmp_path)
    lines = [
        _word(f"line{i}", 0.10, 0.05 + i * 0.02, 0.30, 0.07 + i * 0.02, block=i)
        for i in range(20)
    ]
    page = _page(lines)
    runs = assemble_runs(page, config.assembly_gap_ratio)
    assert left_alignment(runs) > config.drawing_align_max
    assert not is_drawing_page(page, runs, align_max=config.drawing_align_max, table_max=0.4)


# -- tables, geometry, ids --------------------------------------------------


def test_words_inherit_row_and_column_from_their_cell(tmp_path):
    """Cells never become objects; what they contribute is (row, col) on the words inside,
    which survives a row insertion where spatial matching does not."""
    engine, _ = _engine(tmp_path)
    table = RawTable(
        bbox=BBox(0.1, 0.1, 0.9, 0.5),
        cells=[
            RawTableCell(text="Symbol", bbox=BBox(0.1, 0.1, 0.4, 0.2), row=0, col=0),
            RawTableCell(text="Limits", bbox=BBox(0.4, 0.1, 0.9, 0.2), row=0, col=1),
        ],
    )
    words = [_word("Limits", 0.45, 0.12, 0.55, 0.16)]
    document = RawDocument(
        pid="P", source_format=SourceFormat.NATIVE_PDF, pages=[_page(words, tables=[table])]
    )

    canonical = engine.understand(document)
    obj = next(o for _, _, o in canonical.objects())
    assert obj.type is ObjectType.TABLE_CELL
    assert obj.attributes["table_row"] == 0
    assert obj.attributes["table_col"] == 1


def test_geometry_is_summarised_per_region_not_per_path(tmp_path):
    """3,300 anonymous segments cannot be matched against 3,300 others. The summary's
    content is stable so a one-path difference is a tolerance question for the delta engine,
    not an automatic 'modified'."""
    engine, _ = _engine(tmp_path)
    vectors = [
        RawVector(kind="line", bbox=BBox(0.1 + i * 0.001, 0.1, 0.2 + i * 0.001, 0.2))
        for i in range(50)
    ]
    words = [_word("LABEL", 0.5, 0.5, 0.6, 0.52)]
    document = RawDocument(
        pid="P", source_format=SourceFormat.NATIVE_PDF, pages=[_page(words, vectors=vectors)]
    )

    canonical = engine.understand(document)
    geometry = [o for _, _, o in canonical.objects() if o.type is ObjectType.GEOMETRY]
    assert len(geometry) == 1
    assert geometry[0].attributes["vector_count"] == 50
    assert "50" not in geometry[0].content, "counts belong in attributes, not in content"


def test_object_ids_are_stable_across_runs_and_unique_within_a_page(tmp_path):
    engine, _ = _engine(tmp_path)
    words = [
        _word("SAME", 0.10, 0.10, 0.16, 0.12, block=0),
        _word("SAME", 0.10, 0.10, 0.16, 0.12, block=1),  # a genuine duplicate
        _word("OTHER", 0.50, 0.50, 0.56, 0.52, block=2),
    ]
    document = RawDocument(pid="P", source_format=SourceFormat.NATIVE_PDF, pages=[_page(words)])

    first = [o.id for _, _, o in engine.understand(document).objects()]
    second = [o.id for _, _, o in engine.understand(document).objects()]
    assert first == second, "ids must be reproducible across runs"
    assert len(set(first)) == len(first), "colliding ids would merge distinct objects"


# -- against the real documents ---------------------------------------------


@requires_samples
def test_the_real_scanned_pair_reaches_the_canonical_model(tmp_path):
    """End to end on the format that has to work: no text layer, OCR-recovered content,
    still arriving as typed objects in regions."""
    from ingest import Ingestor
    from llm import build_client
    from ocr.service import OCRService
    from store.artifacts import ArtifactStore

    config = Config(runs_dir=tmp_path / "runs")  # real artifact store: the OCR cache
    store = ArtifactStore(config.artifacts_dir, config.fingerprint())
    tracer = Tracer(config.runs_dir)
    client = build_client(config, store, tracer, model=config.vlm_model)
    ingestor = Ingestor(config, store, tracer, ocr=OCRService(config, store, tracer, client))

    with tracer.trace("t"):
        canonical = UnderstandingEngine(config, tracer).understand(ingestor.ingest("LFT-PID-27-RA"))

    assert canonical.source_format is SourceFormat.SCANNED_PDF
    assert canonical.object_count() > 200
    types = {o.type for _, _, o in canonical.objects()}
    assert ObjectType.TEXT in types
    # And the seam holds: a scan with no vector layer is still laid out like a drawing.
    assert any(r.type is RegionType.DRAWING_AREA for p in canonical.pages for r in p.regions)
