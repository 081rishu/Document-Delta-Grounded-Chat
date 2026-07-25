"""Native PDF adapter.

Exercised against the real sample documents rather than toy PDFs wherever the property
under test depends on real structure -- vertical drawing annotations, embedded figures, a
titleblock. Toy fixtures are used where they make a failure unambiguous.
"""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from canonical.raw import SourceFormat, TextSource
from config import Config
from ingest import Ingestor
from ingest.base import AdapterContext, UnsupportedFormat
from ingest.pdf_native import NativePDFAdapter
from ingest.pid import PathPIDResolver, ResolvedPID
from observability.tracing import Tracer
from store.artifacts import ArtifactStore

SAMPLES = Path("data/samples")
PID_DRAWING = SAMPLES / "export-gas-pid" / "export-gas-pid_revA.pdf"
DATASHEET = SAMPLES / "rohm-datasheet" / "rohm-datasheet_revA.pdf"

requires_samples = pytest.mark.skipif(
    not PID_DRAWING.exists(), reason="sample set not generated; run `make samples`"
)


@pytest.fixture
def ingestor(tmp_path):
    config = Config(runs_dir=tmp_path / "runs", artifacts_dir=tmp_path / "artifacts")
    tracer = Tracer(config.runs_dir)
    store = ArtifactStore(config.artifacts_dir, config.fingerprint())
    return Ingestor(config, store, tracer, resolver=PathPIDResolver())


#: Long enough to clear `native_text_min_chars`. A shorter fixture is classified as scanned
#: -- correctly, since a page with almost no extractable text is what a scan looks like.
_FILLER = "THIS DOCUMENT HAS A REAL TEXT LAYER FOR DETECTION PURPOSES"


def _make_pdf(path: Path, text: str = "") -> Path:
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text(fitz.Point(72, 72), text, fontsize=12)
    page.insert_text(fitz.Point(72, 120), _FILLER, fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


# -- format claiming --------------------------------------------------------


def test_adapter_claims_a_text_bearing_pdf(tmp_path):
    path = _make_pdf(tmp_path / "native.pdf")
    resolved = ResolvedPID(pid=str(path), data=path.read_bytes(), source_path=path)
    assert NativePDFAdapter.can_handle(resolved)


def test_adapter_declines_a_pdf_with_no_text_layer(tmp_path):
    """The scanned adapter's territory. Detection sniffs content, not the extension."""
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(fitz.Rect(50, 50, 200, 200), fill=(0.5, 0.5, 0.5))
    path = tmp_path / "scan.pdf"
    doc.save(str(path))
    doc.close()

    resolved = ResolvedPID(pid=str(path), data=path.read_bytes(), source_path=path)
    assert not NativePDFAdapter.can_handle(resolved)


def test_manifest_can_override_detection(tmp_path):
    """A document that has been through someone else's OCR carries a text layer we may not
    want to trust, so the PID manifest gets the final say."""
    path = _make_pdf(tmp_path / "doc.pdf")
    resolved = ResolvedPID(
        pid=str(path),
        data=path.read_bytes(),
        source_path=path,
        declared_format=SourceFormat.SCANNED_PDF.value,
    )
    assert not NativePDFAdapter.can_handle(resolved)


def test_logging_fields_cannot_collide_with_the_stdlib(tmp_path, ingestor):
    """`filename`, `module`, `name` are LogRecord attributes; passing them as `extra` raises
    KeyError and takes down the request the log line was meant to describe."""
    from observability.logging import fields

    assert fields(filename="x.pdf", pid="P1") == {"log_filename": "x.pdf", "pid": "P1"}

    # And end to end: an unresolvable input logs its filename without exploding.
    with ingestor.tracer.trace("t"), pytest.raises(Exception) as exc_info:
        ingestor.ingest(str(tmp_path / "does-not-exist.pdf"))
    assert "KeyError" not in type(exc_info.value).__name__


def test_a_broken_pdf_fails_as_unsupported_not_as_a_crash(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not really a pdf")
    resolved = ResolvedPID(pid=str(path), data=path.read_bytes(), source_path=path)

    config = Config(runs_dir=tmp_path / "r", artifacts_dir=tmp_path / "a")
    ctx = AdapterContext(
        config=config,
        store=ArtifactStore(config.artifacts_dir, config.fingerprint()),
        tracer=Tracer(config.runs_dir),
    )
    with pytest.raises(UnsupportedFormat, match="could not be opened"):
        NativePDFAdapter().parse(resolved, ctx)


# -- extraction -------------------------------------------------------------


def test_words_carry_text_layer_provenance_and_full_confidence(tmp_path, ingestor):
    path = _make_pdf(tmp_path / "doc.pdf", "ALPHA BRAVO")
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(path))

    words = document.pages[0].text_blocks
    assert [w.text for w in words][:2] == ["ALPHA", "BRAVO"]
    assert all(w.source is TextSource.TEXT_LAYER for w in words)
    # A text layer is exact by definition; anything less would misinform the delta engine's
    # confidence, which multiplies extraction confidence into its own.
    assert all(w.confidence == 1.0 for w in words)
    # Grouping is preserved so the understanding engine can regroup rather than guess.
    assert [w.word_index for w in words][:2] == [0, 1]
    assert len({w.line_index for w in words}) >= 1


@requires_samples
def test_normalised_coordinates_stay_in_range(ingestor):
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(PID_DRAWING))

    for page in document.pages:
        for block in page.text_blocks:
            assert 0.0 <= block.bbox.x0 <= block.bbox.x1 <= 1.0
            assert 0.0 <= block.bbox.y0 <= block.bbox.y1 <= 1.0


@requires_samples
def test_drawing_annotations_record_their_rotation(ingestor):
    """P&IDs set text vertically along pipe runs. Losing that would let the understanding
    engine merge a vertical label into the horizontal text beside it."""
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(PID_DRAWING))

    angles = {round(b.angle_deg) for p in document.pages for b in p.text_blocks}
    assert angles & {90, -90}, f"expected vertical text on a P&ID, saw angles {angles}"


@requires_samples
def test_real_domain_tags_survive_extraction(ingestor):
    """Extraction has to preserve the tokens the delta engine will match on."""
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(PID_DRAWING))

    words = {b.text for p in document.pages for b in p.text_blocks}
    assert "26-PIT-9087" in words  # instrument tag
    assert any(w.startswith("26-000001") for w in words)  # document reference


@requires_samples
def test_vectors_are_kept_as_regions_not_paths(ingestor):
    """~3,300 paths per sheet. Storing every point would inflate every cached artifact for
    geometry that is only ever aggregated per region."""
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(PID_DRAWING))

    vectors = document.pages[0].vectors
    assert len(vectors) > 1000
    assert all(not v.points for v in vectors)
    assert all(v.kind in {"line", "rect", "curve", "path"} for v in vectors)


@requires_samples
def test_table_cells_carry_their_own_geometry(ingestor):
    """Cells never become canonical objects -- their text is already extracted as text
    blocks, and duplicating it would report every change twice. What they contribute is
    location, so the understanding engine can attach row/col to the words inside them.
    Without per-cell boxes that attribution is impossible, and (row, col) is a stronger
    matching key than position: inserting a row shifts every cell below it, but "row 12,
    column 3" still identifies the same logical cell across revisions."""
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(DATASHEET))

    tables = [t for p in document.pages for t in p.tables]
    largest = max(tables, key=lambda t: len(t.cells))

    boxes = {tuple(c.bbox.to_list()) for c in largest.cells}
    assert len(boxes) == len(largest.cells), "every cell needs a distinct box"
    assert all(largest.bbox.contains(c.bbox, tolerance=1e-6) for c in largest.cells)

    # Empty cells are retained: a cell with no text still defines a location, and a word
    # appearing in a previously empty cell is exactly what we want attributed correctly.
    assert any(not c.text for c in largest.cells)
    # Merged cells are skipped rather than given a phantom box.
    row0 = [c.col for c in largest.cells if c.row == 0]
    assert row0 == sorted(row0)
    assert len(set(row0)) == len(row0)


# -- image regions and OCR gating -------------------------------------------


@requires_samples
def test_embedded_figures_are_flagged_for_ocr(ingestor):
    """The datasheet's package diagram carries pin numbers that exist only as pixels. A
    native PDF needing OCR is the case the format-level view of OCR would miss entirely."""
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(DATASHEET))

    images = [i for p in document.pages for i in p.images]
    flagged = [i for i in images if i.needs_ocr]

    assert len(images) > 50, "the datasheet is image-heavy"
    assert flagged, "no image region was staged for recognition"
    # The gate is structural: big enough to plausibly hold a label.
    assert all(i.area_fraction >= ingestor.config.ocr_min_image_area_fraction for i in flagged)
    assert any(i.area_fraction > 0.3 for i in flagged), "the package diagram should qualify"
    # Inline glyphs must not be sent for recognition.
    assert any(not i.needs_ocr for i in images)


@requires_samples
def test_image_regions_are_content_addressed(ingestor):
    """Hashing is what makes a logo repeated on twelve pages one recognition call."""
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(SAMPLES / "klm-piping-spec" / "klm-piping-spec_revA.pdf"))

    images = [i for p in document.pages for i in p.images]
    assert len(images) > 1
    assert len({i.content_hash for i in images}) == 1, "the same logo should hash identically"
    assert all(i.artifact_key for i in images)


def test_ocr_gate_is_configurable(tmp_path):
    """Thresholds are configuration, not constants buried at a call site."""
    config = Config(
        runs_dir=tmp_path / "runs",
        artifacts_dir=tmp_path / "artifacts",
        ocr_min_image_area_fraction=0.9,
    )
    assert config.ocr_min_image_area_fraction == 0.9
    assert config.fingerprint() != Config().fingerprint(), "the gate must invalidate caches"


# -- rasters and caching ----------------------------------------------------


@requires_samples
def test_page_rasters_are_cached_for_downstream_stages(ingestor):
    with ingestor.tracer.trace("t"):
        document = ingestor.ingest(str(PID_DRAWING))

    page = document.pages[0]
    assert page.raster_key
    assert ingestor.store.path_for(page.raster_key, ".png").exists()


def test_second_ingest_is_served_from_cache(tmp_path, ingestor):
    path = _make_pdf(tmp_path / "doc.pdf")

    with ingestor.tracer.trace("first") as first:
        ingestor.ingest(str(path))
    with ingestor.tracer.trace("second") as second:
        ingestor.ingest(str(path))

    def parse_span(trace):
        return next(s for s in trace.spans if s.name == "ingest.parse")

    assert parse_span(first).attributes["cached"] is False
    assert parse_span(second).attributes["cached"] is True


def test_ingest_is_traced_end_to_end(tmp_path, ingestor):
    path = _make_pdf(tmp_path / "doc.pdf")
    with ingestor.tracer.trace("run") as trace:
        ingestor.ingest(str(path))

    names = {s.name for s in trace.spans}
    assert {"ingest.resolve", "ingest.parse", "ingest.page"} <= names
    parse = next(s for s in trace.spans if s.name == "ingest.parse")
    assert parse.attributes["adapter"] == "NativePDFAdapter"
    assert parse.attributes["source_format"] == "native_pdf"


def test_raw_document_round_trips_through_the_cache(tmp_path, ingestor):
    """The cache stores JSON, so anything the adapter produces must survive the round trip."""
    path = _make_pdf(tmp_path / "doc.pdf", "ALPHA BRAVO CHARLIE")
    with ingestor.tracer.trace("first"):
        original = ingestor.ingest(str(path))
    with ingestor.tracer.trace("second"):
        restored = ingestor.ingest(str(path))

    assert restored.to_dict() == original.to_dict()
