"""Contracts the rest of the pipeline is built on.

These tests are cheap and they guard the invariants that are expensive to discover later:
coordinate convention, id stability, cache-key sensitivity, and the adapter seam.
"""

from __future__ import annotations

import json

import pytest

from canonical.geometry import BBox
from canonical.ids import content_id, normalize_text
from canonical.model import (
    CanonicalDocument,
    CanonicalObject,
    ObjectType,
    Page,
    Region,
    RegionType,
)
from canonical.raw import RawDocument, RawPage, RawTextBlock, SourceFormat, TextSource
from config import Config
from ingest.base import UnsupportedFormat, registry
from ingest.dwg import DWGAdapter
from ingest.pid import ManifestPIDResolver, PathPIDResolver, PIDNotFound, ResolvedPID
from observability.pricing import PriceTable
from observability.tracing import Tracer
from store.artifacts import ArtifactStore

# -- geometry ---------------------------------------------------------------


def test_pdf_points_flip_to_top_left_origin():
    """PDF space is bottom-left origin; our convention is top-left. A box at the bottom of
    a PDF page must land at the bottom (high y) in normalized space."""
    box = BBox.from_pdf_points(0, 0, 100, 50, page_w=200, page_h=100)
    assert box.y0 == pytest.approx(0.5)
    assert box.y1 == pytest.approx(1.0)


def test_normalization_makes_resolutions_comparable():
    """The whole point of normalized coordinates: the same region on the same page at two
    different resolutions must produce the same bbox."""
    native = BBox.from_points(100, 50, 200, 100, page_w=800, page_h=600)
    scanned = BBox.from_points(300, 150, 600, 300, page_w=2400, page_h=1800)
    assert native.to_list() == pytest.approx(scanned.to_list())


def test_iou_and_containment():
    a = BBox(0.0, 0.0, 0.5, 0.5)
    assert a.iou(BBox(0.0, 0.0, 0.5, 0.5)) == pytest.approx(1.0)
    assert a.iou(BBox(0.6, 0.6, 0.9, 0.9)) == 0.0
    assert a.contains(BBox(0.1, 0.1, 0.2, 0.2))
    assert not a.contains(BBox(0.4, 0.4, 0.6, 0.6))


def test_degenerate_bbox_rejected():
    with pytest.raises(ValueError):
        BBox(0.5, 0.0, 0.1, 1.0)


# -- ids --------------------------------------------------------------------


def test_ids_are_stable_and_separator_safe():
    assert content_id("obj", "a", "b") == content_id("obj", "a", "b")
    # Naive concatenation would collide these two.
    assert content_id("obj", "ab", "c") != content_id("obj", "a", "bc")


def test_normalize_text_folds_noise_but_keeps_meaning():
    assert normalize_text("  Pump   P-101 \n") == "pump p-101"
    # Digits and punctuation are load-bearing in a dimension; they must survive.
    assert normalize_text("12.5") != normalize_text("12,5")


# -- config -----------------------------------------------------------------


def test_alignment_weights_must_sum_to_one():
    Config().validate()
    with pytest.raises(ValueError, match="weights must sum"):
        Config(weight_text=0.9, weight_spatial=0.9, weight_type=0.1).validate()


def test_fingerprint_tracks_behaviour_not_paths(tmp_path):
    base = Config()
    assert base.fingerprint() == Config().fingerprint()
    # A threshold change must invalidate caches...
    assert Config(noise_floor=0.5).fingerprint() != base.fingerprint()
    # ...but moving the output directory must not.
    assert Config(runs_dir=tmp_path).fingerprint() == base.fingerprint()


# -- artifact store ---------------------------------------------------------


def test_cache_key_is_config_sensitive_by_default(tmp_path):
    a = ArtifactStore(tmp_path, config_fingerprint="cfg-a")
    b = ArtifactStore(tmp_path, config_fingerprint="cfg-b")
    assert a.key("ocr", "h1") != b.key("ocr", "h1")
    # Opt-out for payloads our settings cannot affect, so expensive OCR is not re-billed
    # every time a threshold moves.
    assert a.key("raster", "h1", config_sensitive=False) == b.key(
        "raster", "h1", config_sensitive=False
    )


def test_cached_json_computes_once(tmp_path):
    store = ArtifactStore(tmp_path, config_fingerprint="cfg")
    calls = []

    def producer():
        calls.append(1)
        return {"value": 42}

    assert store.cached_json("stage", "input", producer) == {"value": 42}
    assert store.cached_json("stage", "input", producer) == {"value": 42}
    assert len(calls) == 1
    assert store.stats["hits"] == 1


# -- tracing ----------------------------------------------------------------


def test_trace_writes_spans_and_index(tmp_path):
    tracer = Tracer(tmp_path)
    with tracer.trace("delta_run", pid_a="A", pid_b="B") as trace:
        with tracer.span("ingest") as span:
            span.set(pages=3)
        with tracer.span("llm") as span:
            tracer.record_llm(
                span,
                model="gpt-4o-mini",
                prompt="hello",
                response="world",
                input_tokens=1000,
                output_tokens=500,
            )
        trace_id = trace.trace_id

    lines = (tmp_path / f"{trace_id}.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    spans = [r for r in records if r["kind"] == "span"]
    summary = next(r for r in records if r["kind"] == "trace")

    assert {s["name"] for s in spans} == {"ingest", "llm"}
    assert all(s["duration_ms"] is not None for s in spans)
    assert summary["status"] == "ok"
    assert summary["total_tokens"] == 1500
    assert summary["total_cost_usd"] > 0
    assert "ingest" in summary["stage_timings_ms"]
    assert (tmp_path / "index.jsonl").exists()


def test_failures_are_recorded_not_swallowed(tmp_path):
    tracer = Tracer(tmp_path)
    with pytest.raises(RuntimeError), tracer.trace("failing") as trace:
        trace_id = trace.trace_id
        with tracer.span("ingest"):
            raise RuntimeError("bad OCR")

    lines = (tmp_path / f"{trace_id}.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    span = next(r for r in records if r["kind"] == "span")
    summary = next(r for r in records if r["kind"] == "trace")
    assert span["status"] == "error"
    assert span["error"]["message"] == "bad OCR"
    assert summary["status"] == "error"


def test_span_outside_a_trace_does_not_explode(tmp_path):
    """Tracing must never be the reason the pipeline fails."""
    tracer = Tracer(tmp_path)
    with tracer.span("orphan") as span:
        span.set(x=1)


def test_unknown_model_costs_none_not_zero():
    table = PriceTable()
    assert table.estimate("some-unreleased-model", 100, 100) is None
    assert table.estimate("gpt-4o-mini-2024-07-18", 1_000_000, 0).input_usd == pytest.approx(0.15)


# -- the adapter seam -------------------------------------------------------


def test_dwg_stub_is_registered_and_claims_dwg():
    """§03A: the seam must be real. The DWG adapter participates in detection..."""
    assert DWGAdapter in registry.adapters
    resolved = ResolvedPID(pid="X", data=b"AC1032" + b"\x00" * 32)
    assert DWGAdapter.can_handle(resolved)
    assert registry.select(resolved).source_format is SourceFormat.DWG


def test_dwg_stub_fails_with_an_actionable_error():
    """...and fails specifically, rather than being absent or returning nothing."""
    adapter = DWGAdapter()
    with pytest.raises(UnsupportedFormat, match="ODAFileConverter"):
        adapter.parse(ResolvedPID(pid="X", data=b"AC1032"), ctx=None)


def test_unclaimed_input_names_the_registered_adapters():
    with pytest.raises(UnsupportedFormat, match="DWGAdapter"):
        registry.select(ResolvedPID(pid="X", data=b"not-a-known-format"))


# -- PID resolution ---------------------------------------------------------


def test_manifest_resolver_reads_bytes_and_metadata(tmp_path):
    (tmp_path / "rev_a.pdf").write_bytes(b"%PDF-1.7 fake")
    (tmp_path / "pids.json").write_text(
        json.dumps(
            {
                "pids": {
                    "DRW-1042-RA": {
                        "path": "rev_a.pdf",
                        "revision_label": "A",
                        "metadata": {"provenance": "test"},
                    }
                }
            }
        )
    )
    resolved = ManifestPIDResolver(tmp_path / "pids.json").resolve("DRW-1042-RA")
    assert resolved.revision_label == "A"
    assert resolved.data == b"%PDF-1.7 fake"
    assert resolved.metadata["provenance"] == "test"
    assert "content_hash" in resolved.describe()
    assert "data" not in resolved.describe()  # bytes never land in a trace


def test_unknown_pid_lists_what_is_available(tmp_path):
    (tmp_path / "pids.json").write_text(json.dumps({"pids": {"KNOWN-1": {"path": "x.pdf"}}}))
    with pytest.raises(PIDNotFound, match="KNOWN-1"):
        ManifestPIDResolver(tmp_path / "pids.json").resolve("MISSING")


def test_path_resolver_handles_ad_hoc_files(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.7")
    assert PathPIDResolver().resolve(str(path)).suffix == ".pdf"


# -- representations round-trip --------------------------------------------


def test_raw_document_round_trips():
    doc = RawDocument(
        pid="P1",
        source_format=SourceFormat.NATIVE_PDF,
        revision_label="A",
        pages=[
            RawPage(
                index=0,
                width_pt=612,
                height_pt=792,
                text_blocks=[
                    RawTextBlock(
                        text="NOTE 1",
                        bbox=BBox(0.1, 0.1, 0.3, 0.15),
                        source=TextSource.TEXT_LAYER,
                    )
                ],
            )
        ],
    )
    assert RawDocument.from_dict(doc.to_dict()).to_dict() == doc.to_dict()


def test_canonical_document_round_trips_and_locates_objects():
    obj = CanonicalObject(
        id="obj_1",
        type=ObjectType.DIMENSION,
        bbox=BBox(0.4, 0.4, 0.5, 0.45),
        content='12.5"',
        attributes={"value": 12.5},
        confidence=0.9,
    )
    doc = CanonicalDocument(
        pid="P1",
        source_format=SourceFormat.SCANNED_PDF,
        pages=[
            Page(
                index=0,
                width_pt=612,
                height_pt=792,
                label="A-101",
                regions=[
                    Region(
                        id="reg_1",
                        type=RegionType.DRAWING_AREA,
                        bbox=BBox(0.0, 0.0, 1.0, 1.0),
                        objects=[obj],
                    )
                ],
            )
        ],
    )
    assert CanonicalDocument.from_dict(doc.to_dict()).to_dict() == doc.to_dict()
    assert doc.object_count() == 1
    page, region, found = doc.find_object("obj_1")
    assert page.display_label == "A-101"
    assert region.type is RegionType.DRAWING_AREA
    assert found.attributes["value"] == 12.5
    assert doc.find_object("nope") is None
