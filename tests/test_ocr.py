"""OCR service: gating, tiling, coordinate composition, caching, failure handling.

Everything here runs against a fake client. The point is not to test the model -- it is to
test that we gate before spending, place recovered text correctly on the page, never
fabricate, and never silently swallow a failure.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from canonical.geometry import BBox
from canonical.raw import RawDocument, RawImage, RawPage, SourceFormat, TextSource
from config import Config
from llm.base import LLMClient, LLMError, LLMRequest, LLMResponse, LLMUnavailable
from observability.tracing import Tracer
from ocr.service import OCRLine, OCRService, _merge_overlapping, _tile
from store.artifacts import ArtifactStore


class FakeClient(LLMClient):
    """Returns scripted responses and counts calls."""

    def __init__(self, responses: list[str] | str = "", *, available: bool = True):
        self._responses = responses if isinstance(responses, list) else [responses]
        self._available = available
        self.calls: list[LLMRequest] = []

    @property
    def available(self) -> bool:
        return self._available

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        index = min(len(self.calls) - 1, len(self._responses) - 1)
        payload = self._responses[index]
        if isinstance(payload, Exception):
            raise payload
        return LLMResponse(text=payload, model="fake", input_tokens=10, output_tokens=5)


class RaisingClient(LLMClient):
    def __init__(self, error: Exception):
        self.error = error

    @property
    def available(self) -> bool:
        return True

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise self.error


def _lines_json(*entries) -> str:
    return json.dumps({"lines": [
        {"text": t, "bbox": list(b), "confidence": c} for t, b, c in entries
    ]})


def _image_bytes(width=200, height=100, *, ink=True) -> bytes:
    array = np.full((height, width), 255, dtype=np.uint8)
    if ink:
        array[20:40, 20:120] = 0
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def env(tmp_path):
    config = Config(runs_dir=tmp_path / "runs", artifacts_dir=tmp_path / "artifacts")
    return config, ArtifactStore(config.artifacts_dir, config.fingerprint()), Tracer(
        config.runs_dir
    )


def _document_with_region(store, *, bbox: BBox, payload: bytes, needs_ocr=True):
    key = store.key("image", "test", config_sensitive=False)
    store.put_bytes(key, payload)
    image = Image.open(io.BytesIO(payload))
    region = RawImage(
        bbox=bbox,
        artifact_key=key,
        width=image.width,
        height=image.height,
        content_hash="testhash",
        area_fraction=bbox.area,
        needs_ocr=needs_ocr,
    )
    page = RawPage(index=0, width_pt=600, height_pt=800, images=[region])
    return RawDocument(pid="P1", source_format=SourceFormat.NATIVE_PDF, pages=[page]), region


# -- gating -----------------------------------------------------------------


def test_blank_region_is_skipped_before_spending(env):
    """The content gate exists so we do not pay to be told a rule is a rule."""
    config, store, tracer = env
    document, _ = _document_with_region(
        store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes(ink=False)
    )
    client = FakeClient(_lines_json(("nope", [0, 0, 100, 100], 0.9)))

    with tracer.trace("t"):
        OCRService(config, store, tracer, client).enrich(document)

    assert client.calls == [], "a near-uniform region must not reach the model"
    assert not document.pages[0].text_blocks


def test_unflagged_regions_are_left_alone(env):
    config, store, tracer = env
    document, _ = _document_with_region(
        store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes(), needs_ocr=False
    )
    client = FakeClient(_lines_json(("x", [0, 0, 10, 10], 1.0)))

    with tracer.trace("t"):
        OCRService(config, store, tracer, client).enrich(document)

    assert client.calls == []


# -- coordinate composition -------------------------------------------------


def test_region_relative_geometry_is_mapped_onto_the_page(env):
    """A figure occupying the bottom-right quadrant must not report text at the origin."""
    config, store, tracer = env
    document, _ = _document_with_region(
        store, bbox=BBox(0.5, 0.5, 1.0, 1.0), payload=_image_bytes()
    )
    # Dead centre of the region, on the model's 0-1000 grid.
    client = FakeClient(_lines_json(("PIN", [400, 400, 600, 600], 0.9)))

    with tracer.trace("t"):
        OCRService(config, store, tracer, client).enrich(document)

    block = document.pages[0].text_blocks[0]
    assert block.text == "PIN"
    # Centre of the bottom-right quadrant is (0.75, 0.75) on the page.
    cx, cy = block.bbox.center
    assert cx == pytest.approx(0.75, abs=0.02)
    assert cy == pytest.approx(0.75, abs=0.02)


def test_tiles_compose_three_coordinate_frames_correctly(env):
    """Grid inside tile, tile inside region, region inside page. Getting the order wrong
    silently misplaces every OCR result on a scanned page."""
    config, store, tracer = env
    config = Config(
        runs_dir=config.runs_dir, artifacts_dir=config.artifacts_dir, ocr_max_tile_px=100
    )
    # 200x200 image in the top-left quadrant of the page -> tiled 2x2.
    document, _ = _document_with_region(
        store, bbox=BBox(0.0, 0.0, 0.5, 0.5), payload=_image_bytes(200, 200)
    )
    # Every tile reports one line filling itself.
    client = FakeClient(_lines_json(("X", [0, 0, 1000, 1000], 0.9)))

    with tracer.trace("t"):
        OCRService(config, store, tracer, client).enrich(document)

    assert len(client.calls) == 4, "a 200px image with a 100px tile limit is four tiles"
    blocks = document.pages[0].text_blocks
    # Each tile covers roughly a quarter of the region, which is a quarter of the top-left
    # quadrant of the page. Nothing may land outside that quadrant.
    for block in blocks:
        assert block.bbox.x1 <= 0.5 + 1e-6
        assert block.bbox.y1 <= 0.5 + 1e-6


def test_large_regions_are_tiled_and_small_ones_are_not():
    small = Image.new("L", (500, 400), 255)
    assert len(_tile(small, 1000, 0.08)) == 1

    large = Image.new("L", (3309, 2339), 255)
    tiles = _tile(large, 1000, 0.08)
    assert len(tiles) == 4 * 3
    # Fractional boxes must cover the whole image, or text falls in the gaps.
    assert min(t[1][0] for t in tiles) == pytest.approx(0.0)
    assert max(t[1][2] for t in tiles) == pytest.approx(1.0)


def test_overlap_duplicates_are_merged_but_repeats_are_kept():
    """P&IDs legitimately repeat 'NOTE 19' in many places; collapsing on text alone would
    delete real content."""
    duplicate_a = OCRLine("NOTE 19", BBox(0.10, 0.10, 0.20, 0.12), 0.8)
    duplicate_b = OCRLine("NOTE 19", BBox(0.11, 0.10, 0.21, 0.12), 0.9)
    elsewhere = OCRLine("NOTE 19", BBox(0.70, 0.70, 0.80, 0.72), 0.9)

    merged = _merge_overlapping([duplicate_a, duplicate_b, elsewhere])
    assert len(merged) == 2
    assert max(m.confidence for m in merged) == 0.9  # the better reading wins


# -- provenance and confidence ----------------------------------------------


def test_recovered_text_is_marked_as_ocr_with_its_confidence(env):
    """Downstream must be able to trust text-layer words more than recovered ones."""
    config, store, tracer = env
    document, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes())
    client = FakeClient(_lines_json(("26-PIT-9087", [100, 100, 300, 140], 0.62)))

    with tracer.trace("t"):
        OCRService(config, store, tracer, client).enrich(document)

    block = document.pages[0].text_blocks[0]
    assert block.source is TextSource.OCR
    assert block.confidence == pytest.approx(0.62)


def test_lines_are_split_into_words(env):
    """OCR output and text-layer output must be the same shape downstream."""
    config, store, tracer = env
    document, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes())
    client = FakeClient(_lines_json(("TO HAZ OPEN DRAIN", [0, 0, 1000, 50], 0.9)))

    with tracer.trace("t"):
        OCRService(config, store, tracer, client).enrich(document)

    blocks = document.pages[0].text_blocks
    assert [b.text for b in blocks] == ["TO", "HAZ", "OPEN", "DRAIN"]
    # Word boxes must advance across the line, not stack at the origin.
    assert blocks[0].bbox.x0 < blocks[-1].bbox.x0


# -- failure handling -------------------------------------------------------


def test_unparseable_json_fails_loudly_and_invents_nothing(env):
    config, store, tracer = env
    document, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes())
    client = FakeClient("I'm sorry, I can't read this image.")

    with tracer.trace("t") as trace:
        OCRService(config, store, tracer, client).enrich(document)

    assert not document.pages[0].text_blocks, "no text is correct; invented text is not"
    span = next(s for s in trace.spans if s.name == "ocr.region")
    assert span.attributes["status"] == "failed"
    assert "unparseable" in span.attributes["reason"]


def test_missing_credentials_are_reported_not_faked(env):
    config, store, tracer = env
    document, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes())

    with tracer.trace("t") as trace:
        OCRService(
            config, store, tracer, RaisingClient(LLMUnavailable("OPENAI_API_KEY is not set"))
        ).enrich(document)

    span = next(s for s in trace.spans if s.name == "ocr.region")
    assert span.attributes["status"] == "unavailable"
    assert not document.pages[0].text_blocks


def test_transient_failures_are_not_cached_as_emptiness(env):
    """Caching a timeout as 'this region has no text' would leave a permanent hole that the
    next run, with working credentials, would never fill."""
    config, store, tracer = env
    document, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes())

    with tracer.trace("t"):
        OCRService(config, store, tracer, RaisingClient(LLMError("timeout"))).enrich(document)

    # A working client afterwards must actually call the model.
    document2, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes())
    good = FakeClient(_lines_json(("RECOVERED", [0, 0, 100, 100], 0.9)))
    with tracer.trace("t"):
        OCRService(config, store, tracer, good).enrich(document2)

    assert good.calls, "the failure must not have been cached as a result"
    assert [b.text for b in document2.pages[0].text_blocks] == ["RECOVERED"]


def test_partial_tile_failure_still_returns_what_was_read(env):
    """A page where two of twelve tiles failed is mostly usable -- but the gap must be
    visible, because a change inside a failed tile will go unreported."""
    config, store, tracer = env
    config = Config(
        runs_dir=config.runs_dir, artifacts_dir=config.artifacts_dir, ocr_max_tile_px=100
    )
    document, _ = _document_with_region(
        store, bbox=BBox(0, 0, 1, 1), payload=_image_bytes(200, 200)
    )
    client = FakeClient(
        [
            _lines_json(("GOOD", [0, 0, 500, 500], 0.9)),
            "garbage not json",
            _lines_json(("ALSO", [0, 0, 500, 500], 0.9)),
            "garbage not json",
        ]
    )

    with tracer.trace("t") as trace:
        OCRService(config, store, tracer, client).enrich(document)

    texts = {b.text for b in document.pages[0].text_blocks}
    assert texts == {"GOOD", "ALSO"}
    span = next(s for s in trace.spans if s.name == "ocr.region")
    assert span.attributes["status"] == "recognised"
    assert "tiles failed" in (span.attributes["reason"] or "")


# -- caching ----------------------------------------------------------------


def test_results_are_cached_by_image_content(env):
    config, store, tracer = env
    payload = _image_bytes()
    client = FakeClient(_lines_json(("CACHED", [0, 0, 100, 100], 0.9)))
    service = OCRService(config, store, tracer, client)

    document1, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=payload)
    document2, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=payload)

    with tracer.trace("t"):
        service.enrich(document1)
        calls_after_first = len(client.calls)
        service.enrich(document2)

    assert len(client.calls) == calls_after_first, "identical pixels must not be re-read"
    assert [b.text for b in document2.pages[0].text_blocks] == ["CACHED"]


def test_tuning_a_threshold_does_not_invalidate_recognition(env):
    """OCR is the expensive stage. Its cache key covers the pixels, the model, the prompt
    and the tiling -- not unrelated matching thresholds."""
    config, store, tracer = env
    payload = _image_bytes()
    client = FakeClient(_lines_json(("STABLE", [0, 0, 100, 100], 0.9)))

    document1, _ = _document_with_region(store, bbox=BBox(0, 0, 1, 1), payload=payload)
    with tracer.trace("t"):
        OCRService(config, store, tracer, client).enrich(document1)
    calls = len(client.calls)

    retuned = Config(
        runs_dir=config.runs_dir,
        artifacts_dir=config.artifacts_dir,
        noise_floor=0.5,
        match_threshold=0.9,
    )
    store2 = ArtifactStore(retuned.artifacts_dir, retuned.fingerprint())
    document2, _ = _document_with_region(store2, bbox=BBox(0, 0, 1, 1), payload=payload)
    with tracer.trace("t"):
        OCRService(retuned, store2, tracer, client).enrich(document2)

    assert len(client.calls) == calls, "a threshold change must not re-bill vision calls"
