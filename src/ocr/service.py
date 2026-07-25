"""Shared OCR service: recovers text from image regions, whatever produced them.

The unit of work is an image region, not a document format. A scanned page and a figure
embedded in a born-digital PDF are the same problem, so they take the same path. Treating
OCR as something only the scanned adapter does would silently miss every label inside every
diagram -- the sample datasheet's package drawing carries its pin numbers as pixels, and
text extraction cannot see them.

Two gates, in order of cost:

  1. *Structural* (in the adapter): is the region big enough to plausibly hold a label?
  2. *Content* (here): does it contain enough ink to be worth reading?

Both decisions are recorded on the trace. A silently skipped region is indistinguishable
from a region containing nothing, and the difference matters when a change goes unreported.

On bounding boxes, stated plainly because it propagates: a vision model's geometry is
approximate. Text content is recovered well; the boxes drift. So OCR-derived blocks carry a
reduced confidence, and the delta engine leans on text similarity over spatial proximity in
proportion to that confidence. The scorecard reports native and scanned pairs separately so
the cost of this is visible rather than averaged away.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from canonical.geometry import BBox
from canonical.raw import RawDocument, RawImage, RawPage, RawTextBlock, TextSource
from config import Config
from llm.base import LLMClient, LLMError, LLMRequest, LLMUnavailable
from observability.logging import fields, get_logger
from observability.tracing import Tracer
from store.artifacts import ArtifactStore

logger = get_logger(__name__)

#: The model reports geometry on this grid, relative to the region, origin top-left.
#: An explicit integer grid gets far more consistent output than asking for floats.
_GRID = 1000

#: Bumped by hand when the prompt changes meaning, so stale cached answers are not reused.
PROMPT_VERSION = "ocr-v1"

_SYSTEM = (
    "You transcribe text from engineering documents: drawings, P&IDs, datasheets, "
    "specifications. You are precise and you never invent content."
)

_PROMPT = f"""Transcribe every piece of text visible in this image.

Return JSON only, in this exact shape:
{{"lines": [{{"text": "...", "bbox": [x0, y0, x1, y1], "confidence": 0.0}}]}}

Rules:
- bbox is on a 0-{_GRID} integer grid relative to this image, origin at the TOP-LEFT.
- confidence is your own certainty in the transcription, from 0.0 to 1.0.
- Transcribe exactly what is written, including tags, numbers, and units. Do not correct,
  expand, translate, or normalise anything.
- Keep each visual line as its own entry. Do not merge lines or reflow text.
- If a character is genuinely illegible, use "?" for it and lower the confidence.
- If the image contains no text at all, return {{"lines": []}}.
"""


@dataclass
class OCRLine:
    text: str
    bbox: BBox  # normalized to the *page*, not the region
    confidence: float


@dataclass
class OCRResult:
    """What happened to one image region. Recorded whether or not text was found."""

    status: str  # "recognised" | "skipped_low_ink" | "no_text" | "failed" | "unavailable"
    lines: list[OCRLine]
    reason: str | None = None
    ink_fraction: float | None = None

    @property
    def ok(self) -> bool:
        return self.status in {"recognised", "no_text"}


class OCRService:
    def __init__(
        self, config: Config, store: ArtifactStore, tracer: Tracer, client: LLMClient
    ) -> None:
        self.config = config
        self.store = store
        self.tracer = tracer
        self.client = client

    # -- public -------------------------------------------------------------

    def enrich(self, document: RawDocument) -> RawDocument:
        """Add OCR-derived text blocks to every image region worth reading.

        Returns a document whose text blocks come from two sources, distinguishable by
        `source` and `confidence`. Nothing downstream needs to know which adapter ran.
        """
        with self.tracer.span("ocr.enrich", pid=document.pid) as span:
            totals = {"regions": 0, "recognised": 0, "skipped": 0, "failed": 0, "lines": 0}

            for page in document.pages:
                for region in page.images:
                    if not region.needs_ocr:
                        continue
                    totals["regions"] += 1
                    result = self._recognise_region(region, page, document)
                    page.text_blocks.extend(
                        _to_text_blocks(result.lines, page, self.config.ocr_confidence_ceiling)
                    )

                    totals["lines"] += len(result.lines)
                    if result.status == "recognised":
                        totals["recognised"] += 1
                    elif result.status in {"failed", "unavailable"}:
                        totals["failed"] += 1
                    else:
                        totals["skipped"] += 1

            span.set(**totals)
            return document

    # -- one region ---------------------------------------------------------

    def _recognise_region(
        self, region: RawImage, page: RawPage, document: RawDocument
    ) -> OCRResult:
        with self.tracer.span(
            "ocr.region",
            page=page.index,
            area_fraction=region.area_fraction,
            content_hash=region.content_hash,
        ) as span:
            cached = self._cached_result(region)
            if cached is not None:
                span.set(status=cached.status, cached=True, lines=len(cached.lines))
                return cached

            payload = self._region_bytes(region)
            if payload is None:
                result = OCRResult("failed", [], reason="image pixels unavailable")
                span.set(status=result.status, reason=result.reason)
                return result

            result = self._run(region, payload)
            span.set(
                status=result.status,
                cached=False,
                lines=len(result.lines),
                ink_fraction=result.ink_fraction,
                reason=result.reason,
            )
            # Only durable outcomes are cached. A transient failure -- a timeout, a missing
            # key -- must not be baked in as "this region has no text", or the next run with
            # working credentials would silently keep the hole.
            if result.status in {"recognised", "no_text", "skipped_low_ink"}:
                self._store_result(region, result)
            return result

    def _run(self, region: RawImage, payload: bytes) -> OCRResult:
        try:
            image = Image.open(io.BytesIO(payload)).convert("L")
        except Exception as exc:
            return OCRResult("failed", [], reason=f"could not decode image: {exc}")

        ink = _ink_fraction(image)
        if ink < self.config.ocr_min_ink_fraction:
            # A near-uniform tile is a rule, a fill, or a spacer. Recognising it would cost
            # money to be told there is nothing there.
            return OCRResult("skipped_low_ink", [], reason="near-uniform region", ink_fraction=ink)

        tiles = _tile(image, self.config.ocr_max_tile_px, self.config.ocr_tile_overlap)
        lines: list[OCRLine] = []
        failures: list[str] = []

        for tile_image, tile_frac in tiles:
            recognised = self._recognise_tile(tile_image, region, tile_frac)
            if isinstance(recognised, str):
                failures.append(recognised)
                continue
            lines.extend(recognised)

        if failures and not lines:
            unavailable = any("unavailable" in f or "not set" in f for f in failures)
            return OCRResult(
                "unavailable" if unavailable else "failed",
                [],
                reason=failures[0],
                ink_fraction=ink,
            )

        merged = _merge_overlapping(lines)
        result = OCRResult(
            "recognised" if merged else "no_text", merged, ink_fraction=ink
        )
        if failures:
            # Partial success is still success, but the gap has to be visible: a tile that
            # failed is text we do not have, and a change inside it will go unreported.
            result.reason = f"{len(failures)} of {len(tiles)} tiles failed: {failures[0]}"
        return result

    def _recognise_tile(
        self, image: Image.Image, region: RawImage, tile_frac: tuple[float, float, float, float]
    ) -> list[OCRLine] | str:
        """One recognition call. Returns lines, or a reason string on failure."""
        request = LLMRequest(
            prompt=_PROMPT,
            system=_SYSTEM,
            images=(_to_png(image),),
            model=self.config.vlm_model,
            temperature=0.0,
            response_format="json",
            prompt_version=PROMPT_VERSION,
        )

        try:
            response = self.client.complete(request)
        except LLMUnavailable as exc:
            logger.warning("OCR unavailable", extra=fields(reason=str(exc)))
            return str(exc)
        except LLMError as exc:
            logger.error("OCR call failed", extra=fields(error=str(exc)))
            return str(exc)

        lines = _parse(response.text, region, tile_frac)
        if lines is None:
            return "model returned unparseable JSON"
        return lines

    # -- io -----------------------------------------------------------------

    def _region_bytes(self, region: RawImage) -> bytes | None:
        if not region.artifact_key:
            return None
        return self.store.get_bytes(region.artifact_key)

    def _result_key(self, region: RawImage) -> str | None:
        if not region.content_hash:
            return None
        # Keyed on the pixels, the model, and the prompt -- the only things that change the
        # answer. Not on the wider config, so tuning thresholds does not re-bill.
        return self.store.key(
            "ocr",
            f"{region.content_hash}:{self.config.vlm_model}:{PROMPT_VERSION}"
            f":{self.config.ocr_max_tile_px}:{self.config.ocr_tile_overlap}",
            config_sensitive=False,
        )

    def _cached_result(self, region: RawImage) -> OCRResult | None:
        key = self._result_key(region)
        if key is None:
            return None
        payload = self.store.get_json(key)
        if payload is None:
            return None
        return OCRResult(
            status=payload["status"],
            lines=[
                OCRLine(
                    text=line["text"],
                    bbox=BBox.from_list(line["bbox"]),
                    confidence=line["confidence"],
                )
                for line in payload.get("lines", [])
            ],
            reason=payload.get("reason"),
            ink_fraction=payload.get("ink_fraction"),
        )

    def _store_result(self, region: RawImage, result: OCRResult) -> None:
        key = self._result_key(region)
        if key is None:
            return
        self.store.put_json(
            key,
            {
                "status": result.status,
                "reason": result.reason,
                "ink_fraction": result.ink_fraction,
                "lines": [
                    {"text": ln.text, "bbox": ln.bbox.to_list(), "confidence": ln.confidence}
                    for ln in result.lines
                ],
            },
        )


# -- helpers ----------------------------------------------------------------


def _ink_fraction(image: Image.Image, threshold: int = 250) -> float:
    """Fraction of pixels darker than near-white. Cheap proxy for "is anything here"."""
    array = np.asarray(image, dtype=np.uint8)
    if array.size == 0:
        return 0.0
    return float((array < threshold).sum()) / float(array.size)


def _to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _tile(
    image: Image.Image, max_px: int, overlap: float
) -> list[tuple[Image.Image, tuple[float, float, float, float]]]:
    """Split a large region into overlapping tiles.

    Measured, not assumed: a full A3 P&ID at 200 DPI sent as one image came back with 136
    of roughly 1,470 words. A vision model asked to transcribe a dense page does not run
    out of tokens, it stops being exhaustive -- it samples. Tiles small enough that each
    holds a readable amount of text restore that.

    Returns each tile with its fractional box inside the source image, which is what lets
    a tile-local coordinate be mapped back to the page.
    """
    width, height = image.width, image.height
    if max_px <= 0 or (width <= max_px and height <= max_px):
        return [(image, (0.0, 0.0, 1.0, 1.0))]

    cols = max(1, math.ceil(width / max_px))
    rows = max(1, math.ceil(height / max_px))
    step_x, step_y = width / cols, height / rows
    pad_x, pad_y = step_x * overlap, step_y * overlap

    tiles: list[tuple[Image.Image, tuple[float, float, float, float]]] = []
    for row in range(rows):
        for col in range(cols):
            x0 = max(0.0, col * step_x - pad_x)
            y0 = max(0.0, row * step_y - pad_y)
            x1 = min(float(width), (col + 1) * step_x + pad_x)
            y1 = min(float(height), (row + 1) * step_y + pad_y)
            crop = image.crop((int(x0), int(y0), int(x1), int(y1)))
            tiles.append((crop, (x0 / width, y0 / height, x1 / width, y1 / height)))
    return tiles


def _merge_overlapping(lines: list[OCRLine], iou_threshold: float = 0.3) -> list[OCRLine]:
    """Drop duplicates produced by the tile overlap.

    Two detections are the same text if they read identically and their boxes overlap. The
    higher-confidence one wins. Text alone is not enough -- a P&ID legitimately repeats
    "NOTE 19" in a dozen places, and collapsing those would delete real content.
    """
    merged: list[OCRLine] = []
    for line in sorted(lines, key=lambda ln: ln.confidence, reverse=True):
        duplicate = any(
            kept.text == line.text and kept.bbox.iou(line.bbox) >= iou_threshold
            for kept in merged
        )
        if not duplicate:
            merged.append(line)
    return merged


def _parse(
    text: str, region: RawImage, tile_frac: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
) -> list[OCRLine] | None:
    """Parse the model's JSON and map its geometry into page coordinates.

    Returns None if the response cannot be understood at all. Individual malformed lines are
    dropped rather than failing the region -- one bad entry should not lose the other forty.
    """
    payload = _loads(text)
    if payload is None or not isinstance(payload, dict):
        return None

    raw_lines = payload.get("lines")
    if not isinstance(raw_lines, list):
        return None

    lines: list[OCRLine] = []
    for entry in raw_lines:
        if not isinstance(entry, dict):
            continue
        content = str(entry.get("text", "")).strip()
        if not content:
            continue
        bbox = _map_bbox(entry.get("bbox"), region, tile_frac)
        if bbox is None:
            continue
        confidence = entry.get("confidence", 0.7)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.7
        lines.append(OCRLine(content, bbox, max(0.0, min(1.0, confidence))))
    return lines


def _loads(text: str) -> Any:
    """Tolerate a model that wraps its JSON in prose or a code fence."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        _, _, candidate = candidate.partition("\n")
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return None


def _map_bbox(
    value: Any, region: RawImage, tile_frac: tuple[float, float, float, float]
) -> BBox | None:
    """Map a tile-relative grid box into normalized page coordinates.

    Three frames compose here, and getting the order wrong silently misplaces every OCR
    result: the model answers on a 0-1000 grid inside its tile; the tile occupies a
    fraction of the region; the region occupies a fraction of the page. This is also what
    makes an embedded figure and a full-page scan interchangeable -- the model always sees
    one image and answers in its own frame, and composition does the rest.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None

    lo_x, hi_x = sorted((x0, x1))
    lo_y, hi_y = sorted((y0, y1))
    if hi_x <= lo_x or hi_y <= lo_y:
        return None

    tx0, ty0, tx1, ty1 = tile_frac
    tile_w, tile_h = tx1 - tx0, ty1 - ty0

    def to_page(grid: float, tile_origin: float, tile_extent: float, axis: str) -> float:
        in_region = tile_origin + (grid / _GRID) * tile_extent
        if axis == "x":
            return region.bbox.x0 + in_region * region.bbox.width
        return region.bbox.y0 + in_region * region.bbox.height

    return BBox(
        max(0.0, min(1.0, to_page(lo_x, tx0, tile_w, "x"))),
        max(0.0, min(1.0, to_page(lo_y, ty0, tile_h, "y"))),
        max(0.0, min(1.0, to_page(hi_x, tx0, tile_w, "x"))),
        max(0.0, min(1.0, to_page(hi_y, ty0, tile_h, "y"))),
    )


def _to_text_blocks(
    lines: list[OCRLine], page: RawPage, confidence_ceiling: float = 1.0
) -> list[RawTextBlock]:
    """Split recognised lines into words, so OCR and text-layer output are the same shape.

    The understanding engine must not care where a word came from -- only how much to trust
    it. Word boxes within a line are apportioned by character count, which is approximate,
    but no worse than the line box it came from.

    The confidence ceiling is applied here rather than trusted from the model. A vision
    model's self-rating is not evidence -- ours returns 1.00 on lines it misreads -- and an
    uncapped 1.00 would make recovered text indistinguishable from a PDF text layer, so the
    noise floor that exists precisely for OCR would never apply to it.
    """
    blocks: list[RawTextBlock] = []
    # Continue numbering after the text layer so grouping indices stay unique on the page.
    base_block = max((b.block_index for b in page.text_blocks), default=-1) + 1

    for line_index, line in enumerate(lines):
        words = line.text.split()
        if not words:
            continue
        total_chars = sum(len(w) for w in words)
        cursor = line.bbox.x0
        span = line.bbox.width

        for word_index, word in enumerate(words):
            share = (len(word) / total_chars) if total_chars else 1.0 / len(words)
            end = min(line.bbox.x1, cursor + span * share)
            blocks.append(
                RawTextBlock(
                    text=word,
                    bbox=BBox(cursor, line.bbox.y0, max(end, cursor + 1e-6), line.bbox.y1),
                    source=TextSource.OCR,
                    confidence=min(line.confidence, confidence_ceiling),
                    block_index=base_block,
                    line_index=line_index,
                    word_index=word_index,
                )
            )
            cursor = end

    return blocks
