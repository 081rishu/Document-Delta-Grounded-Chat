"""Stage 1: putting two revisions in the same coordinate frame.

Registration is inherently a *two-document* operation -- you align B to A -- which is why it
lives here and not in an adapter. An adapter only ever sees one document; the most it can do
is straighten a page against its own baselines, which is what deskew does.

Method: phase correlation between the two rendered pages. It recovers translation robustly
even when the pages differ in content, because it works on the whole-image frequency
spectrum rather than on features that a revision may have edited away.

What it deliberately does *not* estimate: rotation and scale. Both revisions are already
deskewed page by page, and both are normalised to [0, 1] of their own page, so residual
rotation is a fraction of a degree and scale is unity by construction. Estimating them
anyway would add parameters that can only be wrong.

Measured on the sample set, and worth stating rather than implying otherwise: the native
pair registers at exactly (0, 0), and the scanned pair at 3px by 2px on a 1655x1170 render
-- 0.002 in normalized units, an order of magnitude below the threshold at which a matched
object is called moved. Registration is close to a no-op on this data. It exists for the
case the assignment describes but our samples do not contain: a genuine photograph or scan
of a printout, where the offset is real.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

#: Work at roughly this width. Translation to a few pixels does not need full resolution.
_WORK_WIDTH = 900


@dataclass(frozen=True)
class Registration:
    """The transform that carries revision B's coordinates into revision A's frame."""

    dx: float = 0.0  # normalized page units
    dy: float = 0.0
    confidence: float = 1.0
    reason: str = "identity"

    @property
    def is_identity(self) -> bool:
        return self.dx == 0.0 and self.dy == 0.0

    def apply(self, x: float, y: float) -> tuple[float, float]:
        return x + self.dx, y + self.dy

    def describe(self) -> dict[str, float | str]:
        return {
            "dx": round(self.dx, 5),
            "dy": round(self.dy, 5),
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


def estimate(
    raster_a: bytes | None, raster_b: bytes | None, *, max_shift: float = 0.1
) -> Registration:
    """Estimate the shift from B to A.

    Refuses rather than guesses in three cases, because a wrong transform is worse than
    none: missing rasters, mismatched page shapes, and an implausibly large shift. That last
    guard matters most -- a large "shift" almost always means the two pages are not the same
    sheet, and silently translating everything by half a page would destroy the matching
    that would otherwise have discovered exactly that.
    """
    if raster_a is None or raster_b is None:
        return Registration(reason="no raster available")

    try:
        image_a = _load(raster_a)
        image_b = _load(raster_b)
    except Exception as exc:  # a broken raster must not fail the run
        return Registration(reason=f"could not decode raster: {exc}")

    if image_a.shape != image_b.shape:
        return Registration(reason="page shapes differ")
    if image_a.size == 0:
        return Registration(reason="empty raster")

    dx_px, dy_px, confidence = _phase_correlate(image_a, image_b)
    height, width = image_a.shape
    dx, dy = dx_px / width, dy_px / height

    if abs(dx) > max_shift or abs(dy) > max_shift:
        return Registration(
            confidence=confidence,
            reason=f"shift of ({dx:.3f}, {dy:.3f}) exceeds {max_shift}; likely not the same sheet",
        )

    return Registration(dx=dx, dy=dy, confidence=confidence, reason="phase correlation")


def _load(payload: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(payload)).convert("L")
    if image.width > _WORK_WIDTH:
        scale = _WORK_WIDTH / image.width
        image = image.resize((_WORK_WIDTH, max(1, int(image.height * scale))), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def _phase_correlate(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Translation of b relative to a, in pixels, with a confidence in [0, 1].

    Confidence is the correlation peak's height relative to the surrounding response. A
    sharp, isolated peak means one unambiguous alignment; a flat response means the estimate
    is noise and should not be trusted.
    """
    fa = np.fft.fft2(a - a.mean())
    fb = np.fft.fft2(b - b.mean())
    cross = fa * np.conj(fb)
    magnitude = np.abs(cross)
    cross = np.divide(cross, magnitude, out=np.zeros_like(cross), where=magnitude > 1e-9)

    response = np.fft.ifft2(cross).real
    peak_index = int(np.argmax(response))
    peak_y, peak_x = np.unravel_index(peak_index, response.shape)
    peak = float(response.flat[peak_index])

    height, width = response.shape
    dy = peak_y - height if peak_y > height // 2 else peak_y
    dx = peak_x - width if peak_x > width // 2 else peak_x

    background = float(response.std()) or 1e-9
    confidence = float(min(1.0, max(0.0, (peak - response.mean()) / (background * 12.0))))

    # Sign, verified empirically rather than reasoned about: the cross-power peak of
    # (a, b) sits at the displacement that carries b onto a. That is already the transform
    # we want, so it is returned as-is. Negating it -- the intuitive reading -- moves
    # revision B's coordinates the wrong way and makes registration actively harmful.
    return float(dx), float(dy), confidence
