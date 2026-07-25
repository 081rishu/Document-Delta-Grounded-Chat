"""Deskew: correcting the rotation of a single scanned page.

Single-document preprocessing, which is why it lives in an adapter rather than in the
alignment engine. Aligning revision B *to* revision A is a two-document operation and
belongs downstream; straightening one page against its own text baselines does not.

Method: projection-profile variance. Rotate a downscaled binary image through a range of
candidate angles and sum ink per row. When the page is straight, text lines land in distinct
rows and the row-sum profile is spiky; when it is skewed, lines smear across rows and the
profile flattens. Variance of that profile therefore peaks at the correct angle.

Chosen over Hough-line detection because engineering drawings are full of long straight
lines -- pipe runs, borders, grid rules -- and Hough locks onto those rather than onto the
text baselines. Text is what OCR cares about, so text is what we straighten to.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

#: Work at roughly this width. Skew estimation does not need full resolution, and the cost
#: is quadratic in pixels across dozens of candidate angles.
_WORK_WIDTH = 800


def estimate_skew(image: Image.Image, max_angle: float = 3.0, step: float = 0.1) -> float:
    """Best rotation in degrees to straighten the page. Positive is counter-clockwise.

    The search range is deliberately narrow. Real scans are off by a fraction of a degree to
    a couple of degrees; searching further would let a drawing's long diagonals win over its
    text baselines and confidently return nonsense.
    """
    work = _prepare(image)
    if work is None:
        return 0.0

    best_angle, best_score = 0.0, -1.0
    angle = -max_angle
    while angle <= max_angle + 1e-9:
        score = _profile_variance(work, angle)
        if score > best_score:
            best_angle, best_score = angle, score
        angle += step

    return round(best_angle, 2)


def deskew(image: Image.Image, max_angle: float = 3.0) -> tuple[Image.Image, float]:
    """Straighten a page. Returns the corrected image and the angle applied."""
    angle = estimate_skew(image, max_angle=max_angle)
    if abs(angle) < 0.05:
        # Below this the correction is indistinguishable from resampling noise, and
        # rotating would soften the glyphs for nothing.
        return image, 0.0
    corrected = image.rotate(angle, resample=Image.BICUBIC, fillcolor=255, expand=False)
    return corrected, angle


def _prepare(image: Image.Image) -> np.ndarray | None:
    """Downscaled binary image: True where there is ink."""
    grey = image.convert("L")
    if grey.width < 50 or grey.height < 50:
        return None

    if grey.width > _WORK_WIDTH:
        scale = _WORK_WIDTH / grey.width
        grey = grey.resize((_WORK_WIDTH, max(1, int(grey.height * scale))), Image.BILINEAR)

    array = np.asarray(grey, dtype=np.uint8)
    # Otsu would be more principled, but scans of line drawings are close to bimodal
    # already and a fixed threshold avoids a dependency for no measurable gain.
    ink = array < 200
    return ink if ink.any() else None


def _profile_variance(ink: np.ndarray, angle: float) -> float:
    """Variance of the row-ink profile after rotating by `angle`."""
    if angle:
        rotated = np.asarray(
            Image.fromarray((ink * 255).astype(np.uint8)).rotate(
                angle, resample=Image.BILINEAR, fillcolor=0, expand=False
            ),
            dtype=np.uint8,
        )
        profile = (rotated > 127).sum(axis=1).astype(np.float64)
    else:
        profile = ink.sum(axis=1).astype(np.float64)

    return float(profile.var())
