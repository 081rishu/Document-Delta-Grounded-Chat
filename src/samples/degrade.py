"""Turning a native PDF into a synthetic scanned PDF.

This is the honest weak point of the sample set and is labelled as such in the README: the
degradation is *modelled*, not observed, so the scanned-path numbers measure robustness to
the noise we chose to simulate. A real scan would bring artifacts we have not thought of --
which is exactly why the failure section says so rather than claiming scanner-grade
validation.

The model covers the four things that actually break OCR on scanned drawings:
  * skew -- paper never sits square on the glass, and it is what makes naive pixel diffing
    useless
  * uneven illumination -- a brightness gradient across the page, from platen lighting
  * blur and sensor noise -- optical softness plus grain
  * JPEG artifacts -- almost every scanner pipeline lossily compresses

Ground truth coordinates stay in the *original* frame. The pipeline is expected to register
the two revisions and report changes in a consistent frame; grading against pre-rotated
boxes would quietly excuse it from doing that.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class DegradationProfile:
    """One scanner's worth of imperfection."""

    name: str
    max_skew_deg: float
    blur_radius: float
    noise_sigma: float
    jpeg_quality: int
    illumination_strength: float  # 0 = perfectly even lighting
    dpi: int = 200

    def describe(self) -> dict[str, float | str | int]:
        return {
            "profile": self.name,
            "max_skew_deg": self.max_skew_deg,
            "blur_radius": self.blur_radius,
            "noise_sigma": self.noise_sigma,
            "jpeg_quality": self.jpeg_quality,
            "illumination_strength": self.illumination_strength,
            "dpi": self.dpi,
        }


#: A competent office scanner on a good day. The default: it is the realistic case, and it
#: keeps the headline scanned-path numbers honest rather than pessimistic.
LIGHT = DegradationProfile(
    name="light",
    max_skew_deg=0.4,
    blur_radius=0.4,
    noise_sigma=4.0,
    jpeg_quality=85,
    illumination_strength=0.06,
)

#: A phone photograph of a printout. Used to show degradation sensitivity in the scorecard.
HEAVY = DegradationProfile(
    name="heavy",
    max_skew_deg=1.6,
    blur_radius=1.0,
    noise_sigma=12.0,
    jpeg_quality=55,
    illumination_strength=0.22,
)

PROFILES = {"light": LIGHT, "heavy": HEAVY}


def degrade_pdf(
    src_path: Path,
    out_path: Path,
    profile: DegradationProfile = LIGHT,
    seed: int = 20260725,
) -> dict[str, object]:
    """Render, degrade, and reassemble as an image-only PDF with no text layer.

    The result genuinely has no extractable text -- which is what makes it a real test of
    the scanned path rather than a native PDF wearing a costume.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    src = fitz.open(str(src_path))
    out = fitz.open()
    skews: list[float] = []

    try:
        for page in src:
            pixmap = page.get_pixmap(dpi=profile.dpi, colorspace=fitz.csGRAY)
            image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)

            skew = rng.uniform(-profile.max_skew_deg, profile.max_skew_deg)
            skews.append(round(skew, 3))
            image = _apply(image, skew, profile, np_rng)

            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=profile.jpeg_quality)

            new_page = out.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=buffer.getvalue())

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.save(str(out_path))
    finally:
        src.close()
        out.close()

    return {**profile.describe(), "skew_per_page_deg": skews, "seed": seed}


def _apply(
    image: Image.Image,
    skew_deg: float,
    profile: DegradationProfile,
    np_rng: np.random.Generator,
) -> Image.Image:
    # Skew first, on the clean image: rotating after adding noise would smear the grain in a
    # way real sensors do not.
    if skew_deg:
        image = image.rotate(skew_deg, resample=Image.BICUBIC, fillcolor=255, expand=False)

    array = np.asarray(image, dtype=np.float32)

    if profile.illumination_strength > 0:
        array *= _illumination(array.shape, profile.illumination_strength)

    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))

    if profile.blur_radius > 0:
        image = image.filter(ImageFilter.GaussianBlur(profile.blur_radius))

    if profile.noise_sigma > 0:
        noisy = np.asarray(image, dtype=np.float32) + np_rng.normal(
            0.0, profile.noise_sigma, size=(image.height, image.width)
        )
        image = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))

    return image


def _illumination(shape: tuple[int, int], strength: float) -> np.ndarray:
    """A smooth diagonal brightness gradient, as from off-centre platen lighting."""
    height, width = shape
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    gradient = (xs + ys) / 2.0
    return 1.0 - strength * gradient


def has_text_layer(path: Path, min_chars: int = 20) -> bool:
    """Sanity check that a 'scanned' document really is text-free."""
    with fitz.open(str(path)) as doc:
        return sum(len(page.get_text("text").strip()) for page in doc) >= min_chars
