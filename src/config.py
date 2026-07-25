"""Configuration. Everything tunable lives here; nothing is hardcoded at a call site.

Two things this file is load-bearing for beyond the obvious:

  * `Config.fingerprint()` feeds artifact cache keys. Change a threshold and the caches that
    depended on it are invalidated, while unrelated caches (expensive OCR, say) survive.
    Without this you spend an hour debugging a stale artifact.
  * Only the *behavioural* fields participate in the fingerprint. Paths and credentials do
    not -- moving the runs directory should not invalidate a cache.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from canonical.ids import hash_json

#: Loaded in order; later files do NOT override earlier ones, and neither overrides a
#: variable already set in the real environment. So: shell beats .env.local beats .env.
#: `.env.local` is the conventional place for a developer's own credentials and is
#: gitignored, as is `.env` itself. Only `.env.example` is committed.
_ENV_FILES = (".env.local", ".env")


def load_env_files(root: Path | None = None) -> list[Path]:
    """Read KEY=VALUE pairs from the env files into os.environ.

    A deliberately small reader rather than a dependency: it handles comments, blank lines,
    `export` prefixes, and quoted values, which is the whole of what these files contain.

    Never overrides an existing variable. That matters for CI and for `make eval`, where an
    explicitly exported key must win over whatever happens to be on disk.
    """
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    loaded: list[Path] = []

    for name in _ENV_FILES:
        path = base / name
        if not path.exists():
            continue
        loaded.append(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[len("export ") :].strip()
            key, sep, value = stripped.partition("=")
            if not sep:
                continue
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value

    return loaded


# Import-time so that `Config()` anywhere sees the same environment. Idempotent, and it
# never clobbers a real variable, so importing config cannot change behaviour for a caller
# that set its own.
load_env_files()


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    # -- providers ----------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    vlm_model: str = field(default_factory=lambda: _env("VLM_MODEL", "gpt-4o-mini"))
    # A stronger model than the one under test, deliberately. The judge's job is to catch
    # answers that are fluent and wrong, and grading a model with its own equal invites
    # exactly the errors it should be finding. Also kept separate from `llm_model` so the
    # grader can be changed without changing the system being graded.
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", "gpt-4o"))

    # -- paths (excluded from the fingerprint) ------------------------------
    runs_dir: Path = field(default_factory=lambda: Path(_env("RUNS_DIR", "runs")))
    artifacts_dir: Path = field(default_factory=lambda: Path(_env("ARTIFACTS_DIR", ".artifacts")))
    samples_dir: Path = field(default_factory=lambda: Path(_env("SAMPLES_DIR", "data/samples")))

    # -- ingestion ----------------------------------------------------------
    render_dpi: int = 200
    # A PDF page with fewer extractable characters than this is treated as scanned. Set low
    # deliberately: a native page with a stray "1" of text is rare, but a scanned page that
    # went through someone else's OCR often carries a little junk text.
    native_text_min_chars: int = 20
    # Extract tables. Cheap on prose documents, pointless on dense drawings.
    extract_tables: bool = True

    # -- ocr gating ---------------------------------------------------------
    # An embedded image smaller than this fraction of the page is not sent for recognition.
    # Tuned against the sample set: below ~1% the images are inline glyphs (circled
    # numerals, maths symbols) and rules, while the figures that actually carry labels --
    # a package diagram with pin numbers, formula strips -- are all above it.
    ocr_min_image_area_fraction: float = 0.01
    # An image region whose pixels are this uniform carries no text worth recovering.
    # Applied by the OCR service, which unlike the adapter has the decoded pixels.
    ocr_min_ink_fraction: float = 0.002
    # Longest edge, in pixels, of a region sent for recognition in one call. Anything
    # larger is tiled. Measured, not guessed: a full A3 P&ID at 200 DPI (3309x2339) sent
    # as a single image returned 136 of ~1,470 words -- the model samples a dense page
    # rather than transcribing it. Tiling trades calls for recall.
    ocr_max_tile_px: int = 1000
    # Tiles overlap by this fraction so a word straddling a seam is caught whole by at
    # least one tile. Duplicates from the overlap are merged afterwards.
    ocr_tile_overlap: float = 0.08

    # -- understanding ------------------------------------------------------
    # A horizontal gap wider than this many ems ends a text run. Around 1.2 keeps ordinary
    # word spacing together while separating the deliberately spaced labels on a drawing --
    # one rule that yields line-per-object on prose and label-per-object on a P&ID, with no
    # branch on document kind.
    assembly_gap_ratio: float = 1.2
    # A page reads as a drawing when its text does not align to a left margin. Measured
    # across the sample set: the native P&ID scores 0.09 and the *scanned* one 0.18, while
    # prose pages score 0.36 to 0.81. Deliberately not vector count -- a scan has no vector
    # layer, so counting paths would classify every scanned drawing as prose, which is the
    # assignment's own "scanned as-built supersedes a drawing" case failing silently.
    drawing_align_max: float = 0.25
    # ...except where tables dominate. A dense table also scatters text (cells sit in
    # columns, not at a margin), so a heavily tabular page is never a drawing.
    drawing_max_table_coverage: float = 0.4
    # Font size relative to the page median above which a run reads as a heading.
    heading_font_ratio: float = 1.25

    # -- alignment ----------------------------------------------------------
    # Weights for the object correspondence score. Must sum to 1.0.
    weight_text: float = 0.6
    weight_spatial: float = 0.3
    weight_type: float = 0.1
    # Below this, two objects are not considered the same object at all.
    match_threshold: float = 0.55
    # Centre displacement beyond which a pair is rejected outright, however alike the text.
    # Revisions relocate labels; they do not teleport them across a sheet. Needed because
    # confidence reweighting makes matching text-dominant on OCR content, and a short string
    # like "NOTE" then matches an identical one anywhere on the page -- measured on the
    # scanned pair, median displacement of accepted "moves" was 12% of the sheet and the
    # worst was 94%. Generous relative to real moves, which are local.
    max_match_displacement: float = 0.35
    # Below this, two pages are not the same sheet. Deliberately low: two revisions of a
    # sheet can differ a lot and still be the same sheet, and a missed page match strands
    # every object on it as a wholesale add plus remove.
    page_match_threshold: float = 0.25
    # Candidate generation. Comparing every object against every other is quadratic in
    # string similarity, which is the expensive part; blocking keeps a 700-object sheet
    # tractable without discarding plausible pairs.
    block_radius: float = 0.08
    block_max_candidates: int = 60
    # Tokens appearing in more than this fraction of a page's objects are too common to
    # narrow anything down -- on a P&ID, "26" is on half the sheet.
    block_common_token_fraction: float = 0.05
    # Centre displacement (normalized page units) above which a matched pair is MOVED.
    move_threshold: float = 0.02
    # Text similarity above which a difference is treated as extraction noise rather than a
    # real modification. The single most important knob on the scanned path: without it,
    # OCR jitter reports every object on the page as changed.
    #
    # Applied ONLY to content we did not extract exactly -- see `exact_extraction_confidence`.
    # A flat floor would be a bug: a one-character edit inside a fifty-character sentence
    # scores ~0.98 similarity, so a uniform 0.95 threshold would silently swallow real
    # changes in prose while doing its job on scans.
    noise_floor: float = 0.95
    # At or above this extraction confidence the text is exact (a PDF text layer), so any
    # difference at all is a real change and the noise floor does not apply.
    exact_extraction_confidence: float = 0.95
    # Ceiling on confidence for OCR-recovered text, whatever the model claims. Measured:
    # asked to rate itself, the vision model returned exactly 1.00 on all seven lines of
    # the datasheet's package diagram -- including the line it misread ("1PIN MARK" as
    # "/ PIN MARK"). Self-assessment is not evidence, and without this cap recovered text
    # would be treated as exact, skipping the noise floor entirely.
    ocr_confidence_ceiling: float = 0.85
    # Relative change in a region's vector-path count above which its geometry is reported
    # as modified. Small differences are re-rendering artifacts, not redrawn pipework.
    geometry_change_tolerance: float = 0.02

    # -- retrieval ----------------------------------------------------------
    retrieval_top_k: int = 12
    # Answers below this retrieval score refuse rather than guess.
    retrieval_min_score: float = 0.1

    # -- llm ----------------------------------------------------------------
    llm_temperature: float = 0.0
    llm_max_retries: int = 3
    llm_timeout_s: float = 60.0

    @classmethod
    def load(cls) -> Config:
        """Build from environment, with float overrides for the tuning knobs."""
        base = cls()
        overrides = {
            f.name: _env_float(f.name.upper(), getattr(base, f.name))
            for f in fields(cls)
            if f.type == "float"
        }
        return cls(**{**{f.name: getattr(base, f.name) for f in fields(cls)}, **overrides})

    def fingerprint(self) -> str:
        """Hash of the behavioural settings only -- feeds artifact cache keys."""
        excluded = {"runs_dir", "artifacts_dir", "samples_dir"}
        payload = {k: v for k, v in asdict(self).items() if k not in excluded}
        return hash_json(payload)

    def validate(self) -> None:
        total = self.weight_text + self.weight_spatial + self.weight_type
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"alignment weights must sum to 1.0, got {total}")
        if not 0.0 <= self.match_threshold <= 1.0:
            raise ValueError(f"match_threshold out of range: {self.match_threshold}")
        if not 0.0 <= self.noise_floor <= 1.0:
            raise ValueError(f"noise_floor out of range: {self.noise_floor}")
