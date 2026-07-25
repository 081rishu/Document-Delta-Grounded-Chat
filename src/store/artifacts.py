"""Artifact store -- shared infrastructure, not a pipeline stage.

Every stage reads and writes here rather than passing large payloads around. It serves three
purposes that are all load-bearing for the assignment:

  1. "Parse once." Rasterising and OCR-ing a page is the slowest thing the pipeline does.
     Cached, a re-run is instant.
  2. Determinism. LLM and VLM responses are cached by input hash, so the structural delta is
     reproducible across runs and the eval harness measures *our* changes rather than model
     sampling noise.
  3. Cost. The vision-OCR path is billed per page. Cached, an eval run is free after the
     first pass -- which is what makes it practical to run the harness repeatedly.

Keys are `sha256(stage + input_hash + config_fingerprint)`. Including the config fingerprint
means changing a threshold invalidates exactly the caches that depended on it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


class ArtifactStore:
    def __init__(self, root: Path, config_fingerprint: str = "") -> None:
        self.root = Path(root)
        self.config_fingerprint = config_fingerprint
        self._hits = 0
        self._misses = 0

    # -- keying -------------------------------------------------------------

    def key(self, stage: str, input_hash: str, *, config_sensitive: bool = True) -> str:
        """Cache key for a stage output.

        `config_sensitive=False` is for payloads that cannot be affected by our settings --
        chiefly the raw bytes of a rendered page. Keeping those config-insensitive is what
        stops a threshold tweak from re-billing every vision-OCR call.
        """
        parts = [stage, input_hash]
        if config_sensitive:
            parts.append(self.config_fingerprint)
        digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:24]
        return f"{stage}/{digest}"

    def _path(self, key: str, suffix: str) -> Path:
        return self.root / f"{key}{suffix}"

    # -- json ---------------------------------------------------------------

    def get_json(self, key: str) -> Any | None:
        path = self._path(key, ".json")
        if not path.exists():
            self._misses += 1
            return None
        self._hits += 1
        return json.loads(path.read_text(encoding="utf-8"))

    def put_json(self, key: str, value: Any) -> str:
        path = self._path(key, ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Sorted keys so a cached artifact is byte-stable and diffable in review.
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        return key

    # -- bytes --------------------------------------------------------------

    def get_bytes(self, key: str, suffix: str = ".bin") -> bytes | None:
        path = self._path(key, suffix)
        if not path.exists():
            self._misses += 1
            return None
        self._hits += 1
        return path.read_bytes()

    def put_bytes(self, key: str, data: bytes, suffix: str = ".bin") -> str:
        path = self._path(key, suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def path_for(self, key: str, suffix: str) -> Path:
        return self._path(key, suffix)

    # -- memoisation --------------------------------------------------------

    def cached_json(self, stage: str, input_hash: str, producer: Callable[[], Any]) -> Any:
        """Return the cached artifact for this stage/input, computing it if absent."""
        key = self.key(stage, input_hash)
        hit = self.get_json(key)
        if hit is not None:
            return hit
        value = producer()
        self.put_json(key, value)
        return value

    # -- stats --------------------------------------------------------------

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self._hits, "misses": self._misses}

    def reset_stats(self) -> None:
        self._hits = 0
        self._misses = 0
