"""Content-derived identifiers.

Ids are a hash of what a thing *is*, not the order it happened to be extracted in. Two
consequences we rely on later:

  * Re-running the pipeline on the same input produces the same ids, so traces, cached
    artifacts, and delta reports stay comparable across runs.
  * An object that did not change between revision A and revision B gets the *same* id in
    both. That is a debugging aid and a cheap correctness signal for the alignment engine --
    it is deliberately NOT used as the matching mechanism, because it only ever catches
    exact matches, and the interesting cases are the near-matches.
"""

from __future__ import annotations

import hashlib
import re


def content_id(prefix: str, *parts: object, length: int = 12) -> str:
    """Stable short id: `prefix_<hash>`.

    Parts are stringified and joined with a separator that cannot appear in the normalized
    text, so ("ab", "c") and ("a", "bc") do not collide.
    """
    payload = "\x1f".join(str(p) for p in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def hash_bytes(data: bytes, length: int = 16) -> str:
    return hashlib.sha256(data).hexdigest()[:length]


def hash_json(obj: object, length: int = 16) -> str:
    """Hash of a JSON-serialisable object, key order independent."""
    import json

    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Canonical form of a text string for id-ing and comparison.

    Deliberately conservative: case and whitespace are noise in every document we handle,
    but punctuation and digits are load-bearing (a dimension changing from 12.5 to 12,5 is
    not something we want to normalize away).
    """
    return _WHITESPACE.sub(" ", text).strip().lower()
