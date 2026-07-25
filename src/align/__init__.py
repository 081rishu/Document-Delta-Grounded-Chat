"""Alignment: registration, then correspondence. Matching, not diffing."""

from align.engine import Alignment, AlignmentEngine, PageAlignment
from align.matching import ObjectMatch, ObjectRef, PageMatch
from align.registration import Registration

__all__ = [
    "Alignment",
    "AlignmentEngine",
    "ObjectMatch",
    "ObjectRef",
    "PageAlignment",
    "PageMatch",
    "Registration",
]
