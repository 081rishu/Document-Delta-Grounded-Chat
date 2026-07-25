"""Core delta vocabulary.

Lives here rather than inside the engine because ground truth, the report, the eval harness,
and the chat layer all speak it. Defining it once keeps the labels in `eval/datasets/` and
the labels the engine emits from drifting apart -- which would make the scorecard measure
naming rather than accuracy.
"""

from __future__ import annotations

from enum import Enum


class ChangeType(str, Enum):
    ADDED = "added"  # present in B, absent in A
    REMOVED = "removed"  # present in A, absent in B
    MODIFIED = "modified"  # matched across revisions, content differs
    MOVED = "moved"  # matched across revisions, content identical, position differs
    UNCHANGED = "unchanged"  # matched, identical. Not reported; used by eval as a probe.

    @property
    def is_reportable(self) -> bool:
        """Whether this belongs in the delta report. Unchanged content is not a change."""
        return self is not ChangeType.UNCHANGED
