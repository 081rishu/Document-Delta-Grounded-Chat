"""Ground truth schema.

The critical design rule: **ground truth never references the engine's object ids.** If it
did, the eval harness would be grading the delta engine against its own internal naming, the
score would move whenever ids changed, and the labels would need rewriting every time the
engine was refactored.

Instead a ground-truth change is described the way a human would describe it -- page, what
changed, the text before and after, roughly where -- and the eval harness matches predicted
changes to ground truth on those observable properties. The labels outlive the engine.

`unchanged_probes` are the other half of the story. They record content that was
deliberately re-rendered without changing meaning. Anything the engine reports against a
probe is a false positive. Without probes, precision can only be measured against changes
that exist, and a system that reports everything as changed would score perfect recall.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from canonical.geometry import BBox
from canonical.model import ObjectType
from delta.types import ChangeType


class Granularity(str, Enum):
    """How precisely a label pins down a change -- and therefore how it can be scored.

    Scripted pairs label individual objects, because the generator knows exactly what it
    touched. Real revision pairs often cannot be labelled that way: when a page of legal
    boilerplate is replaced wholesale, enumerating every affected object would mean
    hand-labelling hundreds of entries, and any the labeller missed would be scored as a
    false positive against an engine that correctly found them.

    So a label declares its own granularity and the eval harness matches accordingly:

      OBJECT   exact -- match on page, type, and text
      SECTION  a region of a page changed; match on page and change type, not text
      PAGE     an entire page was added or removed; match on page and change type

    Reporting granularity honestly is what keeps the scorecard from flattering the system.
    A page-level label is a weaker claim than an object-level one, and the scorecard says so.
    """

    OBJECT = "object"
    SECTION = "section"
    PAGE = "page"


@dataclass
class GroundTruthChange:
    """One labelled change. Described observably, never by engine id."""

    gt_id: str
    change_type: ChangeType
    object_type: ObjectType
    # Page is recorded per side, like bbox. An added object has no page in revision A, a
    # removed one has none in revision B, and when sheets are reordered between revisions
    # the two differ. A single `page` field would quietly assume sheet i maps to sheet i --
    # exactly the assumption the alignment engine has to earn rather than inherit.
    page_a: int | None = None  # 0-based, revision A
    page_b: int | None = None  # 0-based, revision B
    before: str | None = None  # content in revision A
    after: str | None = None  # content in revision B
    bbox_a: BBox | None = None  # normalized, revision A frame
    bbox_b: BBox | None = None  # normalized, revision B frame
    description: str = ""
    edit_op: str = ""  # how the sample generator produced it -- provenance, not a label
    granularity: Granularity = Granularity.OBJECT

    def to_dict(self) -> dict[str, Any]:
        return {
            "gt_id": self.gt_id,
            "change_type": self.change_type.value,
            "object_type": self.object_type.value,
            "granularity": self.granularity.value,
            "page_a": self.page_a,
            "page_b": self.page_b,
            "before": self.before,
            "after": self.after,
            "bbox_a": self.bbox_a.to_list() if self.bbox_a else None,
            "bbox_b": self.bbox_b.to_list() if self.bbox_b else None,
            "description": self.description,
            "edit_op": self.edit_op,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GroundTruthChange:
        return cls(
            gt_id=d["gt_id"],
            change_type=ChangeType(d["change_type"]),
            object_type=ObjectType(d["object_type"]),
            granularity=Granularity(d.get("granularity", "object")),
            page_a=d.get("page_a"),
            page_b=d.get("page_b"),
            before=d.get("before"),
            after=d.get("after"),
            bbox_a=BBox.from_list(d["bbox_a"]) if d.get("bbox_a") else None,
            bbox_b=BBox.from_list(d["bbox_b"]) if d.get("bbox_b") else None,
            description=d.get("description", ""),
            edit_op=d.get("edit_op", ""),
        )


@dataclass
class GroundTruthPair:
    """The labelled answer key for one document pair."""

    pair_id: str
    pid_a: str
    pid_b: str
    source_format: str
    changes: list[GroundTruthChange] = field(default_factory=list)
    unchanged_probes: list[GroundTruthChange] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for change in self.changes:
            out[change.change_type.value] = out.get(change.change_type.value, 0) + 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "pid_a": self.pid_a,
            "pid_b": self.pid_b,
            "source_format": self.source_format,
            "counts": self.counts(),
            "changes": [c.to_dict() for c in self.changes],
            "unchanged_probes": [p.to_dict() for p in self.unchanged_probes],
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GroundTruthPair:
        return cls(
            pair_id=d["pair_id"],
            pid_a=d["pid_a"],
            pid_b=d["pid_b"],
            source_format=d["source_format"],
            changes=[GroundTruthChange.from_dict(c) for c in d.get("changes", [])],
            unchanged_probes=[
                GroundTruthChange.from_dict(p) for p in d.get("unchanged_probes", [])
            ],
            provenance=d.get("provenance", {}),
        )

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def read(cls, path: Path) -> GroundTruthPair:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
