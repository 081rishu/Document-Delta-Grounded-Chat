"""What a delta is.

A delta entry is typed, located, described, and carries a confidence -- the assignment's four
requirements. It also carries its *evidence*: the match score components and the runner-up
margin that produced it. That is what makes a reported change auditable rather than asserted,
and it is what the report and the chat layer cite.

Entries declare their own granularity, matching the ground-truth vocabulary. A sheet that was
added is one page-level entry, not a thousand object-level additions -- reporting it the
latter way would be technically true and completely useless to a reader.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from canonical.geometry import BBox
from canonical.model import ObjectType
from delta.types import ChangeType
from samples.groundtruth import Granularity


@dataclass
class DeltaEntry:
    """One change from revision A to revision B."""

    id: str
    change_type: ChangeType
    object_type: ObjectType
    granularity: Granularity = Granularity.OBJECT

    page_a: int | None = None
    page_b: int | None = None
    bbox_a: BBox | None = None
    bbox_b: BBox | None = None
    region: str | None = None  # human-readable location, e.g. "titleblock"

    before: str | None = None
    after: str | None = None

    confidence: float = 1.0
    description: str = ""
    #: Set only when the LLM narration stage runs. Kept separate from `description` so a
    #: reader -- and the eval -- can tell a deterministic statement of fact from a model's
    #: judgement about whether it matters.
    materiality: str | None = None
    rationale: str | None = None

    #: Why we believe this. Match score components, runner-up margin, near-miss score.
    evidence: dict[str, Any] = field(default_factory=dict)

    #: Ids of the canonical objects involved, for citation and debugging.
    object_id_a: str | None = None
    object_id_b: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "change_type": self.change_type.value,
            "object_type": self.object_type.value,
            "granularity": self.granularity.value,
            "page_a": self.page_a,
            "page_b": self.page_b,
            "bbox_a": self.bbox_a.to_list() if self.bbox_a else None,
            "bbox_b": self.bbox_b.to_list() if self.bbox_b else None,
            "region": self.region,
            "before": self.before,
            "after": self.after,
            "confidence": round(self.confidence, 4),
            "description": self.description,
            "materiality": self.materiality,
            "rationale": self.rationale,
            "evidence": self.evidence,
            "object_id_a": self.object_id_a,
            "object_id_b": self.object_id_b,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DeltaEntry:
        return cls(
            id=d["id"],
            change_type=ChangeType(d["change_type"]),
            object_type=ObjectType(d["object_type"]),
            granularity=Granularity(d.get("granularity", "object")),
            page_a=d.get("page_a"),
            page_b=d.get("page_b"),
            bbox_a=BBox.from_list(d["bbox_a"]) if d.get("bbox_a") else None,
            bbox_b=BBox.from_list(d["bbox_b"]) if d.get("bbox_b") else None,
            region=d.get("region"),
            before=d.get("before"),
            after=d.get("after"),
            confidence=d.get("confidence", 1.0),
            description=d.get("description", ""),
            materiality=d.get("materiality"),
            rationale=d.get("rationale"),
            evidence=d.get("evidence", {}),
            object_id_a=d.get("object_id_a"),
            object_id_b=d.get("object_id_b"),
        )

    @property
    def location(self) -> str:
        """Where a reader should look."""
        page = self.page_b if self.page_b is not None else self.page_a
        sheet = f"sheet {page + 1}" if page is not None else "unknown sheet"
        return f"{sheet}, {self.region}" if self.region else sheet


@dataclass
class Delta:
    """The complete set of meaningful changes from PID A to PID B."""

    pid_a: str
    pid_b: str
    revision_a: str | None = None
    revision_b: str | None = None
    entries: list[DeltaEntry] = field(default_factory=list)
    #: Facts about how the delta was computed -- formats, page counts, whether the LLM
    #: narration ran. Everything a reader needs to know how much to trust it.
    metadata: dict[str, Any] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for entry in self.entries:
            out[entry.change_type.value] = out.get(entry.change_type.value, 0) + 1
        return out

    def by_page(self) -> dict[int, list[DeltaEntry]]:
        grouped: dict[int, list[DeltaEntry]] = {}
        for entry in self.entries:
            page = entry.page_b if entry.page_b is not None else entry.page_a
            grouped.setdefault(page if page is not None else -1, []).append(entry)
        return dict(sorted(grouped.items()))

    def low_confidence(self, threshold: float = 0.5) -> list[DeltaEntry]:
        return [e for e in self.entries if e.confidence < threshold]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid_a": self.pid_a,
            "pid_b": self.pid_b,
            "revision_a": self.revision_a,
            "revision_b": self.revision_b,
            "counts": self.counts(),
            "total": len(self.entries),
            "entries": [e.to_dict() for e in self.entries],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Delta:
        return cls(
            pid_a=d["pid_a"],
            pid_b=d["pid_b"],
            revision_a=d.get("revision_a"),
            revision_b=d.get("revision_b"),
            entries=[DeltaEntry.from_dict(e) for e in d.get("entries", [])],
            metadata=d.get("metadata", {}),
        )

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> Delta:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
