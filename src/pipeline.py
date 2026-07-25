"""The whole pipeline, assembled once.

Every entry point -- the CLI, the chat layer, the eval harness -- builds the system through
here, so they cannot drift into slightly different configurations and produce results that
are not comparable. That matters most for the eval: a scorecard measuring a differently-wired
pipeline than the one `make run` uses would be measuring nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from align import AlignmentEngine
from canonical.model import CanonicalDocument
from chat import GroundedChat, RetrievalIndex
from config import Config
from delta import Delta, DeltaEngine
from delta.report import render_markdown
from ingest import Ingestor
from ingest.pid import PIDResolver
from llm import build_client
from llm.base import LLMClient
from observability.tracing import Tracer
from ocr.service import OCRService
from store.artifacts import ArtifactStore
from understanding import UnderstandingEngine


@dataclass
class DeltaRun:
    """One comparison and everything it produced."""

    delta: Delta
    document_a: CanonicalDocument
    document_b: CanonicalDocument
    trace_id: str
    report_markdown: str

    def write(self, out_dir: Path) -> dict[str, Path]:
        """Write both halves of the report: readable and machine-parseable."""
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "delta.json"
        md_path = out_dir / "delta.md"
        self.delta.write(json_path)
        md_path.write_text(self.report_markdown, encoding="utf-8")
        return {"json": json_path, "markdown": md_path}


class Pipeline:
    def __init__(
        self,
        config: Config | None = None,
        *,
        resolver: PIDResolver | None = None,
        use_ocr: bool = True,
    ) -> None:
        self.config = config or Config()
        self.config.validate()
        self.tracer = Tracer(self.config.runs_dir)
        self.store = ArtifactStore(self.config.artifacts_dir, self.config.fingerprint())

        self.vision: LLMClient = build_client(
            self.config, self.store, self.tracer, model=self.config.vlm_model
        )
        self.llm: LLMClient = build_client(self.config, self.store, self.tracer)

        ocr = OCRService(self.config, self.store, self.tracer, self.vision) if use_ocr else None
        self.ingestor = Ingestor(self.config, self.store, self.tracer, resolver, ocr=ocr)
        self.understanding = UnderstandingEngine(self.config, self.tracer)
        self.alignment = AlignmentEngine(self.config, self.tracer, self.store)
        self.delta = DeltaEngine(self.config, self.tracer)

    def canonical(self, pid: str) -> CanonicalDocument:
        """Resolve, parse, recover text from images, and interpret. One PID."""
        return self.understanding.understand(self.ingestor.ingest(pid))

    def run(self, pid_a: str, pid_b: str) -> DeltaRun:
        """Compare two revisions end to end, under a single trace."""
        with self.tracer.trace("delta_run", pid_a=pid_a, pid_b=pid_b) as trace:
            document_a = self.canonical(pid_a)
            document_b = self.canonical(pid_b)
            alignment = self.alignment.align(document_a, document_b)
            delta = self.delta.compute(document_a, document_b, alignment)

            trace.attributes["changes"] = len(delta.entries)
            return DeltaRun(
                delta=delta,
                document_a=document_a,
                document_b=document_b,
                trace_id=trace.trace_id,
                report_markdown=render_markdown(delta),
            )

    def chat(self, run: DeltaRun) -> GroundedChat:
        """A chat session grounded in one comparison.

        Built from the run rather than from PIDs so the answers are grounded in exactly the
        delta the report describes -- a chat that recomputed the delta could disagree with
        the document beside it.
        """
        index = RetrievalIndex.build(run.document_a, run.document_b, run.delta)
        return GroundedChat(index, self.llm, self.config, self.tracer)
