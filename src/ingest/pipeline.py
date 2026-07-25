"""Ingestion entry point: a PID in, a raw representation out.

Everything upstream of the understanding engine goes through here, so PID resolution,
adapter selection, tracing, and caching happen once and consistently rather than being
re-implemented per caller.
"""

from __future__ import annotations

from typing import Any

from canonical.raw import RawDocument
from config import Config
from ingest.base import AdapterContext, UnsupportedFormat, registry
from ingest.pid import PIDResolver, ResolvedPID, default_resolver
from observability.logging import fields, get_logger
from observability.tracing import Tracer
from store.artifacts import ArtifactStore

logger = get_logger(__name__)


class Ingestor:
    def __init__(
        self,
        config: Config,
        store: ArtifactStore,
        tracer: Tracer,
        resolver: PIDResolver | None = None,
        ocr: Any | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.tracer = tracer
        self.resolver = resolver or default_resolver(config.samples_dir)
        self.ctx = AdapterContext(config=config, store=store, tracer=tracer)
        #: Optional so ingestion can be exercised without a provider. When absent, image
        #: regions arrive downstream flagged but unread, which is visible in the trace
        #: rather than looking like a document that simply had no text in its figures.
        self.ocr = ocr

    def resolve(self, pid: str) -> ResolvedPID:
        with self.tracer.span("ingest.resolve", pid=pid) as span:
            resolved = self.resolver.resolve(pid)
            span.set(**resolved.describe())
            return resolved

    def ingest(self, pid: str, *, use_cache: bool = True) -> RawDocument:
        """Resolve a PID, parse it, and recover text from any image regions.

        OCR runs after the parse cache rather than inside it, so the cached artifact is
        always "what the file contains" and recognition can improve -- a better model, a
        revised prompt, credentials that were missing last run -- without invalidating the
        expensive parse. OCR has its own cache keyed on the image pixels.
        """
        document = self._parse(pid, use_cache=use_cache)
        if self.ocr is not None:
            document = self.ocr.enrich(document)
        return document

    def _parse(self, pid: str, *, use_cache: bool = True) -> RawDocument:
        resolved = self.resolve(pid)

        with self.tracer.span("ingest.parse", pid=pid) as span:
            cache_key = self.store.key("raw", resolved.content_hash)

            if use_cache:
                cached = self.store.get_json(cache_key)
                if cached is not None:
                    span.set(cached=True, source_format=cached.get("source_format"))
                    return RawDocument.from_dict(cached)

            adapter = self._select(resolved, span)
            document = adapter.parse(resolved, self.ctx)

            span.set(
                cached=False,
                adapter=type(adapter).__name__,
                source_format=document.source_format.value,
                pages=document.page_count,
                words=sum(len(p.text_blocks) for p in document.pages),
                image_regions=sum(len(p.images) for p in document.pages),
            )
            self.store.put_json(cache_key, document.to_dict())
            return document

    def _select(self, resolved: ResolvedPID, span: Any) -> Any:
        try:
            adapter = registry.select(resolved)
        except UnsupportedFormat:
            # Recorded on the span by the tracer, but log it too: an unsupported input is
            # an operational fact someone will grep for, not just a failed request.
            logger.error(
                "no adapter claimed the input",
                extra=fields(pid=resolved.pid, filename=resolved.filename),
            )
            raise
        span.set(adapter=type(adapter).__name__)
        return adapter
