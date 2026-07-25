"""Ingestion layer: PID resolution, format detection, adapters.

Importing this package populates the adapter registry. Adapters register themselves via the
`@registry.register` decorator, so adding a format means adding an import here and nothing
else.
"""

# Registration side-effects. Adding a format means adding one import here and nothing else.
from ingest import (
    dwg,  # noqa: F401
    pdf_native,  # noqa: F401
    pdf_scanned,  # noqa: F401
)
from ingest.base import AdapterContext, AdapterRegistry, FormatAdapter, UnsupportedFormat, registry
from ingest.pid import PIDNotFound, ResolvedPID
from ingest.pipeline import Ingestor

__all__ = [
    "AdapterContext",
    "AdapterRegistry",
    "FormatAdapter",
    "Ingestor",
    "PIDNotFound",
    "ResolvedPID",
    "UnsupportedFormat",
    "registry",
]
