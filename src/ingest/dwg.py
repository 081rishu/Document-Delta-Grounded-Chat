"""DWG adapter -- a real stub.

Scope decision: DWG is out of scope for this build (§03A permits two formats end-to-end with
the third stubbed, provided "the seam is real, not hypothetical"). This class exists so that
claim is verifiable: it registers itself, participates in format detection, and fails with a
specific, actionable error rather than being absent.

Why it is not implemented rather than "not done": DWG is a closed binary format with no
pure-Python reader. Making it work requires converting to DXF first, via AutoCAD or the ODA
File Converter -- a separately licensed binary that cannot be pip-installed or shipped in a
docker image without agreeing to its terms. That is a distribution problem, not a coding
problem, and it is the wrong thing to spend a fixed time budget on.

What implementing it would actually look like:
  1. Shell out to `ODAFileConverter` to produce a DXF, cached in the artifact store.
  2. Parse the DXF with `ezdxf`: TEXT/MTEXT entities become text blocks, LINE/LWPOLYLINE/ARC
     become vectors, INSERT becomes symbol references, and DIMENSION entities arrive with
     their measurement already computed.
  3. Normalize model-space coordinates into [0, 1] per layout, exactly as the PDF adapters do.

Step 2 is the interesting part, and it would make the delta *better* than the PDF path: a
changed dimension is a typed entity with a numeric value, so "12.5 -> 14.0" is read directly
rather than inferred from a string that happens to look like a measurement.
"""

from __future__ import annotations

import shutil

from canonical.raw import RawDocument, SourceFormat
from ingest.base import AdapterContext, FormatAdapter, UnsupportedFormat, registry
from ingest.pid import ResolvedPID

#: DWG files begin with a 6-byte version tag: "AC" followed by four digits (AC1032 = 2018).
_DWG_MAGIC_PREFIX = b"AC10"

#: The ODA converter binary, if the reviewer happens to have it installed.
_ODA_BINARY = "ODAFileConverter"


@registry.register
class DWGAdapter(FormatAdapter):
    source_format = SourceFormat.DWG
    priority = 10

    @classmethod
    def can_handle(cls, resolved: ResolvedPID) -> bool:
        if resolved.suffix == ".dwg":
            return True
        return resolved.data[:4] == _DWG_MAGIC_PREFIX

    def parse(self, resolved: ResolvedPID, ctx: AdapterContext) -> RawDocument:
        version = resolved.data[:6].decode("ascii", errors="replace")
        converter = shutil.which(_ODA_BINARY)
        raise UnsupportedFormat(
            f"DWG ingestion is not implemented (PID {resolved.pid!r}, format tag {version!r}). "
            f"DWG is a closed binary format requiring conversion to DXF via {_ODA_BINARY}, "
            f"which is separately licensed and not bundled. "
            + (
                f"A converter was found at {converter}, but the DXF parsing path is not built "
                f"in this scope."
                if converter
                else f"No {_ODA_BINARY} on PATH."
            )
            + " See the module docstring for the implementation plan."
        )
