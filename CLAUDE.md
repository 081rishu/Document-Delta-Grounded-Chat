# Project conventions

Document Delta & Grounded Chat. Architecture of record: `arch.txt` (v3).

## Domain language — use these terms everywhere

This vocabulary is mandated by the assignment (§02). Use it consistently in code, identifiers,
comments, log fields, docs, and report output. Do not invent synonyms.

| Term | Meaning here | In code |
|---|---|---|
| **PID** | Persistent identifier for one document/drawing **revision**. A handle you resolve to raw bytes + metadata (format, page/sheet count, revision label). **Not** a P&ID diagram, and not a process id. | `pid`, `ResolvedPID`, `resolve_pid()` |
| **Delta** | The set of *meaningful* changes from PID A (base) to PID B (revised). Structured: typed, located, described. Never a raw pixel or text diff. | `Delta`, `DeltaEntry`, `DeltaEngine` |
| **Delta report** | Human-readable *and* machine-parseable artifact summarizing the delta. Itself a retrievable source for chat. | `DeltaReport`, `render_report()` |
| **Markup** | Visual overlay drawing the delta back onto the document (boxes, highlights, redlines). Bonus. | `markup/` |
| **Native PDF** | Born-digital PDF with an extractable text/vector layer. | `SourceFormat.NATIVE_PDF` |
| **Scanned PDF** | Raster/image PDF with no reliable text layer. Needs OCR/vision. | `SourceFormat.SCANNED_PDF` |
| **DWG** | AutoCAD binary drawing format. Stub only in this build. | `SourceFormat.DWG` |
| **P&ID** | Piping & Instrumentation Diagram — a *document type*. Only ever written as `P&ID`, never `PID`. | — |
| **OCR** | Recovering text + boxes + confidence from a raster page. | `ocr_*` |
| **Canonical representation** | The format-agnostic intermediate model everything downstream reads. The delta engine and chat layer must never know the source format. | `CanonicalDocument` |
| **Grounding** | Every chat answer traceable to specific source content (PID + location, or a delta entry). | `Citation`, `grounded_answer()` |
| **Retrieval (RAG)** | Selecting relevant slices of both PIDs and the delta report at query time. | `chat/index.py` |
| **Ground truth** | Labeled correct deltas / answers used by the eval harness. | `eval/datasets/`, `GroundTruth` |
| **Trace** | End-to-end record of one request (ingest → delta → retrieve → LLM → answer) with timings, tokens, cost, inputs, outputs. | `Trace`, `Span`, `tracer` |

### Banned synonyms

Say **PID**, not `doc_id` / `file_id` / `document_id`.
Say **delta**, not `diff` / `changes` / `comparison` (a `diff` is the dumb thing we are not building).
Say **canonical representation** only for `CanonicalDocument` — the adapter output is the
**raw representation** (`RawDocument`), which is a different thing.
Say **revision**, not `version`.
Say **trace/span**, not `log entry` for observability records.

## Engineering conventions

- **Coordinates.** Every bbox is normalized to `[0, 1]` relative to its page, **origin top-left,
  y increasing downward** (image convention). Adapters convert into this; nothing downstream
  converts back except markup rendering. Page dimensions in points are retained on `Page` so
  normalized coords can be mapped back to the source.
- **Object ids** are content-derived (`sha256` of type + normalized content + page), not
  sequential. Stable across runs; an unchanged object gets the same id in both revisions.
- **Artifact cache keys** are `sha256(input_hash + stage + config_hash)`. Config participates so
  that changing a threshold invalidates the right caches and nothing stale survives.
- **Determinism.** The structural delta must be reproducible. All LLM/VLM responses are cached by
  input hash. Any non-deterministic step must be behind the cache and documented as such.
- **Failures are visible.** Errors are recorded on the span and re-raised or returned as typed
  failures. Never swallow an exception silently.
- **No secrets.** Credentials come from env vars only. `.env` is gitignored; `.env.example` is
  committed with empty values.
