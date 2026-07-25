# Document Delta & Grounded Chat

Takes two revisions of a document, works out what actually changed, and answers questions
about them with citations you can check.

Two formats work end to end: **native PDF** and **scanned PDF**. DWG is a real stub behind the
same interface — see [Scope](#what-i-cut-and-why).

```bash
make install
make samples          # build the labelled sample set (deterministic, offline)
make run              # compare a pair, write a delta report
make chat PAIR=export-gas-pid Q="did any line sizes change?"
make eval             # score against ground truth, print a scorecard
make test
```

`make run` writes `out/<pair>/delta.md` and `delta.json`, plus a full trace to
`runs/<trace_id>.jsonl`. An `OPENAI_API_KEY` in `.env.local` enables OCR and chat; without one
the cached results in `.artifacts/` still reproduce every number below.

---

## Results

Straight from `make eval`, at the 0.5 review threshold. Full scorecard in
`eval/results/latest.json`.

| Pair | Format | P | R | F1 | Probes clean |
|---|---|---|---|---|---|
| `export-gas-pid` | native drawing | **1.00** | **1.00** | **1.00** | 2/3 |
| `two-sheet-set` | native, sheets swapped | **1.00** | 0.90 | **0.95** | 2/2 |
| `rohm-datasheet` | native, **real revisions** | 0.09 | 0.67 | 0.15 | **20/20** |
| `klm-piping-spec` | native prose | 0.19 | 0.31 | 0.24 | 3/3 |
| `lift-gas-pid-scanned` | scanned | 0.03 | 0.58 | 0.06 | 1/3 |
| **native overall** | | 0.42 | 0.71 | **0.52** | |
| **scanned overall** | | 0.03 | 0.58 | 0.06 | |

| Chat (12 questions) | |
|---|---|
| Correctness (judged) | 0.67 |
| Groundedness | **1.00** |
| Hallucinated citations | **0** |
| Citation rate | 0.90 |
| Refusal accuracy | 0.92 |
| **Judge agreement with human labels** | **0.83** over 12 cases |

**Read these honestly.** The two numbers I stand behind are the drawing pairs — 1.00 and 0.95
F1, on documents with 700 and 1,600 objects — and **20/20 clean probes on the ROHM pair**:
twenty pixel-identical pages of real, dense technical content on which the system reports
nothing at all. Recall is easy to buy by flagging more; not flagging is the harder half, and
that is the one result on genuinely unmodified real data.

The weak numbers are weak for reasons I can name, not for reasons I don't understand. ROHM and
KLM precision is dominated by the [block-splitting limitation](#known-limitations); the scanned
pair is dominated by [67% OCR recall](#known-limitations). Both are diagnosed below with the
fixes I tried and why I rejected them. **Averaging native and scanned into one headline figure
would hide exactly the trade-off worth seeing**, so the scorecard never does.

---

## How it works

```
two PIDs → adapters → raw representation → OCR (region-level) → canonical representation
                                                                          ↓
                                          delta report ← delta engine ← alignment
                                                    ↓
                                          retrieval → LLM → answer + citations
```

Full diagram in [`arch.txt`](arch.txt). The parts that carry the design:

**The canonical representation is the seam.** Above it, adapters know about PDFs and pixels.
Below it, nothing does — alignment, the delta engine, the report and chat all read one model
and cannot tell whether a word came from a text layer or a scan, except through the
`confidence` that travels with it. Every bbox is normalized to `[0,1]` of its page, which is
what lets a 200-DPI scan and a 72-DPI PDF be compared at all.

**OCR is a region-level service, not a format-level one.** This was a change from my first
design and it fixed a real blind spot: a born-digital PDF can embed figures whose labels
exist only as pixels. The sample datasheet has a package drawing whose **pin numbers are
invisible to text extraction** — we recover them. A scanned page is then just the degenerate
case where one image region covers the whole sheet.

**Matching is the hard part, not diffing.** Sheets are paired by content fingerprint, never by
index — the two-sheet sample has its sheets swapped, and a tool that assumed sheet *i* ↔ sheet
*i* would report every object on both as changed. Objects are then paired page-wide by text
similarity, position, type and table cell, solved **globally** (Hungarian) rather than
greedily, because on a sheet where "26" appears eighty times a greedy error cascades. Only
after pairing does anything get classified.

**Confidence is assembled from measurements, not asserted.** Extraction confidence × match
strength × runner-up margin, and for an unmatched object, how close it came to matching. Every
entry carries its evidence, so a disputed change is checkable rather than arguable.

---

## Where the LLM is, and where it is not

The assignment asks this directly, so plainly:

| Stage | LLM? | Why |
|---|---|---|
| Format detection, extraction | No | Deterministic and exact |
| Object typing | **No** | `26-PIT-9087` is an instrument tag because that is the shape of an ISA tag. A regex decides it exactly, free, identically every run. A model would cost money and drift to be less certain. |
| Region segmentation | No | Layout geometry |
| **OCR** | **Yes** | Only way to read pixels. Cached by image hash. |
| Alignment, delta classification | **No** | Must be reproducible, or the eval cannot distinguish a regression from model sampling noise |
| **Chat** | **Yes** | Genuine language understanding, grounded and citation-checked |
| **Eval judge** | **Yes** | A stronger model than the one under test, validated against human labels |

**The structural delta is fully deterministic.** Same inputs, same changes, every run. All
model responses are cached by input hash, so a reviewer with no API key reproduces our exact
numbers from `.artifacts/`.

---

## Observability

A homegrown JSONL tracer, chosen over OpenTelemetry or Langfuse for one reason: a reviewer
should be able to open a trace with zero setup. OTel without a collector is a more expensive
way to print, and the moment it needs one, "a single documented command" stops being true.

Every run writes `runs/<trace_id>.jsonl` — one line per span, appended as spans close, so a
crash still leaves a readable partial trace. Spans cover ingest → OCR → understanding →
alignment → delta → retrieval → LLM → answer, with per-stage timing, token counts, estimated
cost, cache hit/miss, OCR regions skipped and why, match scores and runner-up margins.

Two details that matter more than the format:

- **An unknown model costs `None`, not `0.0`.** A silent zero would let cost telemetry look
  healthy while measuring nothing.
- **A cache hit is recorded as a real call that cost nothing**, which keeps both the call
  count and the cost total honest.

Structured JSON logs carry the trace id. Failures are recorded on the span and re-raised —
never swallowed.

---

## Evaluation

`make eval` scores the delta, scores chat, validates the judge, writes a timestamped
scorecard, and **diffs against the previous run**. That diff is the point: a scorecard that
cannot show whether a change helped is a number, not an instrument.

**Ground truth is generated, not eyeballed.** A script applies scripted edits to a real base
document and records the answer key from the operations it actually applied. Then it
*verifies itself*: revision B's word multiset must equal revision A's plus the labelled
changes, exactly. Any unlabelled difference fails the build. That check caught two real bugs
in the generator — a redaction erasing a neighbouring label, and rotated text being redrawn
horizontally — either of which would have produced ground truth that lies, which is worse than
no ground truth because the scorecard would have punished the engine for being right.

**Labels declare their own granularity.** The scripted pairs label individual objects. The
real ROHM pair labels pages and sections, because its changes are structural and object-level
labelling would mean hundreds of hand-written entries with no way to guarantee completeness. A
page-level label is a weaker claim, so it is scored as one and reported separately.

**Unchanged probes are the sharper half of precision.** Content that provably did not change:
redrawn words in the scripted pairs, twenty pixel-identical pages in the real one. Anything
reported against a probe is a false positive on data where the answer is certain. Without
them, flagging everything scores perfect recall.

**The judge is validated.** `eval/datasets/judge_validation.json` holds twelve hand-labelled
verdicts on answers this system actually produced, including the cases a judge is most likely
to get wrong — a correct refusal, an incorrect refusal, and a fluent confident lie. Agreement
is printed next to every figure the judge produced, with a warning if it drops below 0.8.

**Groundedness is not judged, it is checked.** Whether a citation resolves to a passage that
was actually retrieved is a fact, verified deterministically. Only correctness needs
judgement.

---

## What I got wrong

Every one of these was found by running against the real documents, and each has a regression
test.

**Confidence conflation.** `CanonicalObject.confidence` was `min(extraction, type_confidence)`.
A line number types at 0.9, dropping the object below the "extraction is exact" bar — so the
OCR noise floor was applied to *text-layer* content and `4"-PV-26-9021-FC11S-38` →
`6"-PV-…` (0.955 similarity) was silently swallowed as jitter. Two real modifications lost.
The docstring directly above the line said the two were different things; the code combined
them anyway.

**Trusting the model's self-reported confidence.** OCR text carried the vision model's own
rating, which is `1.00` on every line — including the one where it misread "1PIN MARK" as
"/ PIN MARK". That made recovered text indistinguishable from a text layer, so the noise floor
built *for* OCR never applied to it. Now capped at 0.85.

**143 fictional moves.** Not a threshold problem: word boxes inside an OCR line are apportioned
by character count, so positions shift ~12% of the sheet between revisions against a 2% move
threshold. We cannot measure position well enough there to claim a move, so moves are no longer
reported on inexact extraction and the limitation is stated instead.

**A format leak in drawing detection.** My first heuristic counted vector paths — so a scanned
drawing, having no vector layer, classified as prose. That is exactly the leak the canonical
seam exists to prevent, and it would have broken the assignment's own "scanned as-built
supersedes a drawing" case. It now measures whether text returns to a left margin, which
survives rasterisation.

**A registration sign convention, backwards.** A cross-power peak already gives the transform
carrying B onto A; my "obvious" negation pushed coordinates the wrong way, which is worse than
not registering. The test now asserts by *effect* rather than by sign.

**Keyword stuffing that backfired.** To make "did any line sizes change?" retrievable I added
change vocabulary to every delta passage — which drives its BM25 IDF to zero and made it
worthless. Replaced with explicit intent routing.

---

## Known limitations

**Edited text splits from its line.** Grouping follows the PDF's own block structure, and a PDF
writes *replacement* text into a new content stream. So a revised clause number lands in a
different block from the heading it precedes: `1.4` → `1.5` is reported as the heading losing
its number plus `1.5` appearing. Six of the specification pair's changes split this way.

I tried two fixes and measured both. Pure baseline geometry fixed the specification and wrecked
the drawing (711 objects → 480, 12 real changes → 59). A narrower repair merging near-touching
runs across block boundaries over-merged too — an instrument bubble's `26` and `PIT` abut
exactly as an edited number abuts its heading (→ 361 objects, 33 changes). The two cases are
geometrically indistinguishable, so this is left as a documented failure rather than a tuned
constant.

**The scanned path is bounded by OCR recall.** Measured: **67% exact-token recall** on the
sample scanned sheet. Content the reader missed in either revision surfaces as an addition or
removal that did not happen. No amount of clever matching lifts this ceiling, and the delta
report says so on the page rather than in a footnote.

**Confidence is calibrated by hand, not fitted.** The weights are reasoned and the components
are measured, but they were not learned from data. With a larger labelled set I would fit them.

**Registration is near-identity on this data** — 0px native, 3×2px scanned. The code exists for
the case the assignment describes but our samples do not contain: a genuine photograph of a
printout. Said plainly rather than implying it earns its place here.

---

## What I cut, and why

**DWG.** Real `.dwg` is a closed binary format with no pure-Python reader; it needs the ODA
File Converter, a separately licensed binary that cannot be pip-installed or shipped in a
container. `src/ingest/dwg.py` registers itself, participates in format detection, and fails
with a specific actionable error — so the seam is demonstrably real, which is what §03A asks.
The module docstring carries the implementation plan. A DXF path via `ezdxf` was the obvious
compromise and I chose depth on two formats over breadth across three.

**Markup overlay (the bonus).** Everything needed for it exists — normalized bboxes, cached
page rasters, located changes — but it competes directly with eval rigour, which is worth four
times as much. Cut deliberately.

**LLM narration of changes.** The plan had a stage generating human descriptions and a
materiality judgement per change. The deterministic descriptions turned out to be good enough
to read, and the stage would have added cost and a nondeterminism surface for presentational
gain. `Delta.metadata.narrated` and the `materiality` field are the seam it would slot into.

**Topology.** A P&ID really is a graph, and a re-routed line is a change no text or position
comparison can see. Extracting it needs symbol detection, path tracing through ~3,300 vector
segments, and subgraph matching — larger than everything else combined. The canonical model is
a containment tree, and shipping an empty `relationships: []` would have read as capability we
do not have.

---

## What I'd do next

1. **Fix the block-splitting limitation properly.** The signal that separates the two cases is
   almost certainly typography — replacement text differs in font from the line it rejoins,
   while an instrument bubble's stacked text does not. I did not use font as a matching signal
   anywhere, precisely so the sample generator's Helvetica substitution could not leak the
   answer. With real revision data that constraint disappears.
2. **Fit the confidence weights** against the labelled set instead of reasoning about them, and
   publish a calibration curve — predicted confidence against observed precision.
3. **Better OCR on the scanned path.** 67% token recall is the binding constraint. A dedicated
   engine with word-level boxes would fix both the recall ceiling and the positional error that
   forced moves to be suppressed.
4. **At 500 sheets**, this needs three things it does not have: incremental ingest keyed on
   sheet content hash so an unchanged sheet is never re-read, blocking on the sheet-matching
   matrix (currently O(n²) fingerprint comparisons), and connectivity extraction — because at
   that scale what matters is that a line now feeds a different vessel, not that a label moved
   three millimetres.

---

## Layout

```
src/ingest/        PID resolution, format detection, adapters (native, scanned, DWG stub)
src/ocr/           region-level OCR, gated and cached
src/canonical/     raw and canonical representations, geometry, ids
src/understanding/ assembly, typing, region segmentation  (raw → canonical)
src/align/         registration, then correspondence      (the hard part)
src/delta/         classification, confidence, report
src/chat/          retrieval and grounded answers
src/observability/ tracer, structured logging, cost
src/samples/       sample generation and self-verification
eval/              metrics, judge, dataset, scorecards
data/samples/      five labelled pairs + PROVENANCE.md
```
