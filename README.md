# Document Delta & Grounded Chat

Takes two revisions of a document, computes what actually changed, and answers questions about
them with citations you can check.

**[DEMO.md](DEMO.md) is the walkthrough** — one delta, one grounded chat exchange, a trace, and
the scorecard, all real output.

Formats working end to end: **native PDF** and **scanned PDF**. DWG is a real stub behind the
same interface ([why](#what-i-cut)).

---

## Quick start

Needs Python 3.10+. No system packages, no docker, no OCR binaries.

```bash
make install                 # venv + dependencies
make samples                 # build the labelled sample set (offline, deterministic)
make run PAIR=export-gas-pid # → out/<pair>/delta.md + delta.json + runs/<trace>.jsonl
make chat PAIR=export-gas-pid Q="did any line sizes change?"
make eval                    # scorecard, and a diff against the previous run
make metrics                 # latency, cost and failures across all traced requests
make test                    # 153 tests, offline
make lint
```

`make run` with no `PAIR` uses `export-gas-pid`. `make run-all` does every pair.
`make help` lists targets.

### Entry points

There is no `main.py` or server, and that is deliberate: §03D leaves the chat interface open
("CLI, API, or minimal web UI — your call") and lists a served UI under *bonus*. A CLI runs
with no port, no process to keep alive, and no setup beyond `make install`.

| Command | Script | Does |
|---|---|---|
| `make run` | `tools/run_delta.py` | ingest → delta → report |
| `make chat` | `tools/chat.py` | ingest → delta → report → **chat** |
| `make eval` | `eval/run_eval.py` | all of the above + scorecard |
| `make metrics` | `tools/metrics.py` | aggregate traces |
| `make samples` | `tools/make_samples.py` | rebuild the labelled sample set |

All four are thin wrappers — ~70–90 lines each — over one class,
[`Pipeline`](src/pipeline.py), which is the programmatic entry point:

```python
from pipeline import Pipeline

pipeline = Pipeline()
run  = pipeline.run("EXP-PID-26-RA", "EXP-PID-26-RB")   # delta + report
chat = pipeline.chat(run)                               # grounded over that delta
print(chat.ask("did any line sizes change?").text)
```

Everything is assembled in one place so the CLI, the chat session and the eval harness cannot
drift into different configurations — a scorecard measuring a differently-wired pipeline than
`make run` uses would be measuring nothing. Adding an HTTP layer would be a wrapper over the
same three calls.

### API key

Copy [`.env.example`](.env.example) to `.env.local` and add `OPENAI_API_KEY`. Precedence is
shell > `.env.local` > `.env`; all env files except the template are gitignored.

**It runs without a key.** `.artifacts/ocr` and `.artifacts/llm` (730 KB, committed) hold every
model response keyed by input hash, so a reviewer reproduces every number below byte-for-byte
with no credentials and no spend. A key is only needed to ingest a *new* document or ask a
question not already cached.

Models are configurable and swappable behind one interface:

| Setting | Default | Used for |
|---|---|---|
| `LLM_MODEL` | `gpt-4o-mini` | chat answers |
| `VLM_MODEL` | `gpt-4o-mini` | OCR on image regions |
| `JUDGE_MODEL` | `gpt-4o` | eval grading — deliberately stronger than the system under test |

### Vocabulary

Per the brief, **PID** means a persistent identifier for one document revision — *not* a P&ID
diagram, though the sample documents happen to be P&IDs. `EXP-PID-26-RA` resolves through
[`data/samples/pids.json`](data/samples/pids.json) to bytes plus metadata. Full glossary and
the naming rules the code follows are in [CLAUDE.md](CLAUDE.md).

---

## Results

`make eval`, at the 0.5 review threshold. Full scorecard: `eval/results/latest.json`.

| Pair | Format | P | R | F1 | Probes clean |
|---|---|---|---|---|---|
| `export-gas-pid` | native drawing | **1.00** | **1.00** | **1.00** | 2/3 |
| `two-sheet-set` | native, sheets swapped | **1.00** | 0.90 | **0.95** | 2/2 |
| `rohm-datasheet` | native, **real revisions** | 0.09 | 0.67 | 0.15 | **20/20** |
| `klm-piping-spec` | native prose | 0.19 | 0.31 | 0.24 | 3/3 |
| `lift-gas-pid-scanned` | scanned | 0.03 | 0.58 | 0.06 | 1/3 |
| **native overall** | | 0.42 | 0.71 | **0.52** | |
| **scanned overall** | | 0.03 | 0.58 | 0.06 | |

Chat, 12 questions: correctness **0.67**, groundedness **1.00**, **0 hallucinated citations**,
citation rate 0.90, refusal accuracy 0.92, **judge agreement 0.83** against human labels.

**How to read this.** The result I stand behind first is **20/20 clean probes on the ROHM
pair** — twenty pixel-identical pages of a real datasheet on which the system reports nothing.
Recall is easy to buy by flagging more; not flagging is the harder half, and that is the only
measurement here on genuinely unmodified real data. The two drawing pairs are 1.00 and 0.95 F1
on documents of 711 and 1,597 objects.

The weak numbers are weak for reasons named in [Known limitations](#known-limitations), not for
reasons I don't understand. **Native and scanned are never averaged into one headline** — that
would hide the trade-off worth seeing.

Sample provenance, including what is real and what is synthesised:
[`data/samples/PROVENANCE.md`](data/samples/PROVENANCE.md).

---

## Design

```mermaid
flowchart TD
    A["PID A"] --> R
    B["PID B"] --> R
    R["PID resolution<br/><i>bytes + metadata</i>"] --> D{"Format<br/>detection"}

    D -->|text layer| NAT["Native PDF adapter<br/><i>text · vectors · tables<br/>· image regions</i>"]
    D -->|no text layer| SCN["Scanned PDF adapter<br/><i>rasterise · deskew<br/>· full-page region</i>"]
    D -.->|stub| DWG["DWG adapter<br/><i>seam only</i>"]

    NAT --> RAW["<b>Raw representation</b><br/><i>what the file gave us</i>"]
    SCN --> RAW

    RAW --> OCR["OCR service<br/><i>region-level · gated · cached</i>"]
    OCR --> UND["Understanding engine<br/><i>assemble · type · segment</i>"]

    UND --> CAN["<b>Canonical representation</b><br/><i>the seam — nothing below<br/>knows the source format</i>"]

    CAN --> ALN["Alignment<br/><i>1. registration<br/>2. correspondence</i>"]
    ALN --> DLT["Delta engine<br/><i>added · removed<br/>modified · moved<br/>+ confidence</i>"]

    DLT --> MD["delta.md<br/><i>human</i>"]
    DLT --> JSON["delta.json<br/><i>machine</i>"]

    CAN --> IDX["Retrieval<br/><i>rev A · rev B · delta</i>"]
    DLT --> IDX
    IDX --> CHAT["Grounded chat<br/><i>answer + checked citations</i>"]

    STORE[("Artifact store<br/><i>parses · rasters<br/>· model responses</i>")]
    RAW -.- STORE
    OCR -.- STORE
    ALN -.- STORE

    OBS["Observability<br/><i>one JSONL trace per request</i>"]
    EVAL["Eval harness<br/><i>P/R/F1 · groundedness · scorecard</i>"]

    classDef seam fill:#1f6feb,stroke:#0d419d,color:#fff
    classDef ai fill:#8250df,stroke:#5a32a3,color:#fff
    classDef out fill:#1a7f37,stroke:#116329,color:#fff
    classDef cross fill:#57606a,stroke:#424a53,color:#fff
    classDef stub fill:#6e7781,stroke:#424a53,color:#fff,stroke-dasharray: 4 3

    class CAN,RAW seam
    class OCR,CHAT ai
    class MD,JSON out
    class OBS,EVAL,STORE cross
    class DWG stub
```

**Purple is where a model runs** — OCR and chat, and nowhere else. Everything between the raw
representation and `delta.json` is deterministic. Blue are the two representations that
decouple formats from everything downstream. Full ASCII diagram with the design principles:
[`arch.txt`](arch.txt).

**The canonical representation is the seam.** Above it, adapters know about PDFs and pixels;
below it nothing does. Alignment, delta, report and chat read one model and cannot tell whether
a word came from a text layer or a scan — except through the `confidence` travelling with it.
Every bbox is normalized to `[0,1]` of its page, which is what lets a 200-DPI scan and a 72-DPI
PDF be compared at all.

**OCR is region-level, not format-level.** A change from my first design, and it closed a real
blind spot: a born-digital PDF can embed figures whose labels exist only as pixels — the sample
datasheet's package drawing has **pin numbers invisible to text extraction**. A scanned page is
then just the degenerate case where one region covers the sheet.

**Matching is the hard part, not diffing.** Sheets pair by content fingerprint, never by index
(the two-sheet sample has them swapped). Objects pair page-wide on text, position, type and
table cell, solved **globally** rather than greedily — on a sheet where "26" appears eighty
times a greedy error cascades. Only after pairing does anything get classified.

**Confidence is assembled from measurements**: extraction confidence × match strength ×
runner-up margin, and for an unmatched object, how close it came to matching. Every entry
carries its evidence, so a disputed change is checkable rather than arguable.

### Where the LLM is, and is not

| Stage | LLM? | Why |
|---|---|---|
| Extraction, object typing, segmentation | **No** | `26-PIT-9087` is an instrument tag because that is the shape of an ISA tag. A regex decides it exactly, free, identically every run. |
| Alignment, delta classification | **No** | Must be reproducible, or the eval cannot separate a regression from model sampling noise |
| OCR | Yes | Only way to read pixels. Cached by image hash. |
| Chat | Yes | Genuine language understanding, grounded and citation-checked |
| Eval judge | Yes | Stronger model than the one under test, validated against human labels |

**The structural delta is fully deterministic** — same inputs, same changes, every run.

### Configuration

Every threshold is in [`src/config.py`](src/config.py) with the measurement that set it —
nothing is hardcoded at a call site. `Config.fingerprint()` feeds artifact cache keys, so
changing a threshold invalidates exactly the caches that depended on it and leaves expensive
OCR results alone. Float settings are overridable by environment variable.

---

## Observability

A homegrown JSONL tracer, chosen over OpenTelemetry or Langfuse for one reason: a reviewer
opens a trace with zero setup. OTel without a collector is a costlier way to print, and once it
needs one, "a single documented command" stops being true.

`runs/<trace_id>.jsonl` — one line per span, appended as spans close, so a crash still leaves a
readable partial trace. Spans cover ingest → OCR → understanding → alignment → delta →
retrieval → LLM → answer, with per-stage timing, token counts, estimated cost, cache hit/miss,
OCR regions skipped and why, match scores and runner-up margins.

Two details that matter more than the format:

- **An unknown model costs `None`, not `0.0`** — a silent zero lets cost telemetry look healthy
  while measuring nothing.
- **A cache hit is recorded as a real call that cost nothing**, keeping both call count and cost
  total honest.

Structured JSON logs carry the trace id. Failures are recorded on the span and re-raised, never
swallowed — a failed request leaves a typed error on both the span and the trace:

```
span   ingest.resolve   status=error  error=PIDNotFound
trace  failing_request  status=error  error=PIDNotFound
```

### Cost and latency budget

`make metrics` aggregates every traced request from `runs/index.jsonl` — the same records the
traces write, so the summary cannot drift from what it summarises. Across 160 requests:

| | |
|---|---|
| Where the time goes | **75% OCR + model calls**, 16% parsing, 3.5% alignment, **0.2% understanding, 0.01% delta** |
| Total spend | **$0.22** for the whole sample set, all runs |
| Median billed request | $0.0014 · most expensive $0.063 (a 12-tile scanned page) |
| Served free from cache | **83% of requests** |

The shape of that table is the argument for the caching design. The delta engine — the part
that does the actual work — is 0.01% of runtime; essentially all cost and latency is OCR, which
is why it is content-addressed and why the cache is committed.

---

## Evaluation

`make eval` scores the delta, scores chat, validates the judge, writes a timestamped scorecard,
and **diffs against the previous run** — refusing to compare runs that scored different pairs.

- **Ground truth is generated, not eyeballed.** A script applies scripted edits to a real base
  document and records the answer key from the operations actually applied — then *verifies
  itself*: revision B's word multiset must equal A's plus the labelled changes, exactly. Any
  unlabelled difference fails the build. That check caught two generator bugs that would have
  produced ground truth that lies.
- **Labels declare their granularity.** Scripted pairs label objects; the real ROHM pair labels
  pages and sections, because object-level labelling of a replaced notice page means hundreds
  of hand entries with no completeness guarantee. A weaker claim is scored as one.
- **Unchanged probes are the sharper half of precision** — content that provably did not
  change. Without them, flagging everything scores perfect recall.
- **The judge is validated.** Twelve hand-labelled verdicts on answers this system actually
  produced, including the cases a judge most often gets wrong: a correct refusal, an incorrect
  refusal, and a fluent confident lie. Agreement prints beside every judged figure, with a
  warning below 0.8.
- **Groundedness is checked, not judged.** Whether a citation resolves to a retrieved passage
  is a fact. Only correctness needs judgement.

---

## What I got wrong

All found by running against the real documents; each has a regression test.

| Bug | Effect |
|---|---|
| `confidence` was `min(extraction, type_confidence)` | A line number types at 0.9, dropping below the "extraction is exact" bar — so the OCR noise floor hit **text-layer** content and two real modifications were swallowed as jitter |
| Trusted the vision model's self-reported confidence | It returns `1.00` on every line, including one it misread. Recovered text became indistinguishable from a text layer, so the floor built *for* OCR never applied. Now capped at 0.85 |
| 143 fictional "moves" on the scanned pair | Not a threshold — OCR word boxes are apportioned by character count, shifting ~12% of the sheet against a 2% threshold. Moves are no longer reported on inexact extraction |
| Drawing detection counted vector paths | A scanned drawing has none, so it classified as prose — the exact format leak the seam exists to prevent. Now measures whether text returns to a left margin |
| Registration sign convention backwards | A cross-power peak already gives the transform carrying B onto A; the "obvious" negation pushed coordinates the wrong way. The test now asserts by *effect*, not sign |
| Keyword-stuffed delta passages for retrieval | A term in every document has zero BM25 IDF, so it scored nothing. Replaced with explicit intent routing |
| Eval compared runs of different scope | A 5-pair run against a 1-pair baseline showed an 0.82 "regression" that was pure scope change |

---

## Known limitations

**Edited text splits from its line.** Grouping follows the PDF's block structure, and a PDF
writes *replacement* text into a new content stream — so `1.4` → `1.5` is reported as the
heading losing its number plus `1.5` appearing. Six of the specification pair's changes split
this way, and it dominates that pair's precision.

I built and measured two fixes, and rejected both. Pure baseline geometry fixed the
specification and wrecked the drawing (711 objects → 480, 12 real changes → 59). A narrower
repair merging near-touching runs across block boundaries over-merged too — an instrument
bubble's `26` and `PIT` abut exactly as an edited number abuts its heading (→ 361 objects, 33
changes). The two cases are geometrically indistinguishable, so this is a documented failure
rather than a tuned constant.

**The scanned path is bounded by OCR recall** — measured at **67% exact-token recall**. Content
missed in either revision surfaces as an addition or removal that did not happen. No matching
improvement lifts this ceiling, and the delta report says so on the page rather than in a
footnote.

**Confidence is hand-calibrated, not fitted.** The components are measured; the weights are
reasoned. With a larger labelled set I would fit them.

**Registration is near-identity on this data** — 0px native, 3×2px scanned. The code exists for
the case the brief describes but our samples do not contain: a genuine photograph of a printout.

**Document-level facts are not retrievable.** Chat indexes page regions and delta entries, but
facts that live in `Delta.metadata` — sheet counts, source formats, and whether sheets were
*reordered* — are in neither. So `make eval` question `qa_011`, "were the sheets reordered
between revisions?", is graded **incorrect**: the system detects the reordering, the delta
report prints it, and chat still cannot reach it. The fix is small — index a summary passage
carrying those facts — and it is not done. Left as a documented failure rather than a rushed
change against the deadline, and it is the clearest single improvement available to the chat
layer.

---

## What I cut

| Cut | Why |
|---|---|
| **DWG** | Closed binary format, no pure-Python reader; needs the separately-licensed ODA File Converter. `src/ingest/dwg.py` registers, participates in detection, and fails with a specific actionable error — the seam is demonstrably real, and the docstring carries the implementation plan. Chose depth on two formats over breadth across three. |
| **Markup overlay** (bonus) | Everything needed exists — normalized bboxes, cached rasters, located changes — but it competes directly with eval rigour, worth four times as much. |
| **LLM narration of changes** | Deterministic descriptions read well enough; the stage would add cost and a nondeterminism surface for presentational gain. `Delta.metadata.narrated` and the `materiality` field are the seam it slots into. |
| **Topology** | A re-routed line is a change no text or position comparison sees, but extracting it needs symbol detection, path tracing through ~3,300 segments, and subgraph matching — larger than everything else combined. Shipping an empty `relationships: []` would read as capability we lack. |

---

## What I'd do next

1. **Fix the block-splitting limitation properly.** The signal separating the two cases is
   almost certainly typography — replacement text differs in font from the line it rejoins,
   while stacked bubble text does not. I deliberately never used font as a matching signal, so
   the generator's Helvetica substitution could not leak the answer. Real revision data removes
   that constraint.
2. **Fit the confidence weights** against the labelled set and publish a calibration curve —
   predicted confidence against observed precision.
3. **Better OCR.** 67% token recall is the binding constraint; a dedicated engine with
   word-level boxes fixes both the ceiling and the positional error that forced moves off.
4. **At 500 sheets**, three things are missing: incremental ingest keyed on sheet content hash,
   blocking on the sheet-matching matrix (currently O(n²) fingerprint comparisons), and
   connectivity extraction — because at that scale what matters is that a line now feeds a
   different vessel, not that a label moved three millimetres.

---

## Repository structure

```
├── README.md                    this file
├── DEMO.md                      walkthrough: delta, chat, trace, scorecard
├── arch.txt                     full architecture diagram + design principles
├── CLAUDE.md                    domain vocabulary and code conventions
├── Makefile                     every command in this README
├── .env.example                 required env vars, no secrets
│
├── src/
│   ├── pipeline.py              assembles the whole system, used by every entry point
│   ├── config.py                every threshold, each with the measurement that set it
│   │
│   ├── ingest/                  PID → raw representation
│   │   ├── pid.py               PID resolution against a manifest
│   │   ├── detect.py            native vs scanned, by content not extension
│   │   ├── base.py              FormatAdapter interface + registry — the seam
│   │   ├── pdf_native.py        text, vectors, tables, image regions
│   │   ├── pdf_scanned.py       rasterise, deskew, emit one full-page region
│   │   ├── deskew.py            projection-profile skew correction
│   │   ├── dwg.py               real stub: registers, detects, fails specifically
│   │   └── pipeline.py          Ingestor — resolution, adapter choice, caching
│   │
│   ├── ocr/service.py           region-level OCR: gating, tiling, cache, failure handling
│   │
│   ├── canonical/               the format-agnostic models
│   │   ├── raw.py               RawDocument — what the file gave us
│   │   ├── model.py             CanonicalDocument — what it means
│   │   ├── geometry.py          normalized bboxes, top-left origin
│   │   └── ids.py               content-derived, run-stable identifiers
│   │
│   ├── understanding/           raw → canonical
│   │   ├── assemble.py          words → runs, by typography
│   │   ├── classify.py          object typing, entirely deterministic
│   │   ├── regions.py           titleblock, notes, tables, drawing area
│   │   └── engine.py            orchestration + per-region geometry summary
│   │
│   ├── align/                   the hard part
│   │   ├── registration.py      stage 1: two-document coordinate alignment
│   │   ├── similarity.py        text · spatial · type · table-cell scoring
│   │   ├── matching.py          stage 2: page and object correspondence, Hungarian
│   │   └── engine.py            orchestration, per-page traces
│   │
│   ├── delta/
│   │   ├── types.py             ChangeType — shared vocabulary
│   │   ├── engine.py            classification, thresholds, confidence
│   │   ├── model.py             Delta / DeltaEntry, self-serialising to JSON
│   │   └── report.py            the human-readable half
│   │
│   ├── chat/
│   │   ├── index.py             BM25 over rev A, rev B, delta report
│   │   └── answer.py            grounded answers, citations verified
│   │
│   ├── llm/                     provider-agnostic client, cached + instrumented
│   ├── observability/           tracer, JSON logging, token pricing
│   ├── store/artifacts.py       content-addressed cache
│   └── samples/                 sample generation and self-verification
│
├── eval/
│   ├── run_eval.py              make eval — scorecard + regression diff
│   ├── metrics.py               P/R/F1, granularity-aware matching
│   ├── judge.py                 LLM judge + validation against human labels
│   ├── datasets/                Q&A ground truth, judge validation set
│   └── results/latest.json      the scorecard behind every number above
│
├── data/samples/                five labelled pairs + PROVENANCE.md
├── tools/                       CLIs behind the make targets
├── tests/                       153 tests, offline
└── out/export-gas-pid/          one worked example, committed
```
