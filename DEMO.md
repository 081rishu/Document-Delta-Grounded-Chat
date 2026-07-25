# Walkthrough

Everything below is real output, pasted unedited. Reproduce it with:

```bash
make install && make samples
make run PAIR=export-gas-pid
make chat PAIR=export-gas-pid Q="did any line sizes change, and by how much?"
make eval
```

The document is a real Export Gas Compressor P&ID supplied with the brief — 711 objects,
3,303 vector paths on one A3 sheet. Revision B was produced by applying scripted edits, so the
answer key is exact rather than eyeballed. Twelve changes were made.

---

## 1. The delta

```
$ make run PAIR=export-gas-pid

EXP-PID-26-RA -> EXP-PID-26-RB
  12 changes (12 above the review threshold)
    added     2
    modified  5
    moved     2
    removed   3

  report:  out/export-gas-pid/delta.md
  json:    out/export-gas-pid/delta.json
  trace:   runs/b937f2dcd2904013.jsonl
```

Twelve detected, twelve labelled. From `out/export-gas-pid/delta.md`:

```markdown
### Sheet 1

- **~** `3"-DO-56-9002-AC21-00` → `2"-DO-56-9002-AC21-00` — text in drawing_area · confidence 0.97
- **~** `3/4"-DC-57-9005-FC11S-00` → `1/2"-DC-57-9005-FC11S-00` — text in drawing_area · confidence 0.96
- **~** `4"-PV-26-9021-FC11S-38` → `6"-PV-26-9021-FC11S-38` — text in drawing_area · confidence 0.96
- **~** `63-900002-002` → `63-900002-003` — text in drawing_area · confidence 0.94
- **~** `43-900001-001` → `43-900001-002` — text in drawing_area · confidence 0.93

- **+** `SEE DWG 45` — text in drawing_area · confidence 0.69
- **+** `HOLD 38` — text in drawing_area · confidence 0.60

- **-** `3"-WC-40-9000-AC21-00` — text in drawing_area · confidence 0.90 · its closest candidate was claimed by a stronger match
- **-** `4"` — dimension in drawing_area · confidence 0.90 · its closest candidate was claimed by a stronger match
- **-** `56-900001-006` — text in drawing_area · confidence 0.90 · its closest candidate was claimed by a stronger match

- **>** `27-PY-0001BB` — symbol in drawing_area · confidence 0.67 · moved 5.5% of the sheet
- **>** `3"` — dimension in drawing_area · confidence 0.67 · moved 7.6% of the sheet
```

**What to notice.** These are *modifications*, not deletion-plus-insertion pairs. A retuned
line size stays one change because the two objects were matched before anything was
classified — the report says `4"-PV-26-9021-FC11S-38` **became** `6"-PV-…`, which is what an
engineer needs, rather than two unrelated facts to reconcile by eye.

Each entry carries the one number that explains its confidence. "Its closest candidate was
claimed by a stronger match" is not decoration: it means global assignment considered that
candidate, gave it to a better pairing, and this object was genuinely left over.

The machine-readable half is `delta.json`, same content, with full evidence per entry:

```json
{
  "change_type": "modified",
  "before": "4\"-PV-26-9021-FC11S-38",
  "after":  "6\"-PV-26-9021-FC11S-38",
  "confidence": 0.9593,
  "evidence": {
    "total": 0.9443, "text": 0.9545, "spatial": 0.7553, "type": 1.0,
    "structural": null, "margin": 0.1393, "extraction_confidence": 1.0,
    "registration": {"dx": 0.0, "dy": 0.0, "confidence": 1.0, "reason": "phase correlation"}
  }
}
```

Read that evidence: text similarity 0.95 (one character differs), spatial 0.76 (the
replacement is slightly wider, so the boxes do not overlap perfectly), and a margin of 0.14
over the next-best candidate. Extraction confidence 1.0 because it came from a PDF text
layer — which is why the OCR noise floor does not apply and a 0.95-similar string still
counts as changed.

---

## 2. Grounded chat

```
$ make chat PAIR=export-gas-pid Q="did any line sizes change, and by how much?"
```

> Yes, there were changes in line sizes between revisions A and B. Specifically, the line size
> changed from "3"-DO-56-9002-AC21-00" in revision A to "2"-DO-56-9002-AC21-00" in revision B,
> a reduction of 1 inch **[D:dlt_e2bf0b8ec74e]**. Additionally, the line size changed from
> "3/4"-DC-57-9005-FC11S-00" to "1/2"-DC-57-9005-FC11S-00", also a reduction **[D:dlt_397584f43318]**.
> Conversely, the line size changed from "4"-PV-26-9021-FC11S-38" to "6"-PV-26-9021-FC11S-38",
> an increase of 2 inches **[D:dlt_c77a3c4468d5]**.

Three citations, all resolving to real delta entries. **Every citation is checked against what
was actually retrieved** — a reference the model invents is reported as a hallucinated
citation, not quietly rendered. Across the twelve eval questions there were **zero**.

The system also declines when it should:

> **Q:** What is the design pressure of the flare knock-out drum?
>
> The design pressure of the flare knock-out drum is not mentioned in the provided excerpts
> from either revision. I cannot provide an answer based on the available information.

Refusal accuracy across the eval set is 0.92. Questions with no lexical hit at all are
declined *before* the model is called — handing it an irrelevant page and hoping it says "I
don't know" costs money and occasionally produces an invention instead.

---

## 3. The trace behind that answer

Every request writes `runs/<trace_id>.jsonl`, one line per span, appended as spans close so a
crash still leaves something readable.

```
  llm.call    4252.5ms ok   model=gpt-4o-mini-2024-07-18 in/out=9678/217 cost=$0.0015819 cached=False
  chat.ask    4253.3ms ok   retrieved=12 citations=3 grounded=True
  TRACE f521bda821254dcb  4253ms  tokens=9895  cost=$0.001582  spans=2
```

A full `make run` trace spans ingest → OCR → understanding → alignment → delta, carrying
per-stage timing, cache hit/miss, OCR regions skipped and why, match scores and runner-up
margins, and registration estimates. Two details that matter more than the format: an unknown
model costs `None` rather than `0.0`, so cost telemetry cannot look healthy while measuring
nothing; and a cache hit is recorded as a real call that cost nothing, keeping both the call
count and the cost total honest.

---

## 4. The scorecard

```
$ make eval

Delta
  export-gas-pid         native_pdf   P 1.00  R 1.00  F1 1.00   probes 2/3 clean
  klm-piping-spec        native_pdf   P 0.19  R 0.31  F1 0.24   probes 3/3 clean
  lift-gas-pid-scanned   scanned_pdf  P 0.03  R 0.58  F1 0.06   probes 1/3 clean
  rohm-datasheet         native_pdf   P 0.09  R 0.67  F1 0.15   probes 20/20 clean
  two-sheet-set          native_pdf   P 1.00  R 0.90  F1 0.95   probes 2/2 clean

Chat
  ok   qa_001  partial    grounded=True  cited=True   What changed between these two revisions?
  ok   qa_002  partial    grounded=True  cited=True   Did the size of line 4"-PV-26-9021-FC11S-38 change?
  ok   qa_003  partial    grounded=True  cited=True   What does the tag 26-PIT-9087 refer to?
  FAIL qa_004  correct    grounded=True  cited=True   What is the design pressure of the flare knock-out drum?
  ok   qa_005  correct    grounded=True  cited=True   Were any document references updated?
  ok   qa_006  partial    grounded=True  cited=True   What changed between these revisions of the datasheet?
  ok   qa_007  correct    grounded=True  cited=True   Did the electrical characteristics change?
  ok   qa_008  correct    grounded=True  cited=True   What is the part number this datasheet describes?
  ok   qa_009  partial    grounded=True  cited=True   What changed in this specification?
  ok   qa_010  correct    grounded=True  cited=False  Who is the author and what is their phone number?
  FAIL qa_011  incorrect  grounded=True  cited=False  Were the sheets reordered between revisions?
  ok   qa_012  partial    grounded=True  cited=True   What kind of document is this and what changed?

Scorecard
  delta overall            P 0.116  R 0.680  F1 0.198   (tp 34, fp 260, fn 16)
    native_pdf             P 0.415  R 0.711  F1 0.524   (tp 27, fp 38, fn 11)
    scanned_pdf            P 0.031  R 0.583  F1 0.058   (tp 7, fp 222, fn 5)
  unchanged probes         28/31 clean
  chat correctness         0.6667
  groundedness             1.0
  citation rate            0.9
  refusal accuracy         0.9167
  hallucinated citations   0
  judge agreement          0.8333 over 12 human-labelled cases
```

### Reading this honestly

**The result I'd point at first is `20/20` on the ROHM pair.** Those are twenty
pixel-identical pages of a real datasheet — dense technical content, verified identical by
rendering and hashing — on which the system reports nothing at all. Recall is easy to buy by
flagging more; not flagging is the harder half, and that is the only measurement here taken on
genuinely unmodified real data.

**The two drawing pairs are 1.00 and 0.95 F1** on documents with 711 and 1,597 objects,
including one where the sheets are swapped between revisions.

**The weak numbers are weak for reasons I can name.** ROHM and KLM precision is dominated by a
block-splitting limitation — a PDF writes replacement text into a new content stream, so an
edited clause number separates from the heading it precedes. The scanned pair is dominated by
67% OCR token recall. Both are diagnosed in the README, with the two fixes I built, measured,
and rejected because each traded a working pair for a broken one.

**Native and scanned are never averaged into one headline.** Doing so would hide exactly the
trade-off a reader needs to see.

**The judge is validated.** `judge agreement 0.83` is the LLM grader checked against twelve
hand-labelled verdicts on answers this system actually produced — including a correct refusal,
an incorrect refusal, and a fluent confident lie, which are the cases a judge is most likely to
get wrong. Without that number, "chat correctness 0.67" would have an unknown relationship to
whether the answers were any good.

### It catches regressions, and it has

`make eval` diffs against the previous run and refuses to compare runs that scored different
pairs — a five-pair run against a one-pair baseline once showed an 0.82 "regression" that was
purely a change of scope, which is exactly the false alarm that trains people to ignore the
diff.

```
Against the previous run
  delta F1             1.0000 -> 0.1823  (REGRESSED by 0.8177)
```

That output is real. It is what prompted the guard.

---

## 5. Aggregate metrics

```
$ make metrics

Time by stage  (summed across all requests)
  llm.call                   47     1068.6s     22735ms  25.9% ########
  ocr.region                 64     1015.9s     15873ms  24.6% #######
  ocr.enrich                110     1004.6s      9133ms  24.3% #######
  ingest.parse              113      348.5s      3084ms   8.4% ###
  align                      76      144.8s      1906ms   3.5% #
  understand                 84        8.5s       101ms   0.2% #
  delta                      71        0.4s         6ms   0.0% #

Model usage
  model calls            110
  tokens                 1,719,781
  total cost             $0.2161
  free from cache        133 of 160 requests (83%)

Failures  (1 of 160)
  PIDNotFound              1
    runs/2adc0b88bf084f15.jsonl  PIDNotFound: could not resolve PID 'THIS-PID-DOES-NOT-EXIST'
```

**The delta engine is 0.01% of runtime.** Essentially all cost and latency is OCR — which is
the whole argument for content-addressing it and committing the cache. The failure row is a
real traced failure, deliberately provoked: a bad PID leaves a typed error on both the span and
the trace, and names the PIDs that would have worked.

---

## 6. Reproducing without an API key

`.artifacts/ocr` and `.artifacts/llm` (730 KB, committed) hold every model response keyed by
input hash. A reviewer with no `OPENAI_API_KEY` gets byte-identical numbers — which matters
most for the scanned path, where OCR is billed per page and non-deterministic, and without the
cache those results could not be reproduced at all.

`make test` runs 153 tests offline. Several are regression tests for bugs found by running
against the real documents: a confidence conflation that silently swallowed real changes, a
vision model's self-reported 1.00 confidence being trusted on a line it misread, and 143
fictional "moves" that were our own positional error rather than anything in the document.
