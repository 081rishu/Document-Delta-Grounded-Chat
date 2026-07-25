# Delta report: `EXP-PID-26-RA` to `EXP-PID-26-RB`

Revision **A** to revision **B**.

| | Revision A | Revision B |
|---|---|---|
| PID | `EXP-PID-26-RA` | `EXP-PID-26-RB` |
| Format | native_pdf | native_pdf |
| Sheets | 1 | 1 |
| Objects | 711 | 710 |

## Summary

**12 changes** detected: 12 above the review threshold of 0.5, 0 below it.

| Change | Count |
|---|---|
| Modified | 5 |
| Added | 2 |
| Removed | 3 |
| Moved | 2 |

## How much to trust this

- Confidence combines how much the text is trusted, how strongly the two objects matched, and how far that match beat its runner-up. For an addition or removal it reflects whether anything in the other revision came close: an object whose best candidate fell just short of the matching threshold, and was not claimed by anyone else, is more likely a match we missed than a real change.

## Changes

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

## How this was computed

Sheets are matched by content fingerprint, never by page number, so a reordered or inserted sheet does not misreport every object on it. Objects are then paired across the two revisions by a combination of text similarity, position, type and table cell, solved globally rather than greedily. Only after pairing is anything classified as added, removed, modified or moved.

Thresholds in force: match 0.55, move 0.02, OCR noise floor 0.95.

The structural delta is deterministic: the same inputs produce the same changes, every run.
