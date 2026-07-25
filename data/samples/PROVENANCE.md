# Sample data provenance

Regenerate with `make samples`.

Reproducible, with one caveat stated precisely: the same seed selects the same edit
targets and emits byte-identical `ground_truth.json`, so a regenerated sample set
scores identically. The PDFs themselves are not byte-identical between runs, because
PyMuPDF writes a trailer /ID derived from the wall clock. Content is unchanged.

## Honest summary

The sample set is deliberately of two kinds, because neither kind alone is enough.

**Scripted pairs (4).** Base documents are real -- two P&IDs supplied with the
assignment brief and a publicly published engineering standard -- but **the
revisions are not**. Revision B is synthesised by applying scripted edits of the
kind engineers actually make: retuned setpoints, resized lines, re-tagged
instruments, renumbered notes. This buys *exact* object-level ground truth, because
the answer key is recorded from the operations actually applied. It costs realism.

**Genuine pair (1).** Two published revisions of the same ROHM datasheet, unmodified.
Real revision history, but the changes are structural, so labels are hand-written at
page and section granularity rather than per object. Weaker claims, honestly recorded
-- every label declares its own `granularity` and the scorecard reports it.

**Unchanged probes.** Every pair carries content that did *not* change: redrawn words
in the scripted pairs, twenty pixel-identical pages in the genuine one. Anything the
engine reports against a probe is a false positive. Without them, a system that
flagged everything would score perfect recall.

**Verification.** Scripted pairs are checked by reconstructing revision B's word
multiset from revision A plus the labels; any unlabelled difference fails the build.
Hand-written labels each carry a structural claim -- pages identical, differing, or
present in one revision only -- checked against rendered page hashes. Ground truth
that lies is worse than none, so the generator proves itself rather than being trusted.

**Known limits.** Scanned artifacts are modelled (skew, illumination, blur, noise,
JPEG), not captured from a real scanner. Scripted revisions are plausible, not
observed. Replacement text renders in Helvetica rather than the original typeface;
font is not used as a matching signal anywhere, so it cannot leak the answer.

## Pairs

### `export-gas-pid` -- Export Gas Compressor P&ID

- PIDs: `EXP-PID-26-RA` (Rev A) -> `EXP-PID-26-RB` (Rev B)
- Format: native_pdf
- Source: Supplied with the assignment brief by email, 24 July 2026. Revision A is the file as received, unmodified.
- Label granularity: object
- Labelled changes: 12 (2 added, 5 modified, 2 moved, 3 removed)
- Unchanged probes: 3

### `lift-gas-pid-scanned` -- Lift Gas Compressor P&ID (scanned)

- PIDs: `LFT-PID-27-RA` (Rev A) -> `LFT-PID-27-RB` (Rev B)
- Format: scanned_pdf
- Source: Supplied with the assignment brief by email, 24 July 2026. Both revisions rendered to raster and degraded to simulate a scan; neither has a text layer.
- Label granularity: object
- Labelled changes: 12 (2 added, 5 modified, 2 moved, 3 removed)
- Unchanged probes: 3

### `klm-piping-spec` -- KLM piping materials engineering standard (12pp specification)

- PIDs: `KLM-PMS-01-RA` (Rev A) -> `KLM-PMS-01-RB` (Rev B)
- Format: native_pdf
- Source: Downloaded 25 July 2026 from https://www.klmtechgroup.com/PDF/ess/PROJECT_STANDARDS_AND_SPECIFICATIONS_piping_materials_Rev01web.pdf -- publicly published engineering standard.
- Label granularity: object
- Labelled changes: 13 (2 added, 6 modified, 2 moved, 3 removed)
- Unchanged probes: 3

### `two-sheet-set` -- Two-sheet drawing set (sheets reordered between revisions)

- PIDs: `SET-PID-2SH-RA` (Rev A) -> `SET-PID-2SH-RB` (Rev B)
- Format: native_pdf
- Source: Constructed by concatenating the two supplied P&IDs into one two-sheet document. Revision B additionally has its two sheets swapped, so sheet matching cannot assume sheet i maps to sheet i.
- Label granularity: object
- Labelled changes: 10 (2 added, 4 modified, 2 moved, 2 removed)
- Unchanged probes: 2

### `rohm-datasheet` -- ROHM BH1730FVC ambient light sensor datasheet (genuine revision pair)

- PIDs: `ROHM-BH1730FVC-R2012` (Rev A) -> `ROHM-BH1730FVC-R2014` (Rev B)
- Format: native_pdf
- Source: Two published revisions of the same ROHM datasheet, obtained 25 July 2026. Revision A carries the 2012 notice page; revision B carries the 2014 notices and two additional pages. Neither document was modified.
- Label granularity: page, section
- Labelled changes: 3 (2 added, 1 modified)
- Unchanged probes: 20
