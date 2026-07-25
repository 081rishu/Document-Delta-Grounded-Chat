#!/usr/bin/env python3
"""Build the labelled sample set.

    python tools/make_samples.py            # rebuild everything
    python tools/make_samples.py --list     # show what would be built

Produces, under data/samples/:
    <pair>/            revision A, revision B, ground_truth.json
    pids.json          the PID manifest the pipeline resolves against
    PROVENANCE.md      where every document came from and how it was made

Reproducible: the same seed selects the same edit targets and produces the same ground
truth, byte for byte. The generated PDFs are *not* byte-identical between runs -- PyMuPDF
writes a trailer /ID derived from the wall clock -- but their content is. What the eval
harness consumes is the ground truth, so a regenerated sample set scores identically.
Safe to re-run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from samples.degrade import PROFILES, degrade_pdf, has_text_layer
from samples.generate import (
    EditRecipe,
    document_summary,
    generate_pair,
    merge_documents,
    reorder_pages,
)
from samples.groundtruth import GroundTruthPair
from samples.real_pairs import build_real_pair, rohm_labels

DATA_DIR = REPO_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
SEED = 20260725

#: The one genuine revision pair: a ROHM datasheet reissued with replaced legal notices.
ROHM_DIR = SAMPLES_DIR / "rohm"
ROHM_REV_A = ROHM_DIR / "BH-1730FCV.pdf"  # 21pp, 2012 notice -- the earlier revision
ROHM_REV_B = ROHM_DIR / "1813319.pdf"  # 23pp, 2014 notices -- the later revision


@dataclass
class SampleSpec:
    pair_id: str
    pid_a: str
    pid_b: str
    title: str
    provenance: str
    base: Path | None = None  # None for pairs that are not script-generated
    recipe: EditRecipe | None = None
    spec_mode: bool = False
    degrade: str | None = None  # profile name; None means keep the native pair


def sample_specs() -> list[SampleSpec]:
    """The sample set.

    Chosen to exercise different parts of the pipeline rather than to be numerous: a dense
    drawing, the same kind of drawing through a scanner, a prose specification, and a
    multi-sheet document where a sheet is deleted between revisions.
    """
    return [
        SampleSpec(
            pair_id="export-gas-pid",
            base=DATA_DIR / "Export Gas Compressor-P&ID.pdf",
            pid_a="EXP-PID-26-RA",
            pid_b="EXP-PID-26-RB",
            title="Export Gas Compressor P&ID",
            provenance=(
                "Supplied with the assignment brief by email, 24 July 2026. "
                "Revision A is the file as received, unmodified."
            ),
            recipe=EditRecipe(modify=5, delete=3, add=2, move=2, rerender=3),
        ),
        SampleSpec(
            pair_id="lift-gas-pid-scanned",
            base=DATA_DIR / "Lift Gas compressor-P&ID.pdf",
            pid_a="LFT-PID-27-RA",
            pid_b="LFT-PID-27-RB",
            title="Lift Gas Compressor P&ID (scanned)",
            provenance=(
                "Supplied with the assignment brief by email, 24 July 2026. "
                "Both revisions rendered to raster and degraded to simulate a scan; "
                "neither has a text layer."
            ),
            recipe=EditRecipe(modify=5, delete=3, add=2, move=2, rerender=3),
            degrade="light",
        ),
        SampleSpec(
            pair_id="klm-piping-spec",
            base=DATA_DIR / "_candidates" / "klm_piping_spec.pdf",
            pid_a="KLM-PMS-01-RA",
            pid_b="KLM-PMS-01-RB",
            title="KLM piping materials engineering standard (12pp specification)",
            provenance=(
                "Downloaded 25 July 2026 from "
                "https://www.klmtechgroup.com/PDF/ess/"
                "PROJECT_STANDARDS_AND_SPECIFICATIONS_piping_materials_Rev01web.pdf "
                "-- publicly published engineering standard."
            ),
            recipe=EditRecipe(modify=6, delete=3, add=2, move=2, rerender=3),
            spec_mode=True,
        ),
    ]


def build_multisheet(recipe: EditRecipe) -> tuple[SampleSpec, Path]:
    """A two-sheet document whose revision B has its sheets reordered.

    Both source P&IDs are single-page, so without this the page-matching stage never runs
    and a delta engine that assumes sheet i maps to sheet i would look perfect.

    Reordering rather than deleting: deleting a sheet removes hundreds of objects that
    ground truth does not enumerate, and the engine would be penalised for correctly
    reporting them.
    """
    merged = SAMPLES_DIR / "_intermediate" / "merged_two_sheet.pdf"
    merge_documents(
        [DATA_DIR / "Export Gas Compressor-P&ID.pdf", DATA_DIR / "Lift Gas compressor-P&ID.pdf"],
        merged,
    )
    spec = SampleSpec(
        pair_id="two-sheet-set",
        base=merged,
        pid_a="SET-PID-2SH-RA",
        pid_b="SET-PID-2SH-RB",
        title="Two-sheet drawing set (sheets reordered between revisions)",
        provenance=(
            "Constructed by concatenating the two supplied P&IDs into one two-sheet "
            "document. Revision B additionally has its two sheets swapped, so sheet "
            "matching cannot assume sheet i maps to sheet i."
        ),
        recipe=recipe,
    )
    return spec, merged


def build_rohm(out_root: Path) -> tuple[SampleSpec, GroundTruthPair]:
    """The genuine revision pair. Copied into a pair directory, then hand-labelled.

    Kept alongside the scripted pairs deliberately: it is the only sample where the
    revisions are real, and twenty pixel-identical pages of dense technical content make it
    by far the strongest false-positive test in the set.
    """
    spec = SampleSpec(
        pair_id="rohm-datasheet",
        pid_a="ROHM-BH1730FVC-R2012",
        pid_b="ROHM-BH1730FVC-R2014",
        title="ROHM BH1730FVC ambient light sensor datasheet (genuine revision pair)",
        provenance=(
            "Two published revisions of the same ROHM datasheet, obtained 25 July 2026. "
            "Revision A carries the 2012 notice page; revision B carries the 2014 notices "
            "and two additional pages. Neither document was modified."
        ),
    )

    out_dir = out_root / spec.pair_id
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    rev_a = out_dir / f"{spec.pair_id}_revA.pdf"
    rev_b = out_dir / f"{spec.pair_id}_revB.pdf"
    rev_a.write_bytes(ROHM_REV_A.read_bytes())
    rev_b.write_bytes(ROHM_REV_B.read_bytes())

    truth = build_real_pair(
        rev_a,
        rev_b,
        pair_id=spec.pair_id,
        pid_a=spec.pid_a,
        pid_b=spec.pid_b,
        labels=rohm_labels(
            pages_a=document_summary(rev_a)["pages"],
            pages_b=document_summary(rev_b)["pages"],
        ),
        title=spec.title,
        provenance=spec.provenance,
    )
    truth.write(out_dir / "ground_truth.json")
    return spec, truth


def build(spec: SampleSpec, out_root: Path) -> GroundTruthPair:
    out_dir = out_root / spec.pair_id
    if out_dir.exists():
        shutil.rmtree(out_dir)

    truth = generate_pair(
        spec.base,
        out_dir,
        pair_id=spec.pair_id,
        pid_a=spec.pid_a,
        pid_b=spec.pid_b,
        recipe=spec.recipe,
        seed=SEED,
        spec_mode=spec.spec_mode,
    )
    truth.provenance["title"] = spec.title
    truth.provenance["source"] = spec.provenance
    truth.provenance["revision_a_stats"] = document_summary(out_dir / f"{spec.pair_id}_revA.pdf")

    if spec.degrade:
        profile = PROFILES[spec.degrade]
        details = {}
        for revision in ("A", "B"):
            native = out_dir / f"{spec.pair_id}_rev{revision}.pdf"
            scanned = out_dir / f"{spec.pair_id}_rev{revision}_scanned.pdf"
            details[revision] = degrade_pdf(native, scanned, profile, seed=SEED + ord(revision))
            if has_text_layer(scanned):
                raise RuntimeError(
                    f"{scanned.name} still has an extractable text layer -- it would not "
                    f"exercise the scanned path"
                )
            native.unlink()
            scanned.rename(native)
        truth.source_format = "scanned_pdf"
        truth.provenance["degradation"] = details
        truth.provenance["degradation_caveat"] = (
            "Scanner artifacts are modelled (skew, uneven illumination, blur, sensor "
            "noise, JPEG), not observed. Numbers on this pair measure robustness to the "
            "noise model we chose, not to a real scanner."
        )

    truth.write(out_dir / "ground_truth.json")
    return truth


def write_manifest(pairs: list[tuple[SampleSpec, GroundTruthPair]], out_root: Path) -> None:
    """The PID manifest -- how the pipeline resolves an opaque id to bytes."""
    entries: dict[str, dict[str, object]] = {}
    for spec, truth in pairs:
        for pid, revision in ((spec.pid_a, "A"), (spec.pid_b, "B")):
            entries[pid] = {
                "path": f"{spec.pair_id}/{spec.pair_id}_rev{revision}.pdf",
                "revision_label": revision,
                "format": truth.source_format,
                "metadata": {
                    "pair_id": spec.pair_id,
                    "title": spec.title,
                    "provenance": spec.provenance,
                },
            }
    (out_root / "pids.json").write_text(
        json.dumps({"pids": entries}, indent=2, sort_keys=True), encoding="utf-8"
    )


def write_provenance(pairs: list[tuple[SampleSpec, GroundTruthPair]], out_root: Path) -> None:
    lines = [
        "# Sample data provenance",
        "",
        "Regenerate with `make samples`.",
        "",
        "Reproducible, with one caveat stated precisely: the same seed selects the same edit",
        "targets and emits byte-identical `ground_truth.json`, so a regenerated sample set",
        "scores identically. The PDFs themselves are not byte-identical between runs, because",
        "PyMuPDF writes a trailer /ID derived from the wall clock. Content is unchanged.",
        "",
        "## Honest summary",
        "",
        "The sample set is deliberately of two kinds, because neither kind alone is enough.",
        "",
        "**Scripted pairs (4).** Base documents are real -- two P&IDs supplied with the",
        "assignment brief and a publicly published engineering standard -- but **the",
        "revisions are not**. Revision B is synthesised by applying scripted edits of the",
        "kind engineers actually make: retuned setpoints, resized lines, re-tagged",
        "instruments, renumbered notes. This buys *exact* object-level ground truth, because",
        "the answer key is recorded from the operations actually applied. It costs realism.",
        "",
        "**Genuine pair (1).** Two published revisions of the same ROHM datasheet, unmodified.",
        "Real revision history, but the changes are structural, so labels are hand-written at",
        "page and section granularity rather than per object. Weaker claims, honestly recorded",
        "-- every label declares its own `granularity` and the scorecard reports it.",
        "",
        "**Unchanged probes.** Every pair carries content that did *not* change: redrawn words",
        "in the scripted pairs, twenty pixel-identical pages in the genuine one. Anything the",
        "engine reports against a probe is a false positive. Without them, a system that",
        "flagged everything would score perfect recall.",
        "",
        "**Verification.** Scripted pairs are checked by reconstructing revision B's word",
        "multiset from revision A plus the labels; any unlabelled difference fails the build.",
        "Hand-written labels each carry a structural claim -- pages identical, differing, or",
        "present in one revision only -- checked against rendered page hashes. Ground truth",
        "that lies is worse than none, so the generator proves itself rather than being trusted.",
        "",
        "**Known limits.** Scanned artifacts are modelled (skew, illumination, blur, noise,",
        "JPEG), not captured from a real scanner. Scripted revisions are plausible, not",
        "observed. Replacement text renders in Helvetica rather than the original typeface;",
        "font is not used as a matching signal anywhere, so it cannot leak the answer.",
        "",
        "## Pairs",
        "",
    ]
    for spec, truth in pairs:
        counts = truth.counts()
        granularities = sorted({c.granularity.value for c in truth.changes})
        lines += [
            f"### `{spec.pair_id}` -- {spec.title}",
            "",
            f"- PIDs: `{spec.pid_a}` (Rev A) -> `{spec.pid_b}` (Rev B)",
            f"- Format: {truth.source_format}",
            f"- Source: {spec.provenance}",
            f"- Label granularity: {', '.join(granularities)}",
            (
                f"- Labelled changes: {sum(counts.values())} "
                f"({', '.join(f'{v} {k}' for k, v in sorted(counts.items()))})"
            ),
            f"- Unchanged probes: {len(truth.unchanged_probes)}",
            "",
        ]
    (out_root / "PROVENANCE.md").write_text("\n".join(lines), encoding="utf-8")


def _report(spec: SampleSpec, truth: GroundTruthPair) -> None:
    counts = truth.counts()
    granularities = sorted({c.granularity.value for c in truth.changes})
    print(
        f"  {spec.pair_id:24s} {truth.source_format:12s} "
        f"{sum(counts.values()):2d} changes, "
        f"{len(truth.unchanged_probes):2d} probes  "
        f"[{'/'.join(granularities)}]  "
        f"({', '.join(f'{v} {k}' for k, v in sorted(counts.items()))})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="show the sample set and exit")
    parser.add_argument("--out", type=Path, default=SAMPLES_DIR)
    args = parser.parse_args()

    specs = sample_specs()
    multisheet_spec, _ = (None, None) if args.list else build_multisheet(
        EditRecipe(modify=4, delete=2, add=2, move=2, rerender=2)
    )

    if args.list:
        for spec in specs:
            status = "OK" if spec.base and spec.base.exists() else "MISSING"
            print(f"  {spec.pair_id:24s} {status:8s} {spec.base}")
        rohm_ok = ROHM_REV_A.exists() and ROHM_REV_B.exists()
        print(f"  {'rohm-datasheet':24s} {'OK' if rohm_ok else 'MISSING':8s} {ROHM_DIR}")
        return 0

    missing = [s for s in specs if not (s.base and s.base.exists())]
    if missing:
        for spec in missing:
            print(f"error: base document not found: {spec.base}", file=sys.stderr)
        return 1

    all_specs = [*specs, multisheet_spec]
    built: list[tuple[SampleSpec, GroundTruthPair]] = []

    for spec in all_specs:
        truth = build(spec, args.out)
        # For the two-sheet pair, revision B additionally has its sheets swapped. Done
        # after the edits, so every labelled change moves with its sheet.
        if spec.pair_id == "two-sheet-set":
            rev_b = args.out / spec.pair_id / f"{spec.pair_id}_revB.pdf"
            mapping = reorder_pages(rev_b, rev_b, order=[1, 0])
            for change in [*truth.changes, *truth.unchanged_probes]:
                if change.page_b is not None:
                    change.page_b = mapping[change.page_b]
            truth.provenance["sheet_reorder"] = (
                "Sheets swapped in revision B after edits were applied: revision A sheet 1 "
                "is revision B sheet 2 and vice versa. Ground truth records page_a and "
                "page_b separately, so a delta engine that assumes sheet i maps to sheet i "
                "will mislabel every change on this pair."
            )
            truth.write(args.out / spec.pair_id / "ground_truth.json")

        built.append((spec, truth))
        _report(spec, truth)

    # The genuine revision pair, if its source documents are present.
    if ROHM_REV_A.exists() and ROHM_REV_B.exists():
        rohm_spec, rohm_truth = build_rohm(args.out)
        built.append((rohm_spec, rohm_truth))
        _report(rohm_spec, rohm_truth)
    else:
        print(
            f"  note: skipping the genuine revision pair; expected {ROHM_REV_A.name} and "
            f"{ROHM_REV_B.name} in {ROHM_DIR}",
            file=sys.stderr,
        )

    write_manifest(built, args.out)
    write_provenance(built, args.out)

    intermediate = args.out / "_intermediate"
    if intermediate.exists():
        shutil.rmtree(intermediate)

    print(f"\n  manifest: {args.out / 'pids.json'}")
    print(f"  provenance: {args.out / 'PROVENANCE.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
