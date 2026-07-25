#!/usr/bin/env python3
"""Compare two document revisions and write a delta report.

    python tools/run_delta.py EXP-PID-26-RA EXP-PID-26-RB
    python tools/run_delta.py --pair export-gas-pid
    python tools/run_delta.py --list

Writes `delta.json` and `delta.md` to out/<pair>/, and a full trace to runs/<trace_id>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config import Config
from observability.logging import configure_logging
from pipeline import Pipeline


def _pairs(config: Config) -> dict[str, tuple[str, str]]:
    """Sample pairs, read from the ground truth so the CLI cannot drift from the data."""
    pairs: dict[str, tuple[str, str]] = {}
    for path in sorted(config.samples_dir.glob("*/ground_truth.json")):
        truth = json.loads(path.read_text(encoding="utf-8"))
        pairs[truth["pair_id"]] = (truth["pid_a"], truth["pid_b"])
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid_a", nargs="?", help="PID of the base revision")
    parser.add_argument("pid_b", nargs="?", help="PID of the revised document")
    parser.add_argument("--pair", help="a named sample pair instead of two PIDs")
    parser.add_argument("--list", action="store_true", help="list the sample pairs and exit")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "out")
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="skip text recovery from images (faster; loses content inside figures and scans)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(logging.INFO if args.verbose else logging.WARNING)
    config = Config()
    pairs = _pairs(config)

    if args.list:
        for name, (a, b) in pairs.items():
            print(f"  {name:24s} {a} -> {b}")
        return 0

    if args.pair:
        if args.pair not in pairs:
            print(
                f"error: unknown pair {args.pair!r}; known: {', '.join(pairs) or '(none)'}",
                file=sys.stderr,
            )
            return 1
        pid_a, pid_b = pairs[args.pair]
        out_dir = args.out / args.pair
    elif args.pid_a and args.pid_b:
        pid_a, pid_b = args.pid_a, args.pid_b
        out_dir = args.out / f"{pid_a}__{pid_b}".replace("/", "_")
    else:
        parser.error("give two PIDs, or --pair NAME, or --list")

    pipeline = Pipeline(config, use_ocr=not args.no_ocr)
    run = pipeline.run(pid_a, pid_b)
    written = run.write(out_dir)

    counts = run.delta.counts()
    confident = [e for e in run.delta.entries if e.confidence >= 0.5]

    print(f"\n{pid_a} -> {pid_b}")
    print(f"  {len(run.delta.entries)} changes ({len(confident)} above the review threshold)")
    for change, count in sorted(counts.items()):
        print(f"    {change:9s} {count}")
    print(f"\n  report:  {written['markdown']}")
    print(f"  json:    {written['json']}")
    print(f"  trace:   {config.runs_dir / (run.trace_id + '.jsonl')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
