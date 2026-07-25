#!/usr/bin/env python3
"""Ask questions about a document pair, grounded in both revisions and the delta.

    python tools/chat.py --pair export-gas-pid
    python tools/chat.py --pair export-gas-pid --question "what changed on sheet 1?"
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--question", help="ask one question and exit; omit for a session")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(logging.INFO if args.verbose else logging.ERROR)
    config = Config()

    manifest = config.samples_dir / args.pair / "ground_truth.json"
    if not manifest.exists():
        print(f"error: no sample pair {args.pair!r}", file=sys.stderr)
        return 1
    truth = json.loads(manifest.read_text(encoding="utf-8"))

    pipeline = Pipeline(config)
    run = pipeline.run(truth["pid_a"], truth["pid_b"])
    session = pipeline.chat(run)
    print(f"{truth['pid_a']} -> {truth['pid_b']}: {len(run.delta.entries)} changes\n")

    questions = [args.question] if args.question else _interactive()
    for question in questions:
        with pipeline.tracer.trace("chat", pair=args.pair) as trace:
            answer = session.ask(question)
        print(f"\n{answer.text}\n")
        if answer.citations:
            print(f"  sources: {', '.join(answer.citations)}")
        if answer.invalid_citations:
            print(f"  WARNING unresolvable citations: {', '.join(answer.invalid_citations)}")
        print(f"  trace: runs/{trace.trace_id}.jsonl")
    return 0


def _interactive():
    print("Ask a question, or an empty line to quit.")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not question:
            return
        yield question


if __name__ == "__main__":
    raise SystemExit(main())
