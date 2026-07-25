#!/usr/bin/env python3
"""Aggregate metrics across every traced request.

    make metrics

Per-run trace files answer "what did the system do on this request". This answers the
questions you cannot see from one trace: where the time actually goes, what a comparison
costs, how much the cache is saving, and how often things fail.

Reads `runs/index.jsonl`, which the tracer appends to as each request closes. No separate
collection path, so the numbers here cannot drift from the traces they summarise.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--name", help="only requests with this trace name")
    args = parser.parse_args()

    index = args.runs / "index.jsonl"
    if not index.exists():
        print(f"no traces yet at {index}; run `make run` first", file=sys.stderr)
        return 1

    traces = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line]
    if args.name:
        traces = [t for t in traces if t.get("name") == args.name]
    if not traces:
        print("no traces matched", file=sys.stderr)
        return 1

    _requests(traces)
    _stages(traces)
    _cost(traces)
    _failures(traces)
    return 0


def _requests(traces: list[dict]) -> None:
    by_name: dict[str, list[float]] = defaultdict(list)
    for trace in traces:
        by_name[trace.get("name", "?")].append(trace.get("duration_ms") or 0.0)

    print(f"\nRequests  ({len(traces)} traced)")
    print(f"  {'name':22s} {'count':>6s} {'median':>10s} {'p95':>10s} {'max':>10s}")
    for name, durations in sorted(by_name.items(), key=lambda kv: -len(kv[1])):
        ordered = sorted(durations)
        p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
        print(
            f"  {name:22s} {len(durations):6d} {statistics.median(ordered):9.0f}ms "
            f"{p95:9.0f}ms {ordered[-1]:9.0f}ms"
        )


def _stages(traces: list[dict]) -> None:
    """Where the time goes. The answer is usually not where you expect."""
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for trace in traces:
        for stage, ms in (trace.get("stage_timings_ms") or {}).items():
            totals[stage] += ms
            counts[stage] += 1

    if not totals:
        return

    grand = sum(totals.values())
    print("\nTime by stage  (summed across all requests)")
    print(f"  {'stage':22s} {'calls':>6s} {'total':>11s} {'mean':>10s}  share")
    for stage, total in totals.most_common(12):
        share = total / grand if grand else 0
        bar = "#" * max(1, round(share * 30))
        print(
            f"  {stage:22s} {counts[stage]:6d} {total / 1000:10.1f}s "
            f"{total / counts[stage]:9.0f}ms  {share * 100:4.1f}% {bar}"
        )


def _cost(traces: list[dict]) -> None:
    """What a comparison costs, and what the cache is saving.

    The cached share is the number worth watching: OCR is billed per page and per tile, so
    on a repeat run it is the difference between cents and nothing.
    """
    total_cost = sum(t.get("total_cost_usd") or 0.0 for t in traces)
    total_tokens = sum(t.get("total_tokens") or 0 for t in traces)
    calls = sum(t.get("llm_calls") or 0 for t in traces)
    billed = [t for t in traces if (t.get("total_cost_usd") or 0) > 0]

    print("\nModel usage")
    print(f"  model calls            {calls}")
    print(f"  tokens                 {total_tokens:,}")
    print(f"  total cost             ${total_cost:.4f}")
    if billed:
        costs = sorted(t["total_cost_usd"] for t in billed)
        print(f"  billed requests        {len(billed)} of {len(traces)}")
        print(f"  median billed request  ${statistics.median(costs):.4f}")
        print(f"  most expensive         ${costs[-1]:.4f}")
    print(
        f"  free from cache        {len(traces) - len(billed)} of {len(traces)} requests "
        f"({(len(traces) - len(billed)) / len(traces) * 100:.0f}%)"
    )


def _failures(traces: list[dict]) -> None:
    failed = [t for t in traces if t.get("status") == "error"]
    print(f"\nFailures  ({len(failed)} of {len(traces)})")
    if not failed:
        print("  none")
        return

    kinds = Counter((t.get("error") or {}).get("type", "?") for t in failed)
    for kind, count in kinds.most_common():
        print(f"  {kind:24s} {count}")
    print("\n  most recent:")
    for trace in failed[-3:]:
        error = trace.get("error") or {}
        print(f"    runs/{trace['trace_id']}.jsonl  {error.get('type')}: {error.get('message')}")


if __name__ == "__main__":
    raise SystemExit(main())
