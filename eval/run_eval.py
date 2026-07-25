#!/usr/bin/env python3
"""The eval harness. One command, one scorecard, comparable across runs.

    make eval

Scores the delta against labelled ground truth, scores chat answers for correctness,
groundedness and citation accuracy, validates the judge against human labels, writes a
timestamped scorecard, and diffs against the previous run.

The run-over-run diff is the point. A scorecard that cannot show whether a change helped or
hurt is a number, not an instrument -- and "can your eval catch a regression you introduce
tomorrow?" is a question this has to answer with evidence rather than intent.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from config import Config  # noqa: E402
from eval.judge import Judge, validate_judge  # noqa: E402
from eval.metrics import aggregate, score_delta  # noqa: E402
from observability.logging import configure_logging  # noqa: E402
from pipeline import Pipeline  # noqa: E402
from samples.groundtruth import GroundTruthPair  # noqa: E402

RESULTS_DIR = REPO_ROOT / "eval" / "results"
DATASETS = REPO_ROOT / "eval" / "datasets"

#: Predictions below this are excluded from the headline figures. Reported at 0.0 as well,
#: so the effect of trusting the confidence signal is visible rather than assumed.
REVIEW_THRESHOLD = 0.5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", help="score a single pair instead of all of them")
    parser.add_argument("--no-chat", action="store_true", help="skip the question answering")
    parser.add_argument("--no-judge", action="store_true", help="skip LLM grading")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(logging.INFO if args.verbose else logging.ERROR)
    config = Config()
    pipeline = Pipeline(config)
    started = time.time()

    truths = _load_truths(config, args.pair)
    if not truths:
        print("error: no ground truth found; run `make samples` first", file=sys.stderr)
        return 1

    runs = {}
    delta_scores = []
    delta_scores_all = []

    print("Delta")
    for truth in truths:
        run = pipeline.run(truth.pid_a, truth.pid_b)
        runs[truth.pair_id] = run

        scored = score_delta(truth, run.delta.entries, confidence_threshold=REVIEW_THRESHOLD)
        raw = score_delta(truth, run.delta.entries, confidence_threshold=0.0)
        delta_scores.append(scored)
        delta_scores_all.append(raw)
        _print_delta_row(scored, raw)

    chat_results = _score_chat(pipeline, runs, args) if not args.no_chat else None
    judge_agreement = (
        validate_judge(
            Judge(pipeline.llm, config.judge_model), DATASETS / "judge_validation.json"
        )
        if not (args.no_chat or args.no_judge)
        else {"available": False, "reason": "judging disabled"}
    )

    scorecard = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - started, 1),
        "config_fingerprint": config.fingerprint(),
        "models": {
            "chat": config.llm_model,
            "vision": config.vlm_model,
            "judge": config.judge_model,
        },
        "review_threshold": REVIEW_THRESHOLD,
        "pairs_scored": sorted(t.pair_id for t in truths),
        "delta": {
            "at_review_threshold": aggregate(delta_scores),
            "unfiltered": aggregate(delta_scores_all),
            "per_pair": [s.to_dict() for s in delta_scores],
        },
        "chat": chat_results,
        "judge_validation": judge_agreement,
    }

    _print_summary(scorecard)
    previous = _latest(RESULTS_DIR)
    _print_regression(scorecard, previous)
    path = _write(scorecard)
    print(f"\n  scorecard: {path}")
    return 0


# -- delta ------------------------------------------------------------------


def _load_truths(config: Config, only: str | None) -> list[GroundTruthPair]:
    truths = [
        GroundTruthPair.read(path)
        for path in sorted(config.samples_dir.glob("*/ground_truth.json"))
    ]
    return [t for t in truths if not only or t.pair_id == only]


def _print_delta_row(scored, raw) -> None:
    o = scored.overall
    print(
        f"  {scored.pair_id:22s} {scored.source_format:12s} "
        f"P {o.precision:.2f}  R {o.recall:.2f}  F1 {o.f1:.2f}   "
        f"(unfiltered F1 {raw.overall.f1:.2f})   "
        f"probes {scored.probes - scored.probe_violations}/{scored.probes} clean"
    )


# -- chat -------------------------------------------------------------------


def _score_chat(pipeline: Pipeline, runs: dict, args) -> dict[str, object]:
    dataset = json.loads((DATASETS / "qa.json").read_text(encoding="utf-8"))
    questions = [q for q in dataset["questions"] if q["pair_id"] in runs]
    if not questions:
        return {"available": False, "reason": "no questions for the scored pairs"}

    judge = None if args.no_judge else Judge(pipeline.llm, pipeline.config.judge_model)
    sessions = {pair_id: pipeline.chat(run) for pair_id, run in runs.items()}

    records = []
    print("\nChat")
    for question in questions:
        with pipeline.tracer.trace("eval_chat", question_id=question["id"]):
            answer = sessions[question["pair_id"]].ask(question["question"])

        verdict = (
            judge.grade(question["question"], question["expected"], answer.text)
            if judge
            else None
        )
        # Refusal behaviour is checked deterministically, not judged: whether the system
        # declined is a fact about the answer, and a question that must be refused is
        # exactly where a judge's leniency would hide the failure.
        refusal_correct = answer.refused == question["expect_refusal"] or (
            question["expect_refusal"] and not answer.cited
        )

        records.append(
            {
                "id": question["id"],
                "pair_id": question["pair_id"],
                "question": question["question"],
                "answer": answer.text,
                "verdict": verdict.verdict if verdict else None,
                "verdict_reason": verdict.reason if verdict else None,
                "score": verdict.score if verdict else None,
                "grounded": answer.grounded,
                "cited": answer.cited,
                "refused": answer.refused,
                "expect_refusal": question["expect_refusal"],
                "refusal_correct": refusal_correct,
                "invalid_citations": answer.invalid_citations,
                "citations": answer.citations,
            }
        )
        mark = "ok " if refusal_correct and (not verdict or verdict.score >= 0.5) else "FAIL"
        print(
            f"  {mark} {question['id']}  {(verdict.verdict if verdict else 'ungraded'):9s} "
            f"grounded={answer.grounded!s:5s} cited={answer.cited!s:5s} "
            f"{question['question'][:52]}"
        )

    graded = [r for r in records if r["score"] is not None]
    must_cite = [r for r in records if not r["expect_refusal"]]

    return {
        "available": True,
        "questions": len(records),
        "correctness": round(sum(r["score"] for r in graded) / len(graded), 4) if graded else None,
        # Groundedness is deterministic: did any citation fail to resolve to a passage that
        # was actually retrieved.
        "groundedness": round(sum(r["grounded"] for r in records) / len(records), 4),
        "citation_rate": round(sum(r["cited"] for r in must_cite) / len(must_cite), 4)
        if must_cite
        else None,
        "hallucinated_citations": sum(len(r["invalid_citations"]) for r in records),
        "refusal_accuracy": round(sum(r["refusal_correct"] for r in records) / len(records), 4),
        "records": records,
    }


# -- reporting --------------------------------------------------------------


def _print_summary(scorecard: dict) -> None:
    delta = scorecard["delta"]["at_review_threshold"]
    print("\nScorecard")
    print(f"  delta overall            {_fmt(delta['overall'])}")
    for fmt, score in delta["by_format"].items():
        print(f"    {fmt:22s} {_fmt(score)}")
    probes = delta["probes"]
    print(
        f"  unchanged probes         {probes['total'] - probes['violations']}/{probes['total']} "
        f"clean (a violation is a false positive on content that provably did not change)"
    )

    chat = scorecard.get("chat")
    if chat and chat.get("available"):
        print(f"  chat correctness         {chat['correctness']}")
        print(f"  groundedness             {chat['groundedness']}")
        print(f"  citation rate            {chat['citation_rate']}")
        print(f"  refusal accuracy         {chat['refusal_accuracy']}")
        print(f"  hallucinated citations   {chat['hallucinated_citations']}")

    judge = scorecard.get("judge_validation", {})
    if judge.get("available"):
        print(
            f"  judge agreement          {judge['agreement']} over {judge['cases']} "
            f"human-labelled cases"
        )
        if judge["agreement"] < 0.8:
            print("    WARNING: judge agreement is low; discount the correctness figure")
    else:
        print(f"  judge agreement          not measured ({judge.get('reason', 'unknown')})")
        print("    correctness above is unvalidated and should be read with that in mind")


def _print_regression(current: dict, previous: dict | None) -> None:
    print("\nAgainst the previous run")
    if previous is None:
        print("  no previous scorecard; this run is the baseline")
        return

    # Comparable across runs means the same work, not just the same metric names. A
    # five-pair run against a one-pair baseline showed an 0.82 "regression" that was purely
    # a change of scope -- exactly the kind of false alarm that trains people to ignore the
    # diff.
    if previous.get("pairs_scored") != current.get("pairs_scored"):
        print("  previous run scored a different set of pairs; not comparable")
        print(f"    then: {', '.join(previous.get('pairs_scored') or ['?'])}")
        print(f"    now:  {', '.join(current.get('pairs_scored') or ['?'])}")
        return

    print(f"  previous: {previous.get('timestamp', '?')}")
    moved = False
    for label, path in [
        ("delta F1", ("delta", "at_review_threshold", "overall", "f1")),
        ("delta precision", ("delta", "at_review_threshold", "overall", "precision")),
        ("delta recall", ("delta", "at_review_threshold", "overall", "recall")),
        ("chat correctness", ("chat", "correctness")),
        ("groundedness", ("chat", "groundedness")),
    ]:
        before, after = _dig(previous, path), _dig(current, path)
        if before is None or after is None:
            continue
        change = after - before
        if abs(change) < 1e-9:
            continue
        moved = True
        arrow = "improved" if change > 0 else "REGRESSED"
        print(f"  {label:20s} {before:.4f} -> {after:.4f}  ({arrow} by {abs(change):.4f})")

    if not moved:
        print("  no metric moved")
    if previous.get("config_fingerprint") != current.get("config_fingerprint"):
        print("  note: configuration changed between runs, so thresholds are not comparable")


def _fmt(score: dict) -> str:
    return (
        f"P {score['precision']:.3f}  R {score['recall']:.3f}  F1 {score['f1']:.3f}   "
        f"(tp {score['tp']}, fp {score['fp']}, fn {score['fn']})"
    )


def _dig(payload: dict, path: tuple[str, ...]):
    current = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current if isinstance(current, (int, float)) else None


def _latest(directory: Path) -> dict | None:
    if not directory.exists():
        return None
    files = sorted(directory.glob("scorecard-*.json"))
    if not files:
        return None
    return json.loads(files[-1].read_text(encoding="utf-8"))


def _write(scorecard: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = scorecard["timestamp"].replace(":", "").replace("-", "")
    path = RESULTS_DIR / f"scorecard-{stamp}.json"
    path.write_text(json.dumps(scorecard, indent=2, sort_keys=True), encoding="utf-8")
    (RESULTS_DIR / "latest.json").write_text(
        json.dumps(scorecard, indent=2, sort_keys=True), encoding="utf-8"
    )
    return path


if __name__ == "__main__":
    raise SystemExit(main())
