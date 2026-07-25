"""LLM-as-judge for answer correctness, and validation of the judge itself.

Using a model to grade a model is only acceptable if you can show the grader agrees with a
human. The assignment says as much, and it is the difference between a number and a number
worth reading: an unvalidated judge produces a confident score whose relationship to the
truth is unknown, which is worse than no score because it will be believed.

So `judge_validation.json` holds hand-labelled verdicts on real answers, and `make eval`
reports the judge's agreement with them alongside every figure the judge produced. If
agreement is poor, the correctness numbers should be discounted -- and the scorecard says so
rather than leaving the reader to work it out.

Groundedness and citation accuracy are *not* judged. Whether a citation resolves to a
retrieved passage is a fact, checked deterministically. Only correctness -- does this answer
convey what the expected answer conveys -- needs judgement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from llm.base import LLMClient, LLMError, LLMRequest, LLMUnavailable

PROMPT_VERSION = "judge-v1"

_SYSTEM = (
    "You grade answers about engineering document revisions. You are strict about facts and "
    "lenient about wording."
)

_PROMPT = """Question: {question}

Expected answer (what a correct response must convey):
{expected}

Actual answer:
{actual}

Grade the actual answer. Return JSON only:
{{"verdict": "correct" | "partial" | "incorrect", "reason": "one sentence"}}

Rules:
- "correct": conveys the substance of the expected answer. Wording, ordering and extra
  detail do not matter. Missing a minor example does not matter.
- "partial": gets the main point but omits something the expected answer treats as
  important, or hedges where the expected answer is definite.
- "incorrect": contradicts the expected answer, or claims facts the expected answer says are
  not available.
- If the expected answer says a correct response declines to answer, then declining is
  "correct" and supplying an answer anyway is "incorrect".
"""


@dataclass
class Verdict:
    verdict: str  # "correct" | "partial" | "incorrect" | "unavailable"
    reason: str = ""

    @property
    def score(self) -> float:
        return {"correct": 1.0, "partial": 0.5}.get(self.verdict, 0.0)


class Judge:
    def __init__(self, client: LLMClient, model: str) -> None:
        self.client = client
        self.model = model

    def grade(self, question: str, expected: str, actual: str) -> Verdict:
        request = LLMRequest(
            prompt=_PROMPT.format(question=question, expected=expected, actual=actual),
            system=_SYSTEM,
            model=self.model,
            temperature=0.0,
            response_format="json",
            prompt_version=PROMPT_VERSION,
        )
        try:
            response = self.client.complete(request)
        except (LLMError, LLMUnavailable) as exc:
            return Verdict("unavailable", str(exc))

        try:
            payload = json.loads(response.text)
        except json.JSONDecodeError:
            return Verdict("unavailable", "judge returned unparseable JSON")

        verdict = str(payload.get("verdict", "")).lower().strip()
        if verdict not in {"correct", "partial", "incorrect"}:
            return Verdict("unavailable", f"judge returned unknown verdict {verdict!r}")
        return Verdict(verdict, str(payload.get("reason", "")))


def validate_judge(judge: Judge, path: Path) -> dict[str, object]:
    """Agreement between the judge and hand-labelled verdicts.

    Reported next to every judged figure. Without it, "chat correctness 0.83" is a number
    with no known relationship to whether the answers were any good.
    """
    if not path.exists():
        return {"available": False, "reason": f"no validation set at {path}"}

    cases = json.loads(path.read_text(encoding="utf-8")).get("cases", [])
    if not cases:
        return {"available": False, "reason": "validation set is empty"}

    agreements = 0
    scored = 0
    disagreements: list[dict[str, str]] = []

    for case in cases:
        verdict = judge.grade(case["question"], case["expected"], case["actual"])
        if verdict.verdict == "unavailable":
            continue
        scored += 1
        if verdict.verdict == case["human_verdict"]:
            agreements += 1
        else:
            disagreements.append(
                {
                    "question": case["question"],
                    "human": case["human_verdict"],
                    "judge": verdict.verdict,
                    "judge_reason": verdict.reason,
                }
            )

    return {
        "available": scored > 0,
        "cases": scored,
        "agreement": round(agreements / scored, 4) if scored else 0.0,
        "disagreements": disagreements,
    }
