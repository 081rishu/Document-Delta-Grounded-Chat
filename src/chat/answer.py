"""Grounded answers: every claim traceable to a passage the system actually retrieved.

Grounding here is enforced, not requested. Asking a model to cite its sources produces
citations; it does not produce *correct* citations, and a plausible-looking reference to a
passage that was never retrieved is worse than no citation at all, because it survives
review. So every citation an answer makes is checked against the retrieved set, and one that
does not resolve is reported as a hallucinated reference rather than quietly rendered.

Refusal happens before the model is called, not after. If retrieval finds nothing above the
relevance floor, there is no answer to ground and the question is declined. Handing the model
an irrelevant page and hoping it says "I don't know" is a worse design: it costs money and
occasionally it improvises instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from chat.index import Passage, RetrievalIndex
from config import Config
from llm.base import LLMClient, LLMError, LLMRequest, LLMUnavailable
from observability.tracing import Tracer

PROMPT_VERSION = "chat-v1"

_SYSTEM = (
    "You answer questions about two revisions of an engineering document, using only the "
    "excerpts provided. You are precise, you quote tags and values exactly, and you never "
    "speculate about content you were not shown."
)

_TEMPLATE = """Question: {question}

Excerpts retrieved from the two revisions and from the delta report:

{context}

Answer the question using only these excerpts.

Rules:
- Cite every factual claim with the bracketed reference of the excerpt it came from, exactly
  as written, for example [{example}]. Put the citation immediately after the claim.
- Revision A is the base revision and revision B is the revised one. Say which you mean.
- If the excerpts do not contain the answer, say so plainly. Do not guess, and do not fall
  back on general engineering knowledge.
- Quote tag numbers, line numbers and values exactly as they appear.
- Be brief. Two or three sentences is usually enough.
"""

_CITATION = re.compile(r"\[([A-Z]+:[^\]]+)\]")


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str] = field(default_factory=list)
    #: Citations the model produced that match no retrieved passage. Surfaced rather than
    #: silently dropped: a fabricated reference is a specific, reportable failure.
    invalid_citations: list[str] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    refused: bool = False
    reason: str | None = None

    @property
    def grounded(self) -> bool:
        """Whether the answer references anything that does not exist.

        Deliberately not "has citations". The failure this guards against is a claim
        supported by a fabricated reference, which survives review because it looks checked.
        An answer with no citations is either a refusal or an admission that the excerpts do
        not cover the question -- both correct behaviour, and scoring them as grounding
        failures would push the system towards answering anyway.

        Whether an answer was *supported* is a separate question, reported as `cited`, and
        the eval harness scores the two independently.
        """
        return not self.invalid_citations

    @property
    def cited(self) -> bool:
        """Whether the answer actually pointed at evidence."""
        return bool(self.citations)

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "text": self.text,
            "citations": self.citations,
            "invalid_citations": self.invalid_citations,
            "retrieved": [p.citation for p in self.passages],
            "refused": self.refused,
            "reason": self.reason,
            "grounded": self.grounded,
            "cited": self.cited,
        }


class GroundedChat:
    def __init__(
        self, index: RetrievalIndex, client: LLMClient, config: Config, tracer: Tracer
    ) -> None:
        self.index = index
        self.client = client
        self.config = config
        self.tracer = tracer

    def ask(self, question: str) -> Answer:
        with self.tracer.span("chat.ask", question=question) as span:
            # Retrieval gets its own span rather than being folded into the answer. The
            # brief asks a trace to span ingest -> delta -> retrieve -> LLM -> answer, and
            # separating it is what makes a bad answer diagnosable: it distinguishes
            # "retrieval found the wrong passages" from "retrieval was fine and the model
            # misread them", which are different bugs with different fixes.
            with self.tracer.span("chat.retrieve", question=question) as retrieval_span:
                passages = self.index.search(
                    question, self.config.retrieval_top_k, self.config.retrieval_min_score
                )
                retrieval_span.set(
                    retrieved=len(passages),
                    sources=sorted({p.source for p in passages}),
                    top_k=self.config.retrieval_top_k,
                    min_score=self.config.retrieval_min_score,
                    citations_available=[p.citation for p in passages],
                )

            span.set(retrieved=len(passages), sources=sorted({p.source for p in passages}))

            if not passages:
                span.set(refused=True)
                return Answer(
                    question=question,
                    text=(
                        "I could not find anything in either revision or the delta report "
                        "that bears on that question."
                    ),
                    refused=True,
                    reason="no passage cleared the relevance threshold",
                )

            try:
                response = self._complete(question, passages)
            except LLMUnavailable as exc:
                span.set(refused=True, reason=str(exc))
                return Answer(
                    question=question,
                    text="No language model is available to answer this question.",
                    passages=passages,
                    refused=True,
                    reason=str(exc),
                )
            except LLMError as exc:
                span.set(status="error", reason=str(exc))
                return Answer(
                    question=question,
                    text=f"The question could not be answered: {exc}",
                    passages=passages,
                    refused=True,
                    reason=str(exc),
                )

            answer = self._validate(question, response, passages)
            span.set(
                citations=len(answer.citations),
                invalid_citations=len(answer.invalid_citations),
                grounded=answer.grounded,
            )
            return answer

    # -- internals ----------------------------------------------------------

    def _complete(self, question: str, passages: list[Passage]) -> str:
        context = "\n\n".join(f"{p.describe()}\n{p.text}" for p in passages)
        request = LLMRequest(
            prompt=_TEMPLATE.format(
                question=question, context=context, example=passages[0].citation
            ),
            system=_SYSTEM,
            model=self.config.llm_model,
            temperature=self.config.llm_temperature,
            prompt_version=PROMPT_VERSION,
        )
        return self.client.complete(request).text.strip()

    def _validate(self, question: str, text: str, passages: list[Passage]) -> Answer:
        """Check every citation against what was actually retrieved."""
        retrieved = {p.citation for p in passages}
        cited = _CITATION.findall(text)

        valid = [c for c in cited if c in retrieved]
        invalid = [c for c in cited if c not in retrieved]

        return Answer(
            question=question,
            text=text,
            citations=list(dict.fromkeys(valid)),
            invalid_citations=list(dict.fromkeys(invalid)),
            passages=passages,
        )
