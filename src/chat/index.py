"""Retrieval over both revisions and the delta report.

Three sources, deliberately kept distinct rather than merged into one corpus: revision A,
revision B, and the delta. A question like "what changed on sheet 3?" is answered from the
delta; "what does the titleblock say now?" from revision B; "what did it say before?" from
revision A. Merging them would make it impossible for an answer to be specific about *which
revision* it is describing, which is the one thing this system exists to be clear about.

Lexical retrieval (BM25), not embeddings. On these documents the query terms are the
document's own vocabulary -- tag numbers, line numbers, sheet references -- where exact token
matching is a strength rather than a limitation. "26-PIT-9087" has no useful semantic
neighbourhood; it either appears or it does not. Embeddings would add a per-run cost, a
provider dependency, and a source of drift, in exchange for fuzzy matching on strings whose
value is that they are precise.

Passages are regions, not objects. A single object is usually one label -- too small to answer
anything -- while a region is a coherent piece of the sheet with a name a reader recognises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from canonical.ids import normalize_text
from canonical.model import CanonicalDocument, ObjectType
from delta.model import Delta


@dataclass(frozen=True)
class Passage:
    """A retrievable slice, carrying everything an answer needs to cite it."""

    citation: str  # the exact token an answer must use, e.g. "A:p1:titleblock"
    source: str  # "A" | "B" | "DELTA"
    text: str
    page: int | None = None
    region: str | None = None
    entry_id: str | None = None  # set for delta passages

    def describe(self) -> str:
        """One line of context above the passage text, so the model knows what it is reading."""
        if self.source == "DELTA":
            return f"[{self.citation}] delta report entry"
        revision = "revision A (base)" if self.source == "A" else "revision B (revised)"
        where = f"sheet {self.page + 1}" if self.page is not None else "document"
        return f"[{self.citation}] {revision}, {where}, {self.region or 'content'}"


class RetrievalIndex:
    """BM25 over the three sources, with citations attached."""

    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self._by_citation = {p.citation: p for p in passages}
        tokenised = [_tokenise(p.text) for p in passages] or [[""]]
        self._bm25 = BM25Okapi(tokenised)

    @classmethod
    def build(
        cls, document_a: CanonicalDocument, document_b: CanonicalDocument, delta: Delta
    ) -> RetrievalIndex:
        passages = [
            *_document_passages(document_a, "A"),
            *_document_passages(document_b, "B"),
            *_delta_passages(delta),
        ]
        return cls(passages)

    def search(self, query: str, k: int, min_score: float) -> list[Passage]:
        """Best passages for a query, or nothing at all if none clear the bar.

        Returning nothing is a real answer. It is what lets the chat layer refuse instead of
        handing the model an irrelevant page and inviting it to improvise.
        """
        if not self.passages:
            return []

        scores = self._bm25.get_scores(_tokenise(query))
        ranked = sorted(zip(scores, self.passages, strict=True), key=lambda p: -p[0])
        best = ranked[0][0] if ranked else 0.0

        if best > 0:
            # Relative to the best hit: BM25 scores are not comparable across queries, so an
            # absolute floor would be meaningless.
            hits = [passage for score, passage in ranked[:k] if score >= best * min_score]
        else:
            hits = []

        if hits and not _asks_about_change(query):
            return hits

        # A question about what changed is answerable from the delta by construction, even
        # when it shares no vocabulary with the report's wording. "Did any line sizes
        # change?" retrieved nothing at all -- the passages say "changed from", and lexical
        # matching connects neither "sizes" to a size nor "change" to "changed" reliably --
        # so a real question about five real changes was refused.
        #
        # Stuffing the vocabulary into every delta passage was tried first and backfires:
        # a term present in every document has no discriminative power in BM25, so it scores
        # zero. Routing on the question's intent is explicit, cheap, and inspectable.
        if _asks_about_change(query):
            delta_hits = [p for p in self.passages if p.source == "DELTA"]
            merged = list(dict.fromkeys(hits + delta_hits))
            return merged[:k]

        return hits

    def resolve(self, citation: str) -> Passage | None:
        return self._by_citation.get(citation)


# -- passage construction ---------------------------------------------------


def _document_passages(document: CanonicalDocument, source: str) -> list[Passage]:
    passages: list[Passage] = []

    for page in document.pages:
        for region in page.regions:
            texts = [
                obj.content
                for obj in region.objects
                if obj.type is not ObjectType.GEOMETRY and obj.content.strip()
            ]
            if not texts:
                continue
            passages.append(
                Passage(
                    citation=f"{source}:p{page.index + 1}:{region.type.value}",
                    source=source,
                    text=" · ".join(texts),
                    page=page.index,
                    region=region.type.value,
                )
            )

    return passages


def _delta_passages(delta: Delta) -> list[Passage]:
    """One passage per change, so an answer can cite the specific change it is describing."""
    passages: list[Passage] = []

    for entry in delta.entries:
        page = entry.page_b if entry.page_b is not None else entry.page_a
        where = f"sheet {page + 1}" if page is not None else "document"
        parts = [
            f"{entry.change_type.value} {entry.object_type.value} on {where}",
            f"in the {entry.region}" if entry.region else "",
            f"was: {entry.before}" if entry.before else "",
            f"now: {entry.after}" if entry.after else "",
            entry.description,
            f"confidence {entry.confidence:.2f}",
        ]
        passages.append(
            Passage(
                citation=f"D:{entry.id}",
                source="DELTA",
                text=" · ".join(p for p in parts if p),
                page=page,
                region=entry.region,
                entry_id=entry.id,
            )
        )

    return passages


#: Words that mean "tell me about the delta". A question containing one of these is always
#: given the delta report, whatever the lexical scores say.
_CHANGE_WORDS = frozenset({
    "change", "changed", "changes", "differ", "different", "difference", "differences",
    "delta", "revision", "revised", "added", "removed", "deleted", "modified", "moved",
    "new", "updated", "amend", "amended", "supersede", "superseded",
})


def _asks_about_change(query: str) -> bool:
    # Punctuation is stripped before comparison: normalisation folds case and whitespace but
    # keeps punctuation, because a dimension's decimal point is load-bearing. That leaves
    # "change?" as a distinct token from "change", which silently defeated this check.
    words = {re.sub(r"[^a-z0-9]+", "", word) for word in normalize_text(query).split()}
    return bool(_CHANGE_WORDS & words)


#: Suffixes stripped to a common stem. Crude on purpose -- a real stemmer would be another
#: dependency, and the vocabulary here is engineering nouns, not prose.
_SUFFIXES = ("ing", "ed", "es", "s")


def _tokenise(text: str) -> list[str]:
    """Split on whitespace after normalisation, then widen the token in two ways.

    *Tag components.* A question about "PIT 9087" should reach an object written
    "26-PIT-9087", so hyphenated identifiers contribute their parts as well as the whole.
    Without this every tag is one opaque token and only an exact quotation retrieves it.

    *Crude stems.* Asking "did any line sizes change?" retrieved nothing at all against a
    delta whose passages say "changed from" -- "sizes" and "size", "change" and "changed"
    shared no token, so the question was refused despite five matching changes existing.
    Stripping a few suffixes is enough to connect a natural question to the report's wording.
    """
    tokens: list[str] = []
    for word in normalize_text(text).split():
        tokens.append(word)
        if "-" in word or "/" in word:
            tokens.extend(part for part in word.replace("/", "-").split("-") if part)
        tokens.extend(_stems(word))
    return tokens


def _stems(word: str) -> list[str]:
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return [word[: -len(suffix)]]
    return []
