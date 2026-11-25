import abc
import re
from typing import List

from app.retrieval.sparse import BM25SparseEncoder
from app.services.vector_store import RetrievedNode

_NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_ABSTENTION_PHRASES = (
    "no relevant document passages",
    "not found in the retrieved",
    "cannot be determined",
    "insufficient evidence",
    "do not contain enough information",
)


class BaseClaimVerifier(abc.ABC):
    """Abstract interface for claim-level evidence support verification (C signal)."""

    @abc.abstractmethod
    async def verify_claim_support(
        self,
        draft_answer: str,
        evidence: List[RetrievedNode],
    ) -> float:
        """Return a normalized claim support score C in [0.0, 1.0]."""
        pass


class LexicalEntailmentVerifier(BaseClaimVerifier):
    """Fast, deterministic claim-level verifier checking numerical & lexical grounding.

    Splits the draft answer into sentences, strips citation tags, verifies that any
    reported numbers/percentages appear in the retrieved evidence, and scores
    token-level entailment against the evidence pool.
    """

    def __init__(self) -> None:
        self.sparse = BM25SparseEncoder()

    async def verify_claim_support(
        self,
        draft_answer: str,
        evidence: List[RetrievedNode],
    ) -> float:
        if not draft_answer or not evidence:
            return 0.0

        lowered = draft_answer.lower()
        if any(phrase in lowered for phrase in _ABSTENTION_PHRASES):
            return 0.0

        # Strip [Source: ...] citation tags before checking claim grounding
        clean_answer = re.sub(r"\[Source:[^\]]+\]", "", draft_answer).strip()
        if not clean_answer:
            return 0.0

        evidence_text = " ".join(node.content for node in evidence)
        evidence_numbers = set(_NUMBER_PATTERN.findall(evidence_text))
        answer_numbers = set(_NUMBER_PATTERN.findall(clean_answer))

        # Penalize fabricated numbers not present in any retrieved evidence
        number_score = 1.0
        if answer_numbers:
            supported_nums = sum(1 for n in answer_numbers if n in evidence_numbers)
            number_score = supported_nums / len(answer_numbers)

        # Sentence-level lexical entailment against best-matching evidence node
        sentences = [s.strip().rstrip(".!?") for s in re.split(r"(?<=[.!?])\s+", clean_answer) if len(s.strip().split()) >= 3]
        if not sentences:
            lex_score = self.sparse.score_pair(clean_answer, evidence_text)
        else:
            sent_scores = []
            for sent in sentences:
                best = max(self.sparse.score_pair(sent, node.content) for node in evidence)
                sent_scores.append(best)
            lex_score = sum(sent_scores) / len(sent_scores)

        combined = 0.55 * lex_score + 0.45 * number_score
        return round(max(0.0, min(1.0, combined)), 4)

