from dataclasses import dataclass, field
import re
from typing import Dict, List, Tuple

from app.adaptive.classifier import QueryIntent
from app.retrieval.sparse import BM25SparseEncoder
from app.services.vector_store import RetrievedNode


@dataclass
class UncertaintyBreakdown:
    """Multi-factor uncertainty components and final calibrated score."""

    retrieval_relevance: float  # R in [0, 1]
    evidence_coverage: float    # E in [0, 1]
    claim_support: float        # C in [0, 1]
    modality_completeness: float  # M in [0, 1]
    uncertainty_score: float    # U in [0, 1] (higher = more uncertain)
    confidence: float           # 1 - U
    weights: Tuple[float, float, float, float] = (0.25, 0.30, 0.30, 0.15)
    missing_modalities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "R": self.retrieval_relevance,
            "E": self.evidence_coverage,
            "C": self.claim_support,
            "M": self.modality_completeness,
            "U": self.uncertainty_score,
            "confidence": self.confidence,
            "weights": list(self.weights),
            "missing_modalities": self.missing_modalities,
        }


def compute_retrieval_relevance(evidence: List[RetrievedNode]) -> float:
    """Compute normalized retrieval relevance R from top-K reranked scores."""
    if not evidence:
        return 0.0
    scores = sorted((max(0.0, min(1.0, n.score)) for n in evidence), reverse=True)
    top1 = scores[0]
    top3_mean = sum(scores[:3]) / min(3, len(scores))
    return round(0.6 * top1 + 0.4 * top3_mean, 4)


def compute_evidence_coverage(query: str, evidence: List[RetrievedNode]) -> float:
    """Compute query entity/term coverage E across retrieved evidence passages."""
    if not evidence:
        return 0.0
    q_tokens = set(BM25SparseEncoder.tokenize(query))
    if not q_tokens:
        return 1.0 if evidence else 0.0

    combined_text = " ".join(n.content for n in evidence)
    ev_tokens = set(BM25SparseEncoder.tokenize(combined_text))
    covered = sum(1 for t in q_tokens if t in ev_tokens)
    return round(covered / len(q_tokens), 4)


def compute_modality_completeness(
    intent: QueryIntent,
    evidence: List[RetrievedNode],
) -> Tuple[float, List[str]]:
    """Compute modality completeness M and return any missing primary modalities."""
    if not intent.primary_modalities:
        return (1.0 if evidence else 0.0), []
    if not evidence:
        return 0.0, list(intent.primary_modalities)

    retrieved_mods = {n.modality for n in evidence}
    missing = [m for m in intent.primary_modalities if m not in retrieved_mods]
    covered = len(intent.primary_modalities) - len(missing)
    score = covered / len(intent.primary_modalities)
    return round(score, 4), missing


def compute_uncertainty_score(
    query: str,
    intent: QueryIntent,
    evidence: List[RetrievedNode],
    claim_support: float,
    weights: Tuple[float, float, float, float] = (0.25, 0.30, 0.30, 0.15),
) -> UncertaintyBreakdown:
    """Calculate the 4-factor uncertainty score:
    U = w1(1-R) + w2(1-E) + w3(1-C) + w4(1-M)
    """
    w1, w2, w3, w4 = weights
    r = compute_retrieval_relevance(evidence)
    e = compute_evidence_coverage(query, evidence)
    c = max(0.0, min(1.0, claim_support))
    m, missing = compute_modality_completeness(intent, evidence)

    u = w1 * (1.0 - r) + w2 * (1.0 - e) + w3 * (1.0 - c) + w4 * (1.0 - m)
    u = round(max(0.0, min(1.0, u)), 4)

    return UncertaintyBreakdown(
        retrieval_relevance=r,
        evidence_coverage=e,
        claim_support=round(c, 4),
        modality_completeness=m,
        uncertainty_score=u,
        confidence=round(1.0 - u, 4),
        weights=weights,
        missing_modalities=missing,
    )

