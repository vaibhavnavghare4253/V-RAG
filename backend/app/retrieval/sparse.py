from collections import Counter
import hashlib
import math
import re
from typing import Dict, List, Tuple

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will",
    "with", "what", "which", "who", "whom", "this", "these", "those", "or", "but",
})


class BM25SparseEncoder:
    """Stateless BM25-inspired lexical term weighting and sparse similarity scorer."""

    def __init__(self, k1: float = 1.5):
        self.k1 = k1

    @staticmethod
    def tokenize(text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]

    def encode(self, text: str) -> Tuple[List[int], List[float]]:
        """Encode text into sorted (hashed_token_id, bm25_tf_weight) sparse vectors."""
        tokens = self.tokenize(text)
        if not tokens:
            return [], []
        counts = Counter(tokens)
        pairs: List[Tuple[int, float]] = []
        for term, tf in counts.items():
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest()
            term_id = int.from_bytes(digest, "little")
            weight = (tf * (self.k1 + 1.0)) / (tf + self.k1)
            pairs.append((term_id, float(weight)))
        pairs.sort(key=lambda x: x[0])
        # Deduplicate rare hash collisions
        dedup: Dict[int, float] = {}
        for tid, w in pairs:
            dedup[tid] = dedup.get(tid, 0.0) + w
        sorted_items = sorted(dedup.items())
        return [k for k, _ in sorted_items], [v for _, v in sorted_items]

    def score_pair(self, query: str, document: str) -> float:
        """Compute normalized BM25-style lexical overlap score in [0, 1]."""
        q_tokens = self.tokenize(query)
        d_tokens = self.tokenize(document)
        if not q_tokens or not d_tokens:
            return 0.0

        d_counts = Counter(d_tokens)
        q_unique = set(q_tokens)
        length_norm = 1.0 + 0.25 * math.log1p(len(d_tokens) / 50.0)

        raw_score = 0.0
        for term in q_unique:
            tf = d_counts.get(term, 0)
            if tf > 0:
                raw_score += (tf * (self.k1 + 1.0)) / (tf + self.k1 * length_norm)

        # Normalize so a 100% query-term match at tf=1 scores ~0.95 (clamped to 1.0 for higher tf)
        max_possible = float(len(q_unique))
        return min(1.0, raw_score / max(1e-6, max_possible))

