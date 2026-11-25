import re
from typing import Dict, List, Optional


def normalize_answer(text: str) -> str:
    """Normalize text for QA Exact Match and F1 computation."""
    cleaned = re.sub(r"\[Source:[^\]]+\]", "", text or "")
    cleaned = re.sub(r"[^a-z0-9.%]+", " ", cleaned.lower()).strip()
    return cleaned


def compute_exact_match(prediction: str, gold: str) -> float:
    """Return 1.0 if normalized gold answer matches or is cleanly contained in prediction."""
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(gold)
    if not norm_gold:
        return 1.0 if not norm_pred else 0.0
    if norm_pred == norm_gold:
        return 1.0
    return 1.0 if norm_gold in norm_pred else 0.0


def compute_token_f1(prediction: str, gold: str) -> float:
    """Compute token-level F1 score between prediction and gold answer."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    overlap = sum(min(pred_tokens.count(w), gold_tokens.count(w)) for w in common)
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def compute_retrieval_metrics(
    retrieved_pages: List[int],
    gold_page: Optional[int],
    k: int = 3,
) -> Dict[str, float]:
    """Compute Recall@K, Precision@K, and Reciprocal Rank for a single query."""
    if gold_page is None:
        return {"recall_at_k": 0.0, "precision_at_k": 0.0, "rr": 0.0}

    top_k_pages = retrieved_pages[:k]
    hits = sum(1 for p in top_k_pages if p == gold_page)
    recall = 1.0 if hits > 0 else 0.0
    precision = hits / max(1, len(top_k_pages))
    rr = 0.0
    for rank, p in enumerate(top_k_pages, start=1):
        if p == gold_page:
            rr = 1.0 / rank
            break
    return {
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "rr": round(rr, 4),
    }


def compute_abstention_metrics(
    decisions: List[str],
    is_answerable: List[bool],
) -> Dict[str, float]:
    """Compute Abstention Precision, Abstention Recall, and False Abstention Rate."""
    tp = sum(1 for d, ans in zip(decisions, is_answerable) if d == "ABSTAIN" and not ans)
    fp = sum(1 for d, ans in zip(decisions, is_answerable) if d == "ABSTAIN" and ans)
    fn = sum(1 for d, ans in zip(decisions, is_answerable) if d != "ABSTAIN" and not ans)
    total_answerable = sum(1 for ans in is_answerable if ans)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    false_abstain_rate = fp / total_answerable if total_answerable > 0 else 0.0

    return {
        "abstention_precision": round(precision, 4),
        "abstention_recall": round(recall, 4),
        "false_abstention_rate": round(false_abstain_rate, 4),
    }

