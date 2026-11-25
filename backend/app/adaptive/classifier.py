from dataclasses import dataclass, field
import re
from typing import List


QUESTION_TYPES = (
    "TEXT",
    "TABLE",
    "CHART",
    "IMAGE",
    "MULTIMODAL",
    "COMPARISON",
    "UNKNOWN",
)


@dataclass
class QueryIntent:
    """Transparent classification output for adaptive retrieval routing."""

    question_type: str
    required_modalities: List[str]
    primary_modalities: List[str]
    referenced_labels: List[str] = field(default_factory=list)
    candidate_k: int = 10
    confidence: float = 0.85


_TABLE_CUES = re.compile(
    r"\b(table|tabular|row|rows|column|columns|cell|matrix|spreadsheet|numerical|tabulated)\b",
    re.IGNORECASE,
)
_CHART_CUES = re.compile(
    r"\b(chart|plot|graph|curve|histogram|bar\s+chart|line\s+graph|scatter|axis|axes|trend|epoch|peak|roc|auc)\b",
    re.IGNORECASE,
)
_IMAGE_CUES = re.compile(
    r"\b(figure|fig\.?|diagram|architecture|flowchart|image|screenshot|photo|illustration|schematic)\b",
    re.IGNORECASE,
)
_COMPARISON_CUES = re.compile(
    r"\b(compare|comparison|versus|vs\.?|difference|between|contrast|correlate|align)\b",
    re.IGNORECASE,
)
_TEXT_CUES = re.compile(
    r"\b(define|definition|explain|summarize|summary|what\s+is|who|why|abstract|conclusion|methodology|describe)\b",
    re.IGNORECASE,
)
_LABEL_PATTERN = re.compile(
    r"\b((?:figure|fig\.?|table|chart|section|eq\.?)\s*\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def classify_question(question: str) -> QueryIntent:
    """Classify a user question into intent category and required document modalities.

    Uses transparent lexical & structural pattern matching so routing decisions are
    deterministic, interpretable, and reproducible for research evaluation.
    """
    q = question.strip()
    if not q:
        return QueryIntent(
            question_type="UNKNOWN",
            required_modalities=["text", "table", "figure"],
            primary_modalities=["text"],
            candidate_k=10,
            confidence=0.5,
        )

    has_table = bool(_TABLE_CUES.search(q))
    has_chart = bool(_CHART_CUES.search(q))
    has_image = bool(_IMAGE_CUES.search(q))
    has_comparison = bool(_COMPARISON_CUES.search(q))
    has_text = bool(_TEXT_CUES.search(q))
    labels = [m.strip() for m in _LABEL_PATTERN.findall(q)]

    # Figure references paired with chart/numerical words lean toward chart + figure
    is_chart_fig = has_chart or (
        has_image and bool(re.search(r"\b(accuracy|score|value|rate|loss|percent|%)\b", q, re.I))
    )

    modality_hits = sum([has_table, is_chart_fig, has_image and not is_chart_fig])

    if has_comparison and (modality_hits >= 1 or len(labels) >= 2):
        # Cross-modal comparison (e.g., "Compare Figure 4 with Table 2" or "chart vs conclusion")
        modalities = ["text", "table", "chart", "figure"]
        primary = []
        if has_table:
            primary.append("table")
        if is_chart_fig:
            primary.append("chart")
        if has_image and "figure" not in primary:
            primary.append("figure")
        if has_text or not primary:
            primary.append("text")
        return QueryIntent(
            question_type="COMPARISON",
            required_modalities=modalities,
            primary_modalities=primary,
            referenced_labels=labels,
            candidate_k=15,
            confidence=0.9,
        )

    if modality_hits >= 2:
        return QueryIntent(
            question_type="MULTIMODAL",
            required_modalities=["text", "table", "chart", "figure"],
            primary_modalities=["table", "chart", "figure"],
            referenced_labels=labels,
            candidate_k=15,
            confidence=0.88,
        )

    if has_table:
        return QueryIntent(
            question_type="TABLE",
            required_modalities=["table", "text"],
            primary_modalities=["table"],
            referenced_labels=labels,
            candidate_k=10,
            confidence=0.9,
        )

    if is_chart_fig:
        return QueryIntent(
            question_type="CHART",
            required_modalities=["chart", "figure", "text"],
            primary_modalities=["chart"],
            referenced_labels=labels,
            candidate_k=10,
            confidence=0.9,
        )

    if has_image:
        return QueryIntent(
            question_type="IMAGE",
            required_modalities=["figure", "chart", "text"],
            primary_modalities=["figure"],
            referenced_labels=labels,
            candidate_k=10,
            confidence=0.85,
        )

    if has_text or len(q.split()) >= 3:
        return QueryIntent(
            question_type="TEXT",
            required_modalities=["text"],
            primary_modalities=["text"],
            referenced_labels=labels,
            candidate_k=8,
            confidence=0.85,
        )

    return QueryIntent(
        question_type="UNKNOWN",
        required_modalities=["text", "table", "figure"],
        primary_modalities=["text"],
        referenced_labels=labels,
        candidate_k=10,
        confidence=0.6,
    )

