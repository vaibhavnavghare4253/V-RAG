from app.evaluation.metrics_calc import (
    compute_abstention_metrics,
    compute_exact_match,
    compute_retrieval_metrics,
    compute_token_f1,
)


def test_exact_match_and_token_f1():
    assert compute_exact_match("The model achieved 94.2% [Source: paper.pdf, Page 6]", "94.2%") == 1.0
    assert compute_exact_match("No match here", "94.2%") == 0.0
    assert compute_token_f1("94.2% accuracy", "94.2% accuracy") == 1.0
    assert 0.0 < compute_token_f1("Proposed achieved 94.2% accuracy", "94.2% accuracy") < 1.0


def test_retrieval_and_abstention_metrics():
    ret = compute_retrieval_metrics([1, 6, 8], gold_page=6, k=3)
    assert ret["recall_at_k"] == 1.0
    assert ret["rr"] == 0.5

    abs_m = compute_abstention_metrics(
        decisions=["ANSWER", "ANSWER", "ABSTAIN", "ABSTAIN"],
        is_answerable=[True, False, False, True],
    )
    assert abs_m["abstention_precision"] == 0.5
    assert abs_m["abstention_recall"] == 0.5
    assert abs_m["false_abstention_rate"] == 0.5

