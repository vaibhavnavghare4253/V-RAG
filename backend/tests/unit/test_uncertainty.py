import pytest

from app.adaptive.classifier import QueryIntent
from app.services.vector_store import RetrievedNode
from app.uncertainty.calibrator import UncertaintyCalibrator
from app.uncertainty.metrics import compute_uncertainty_score
from app.uncertainty.verifier import LexicalEntailmentVerifier


@pytest.mark.asyncio
async def test_lexical_entailment_verifier_grounding_vs_hallucination():
    verifier = LexicalEntailmentVerifier()
    evidence = [
        RetrievedNode("p1", 0.90, "d1", "paper.pdf", "c1", 4, "chart", "Figure 4 shows 94.2% accuracy on DocVQA.")
    ]

    supported = await verifier.verify_claim_support(
        "Figure 4 shows 94.2% accuracy on DocVQA. [Source: paper.pdf, Page 4]",
        evidence,
    )
    hallucinated = await verifier.verify_claim_support(
        "Figure 4 shows 99.9% accuracy on ImageNet.",
        evidence,
    )
    assert supported > 0.70
    assert hallucinated < supported


def test_four_factor_uncertainty_calculation():
    intent = QueryIntent(
        question_type="CHART",
        required_modalities=["chart", "text"],
        primary_modalities=["chart"],
    )
    evidence = [
        RetrievedNode("p1", 0.90, "d1", "paper.pdf", "c1", 4, "chart", "Figure 4 accuracy chart shows 94.2%.")
    ]

    bd_good = compute_uncertainty_score("What accuracy does Figure 4 chart show?", intent, evidence, claim_support=0.90)
    assert bd_good.modality_completeness == 1.0
    assert bd_good.uncertainty_score < 0.30

    bd_missing = compute_uncertainty_score("What accuracy does Figure 4 chart show?", intent, [], claim_support=0.0)
    assert bd_missing.uncertainty_score == 1.0
    assert "chart" in bd_missing.missing_modalities


def test_platt_calibration_ece_brier_and_risk_coverage():
    calibrator = UncertaintyCalibrator()
    raw_u = [0.10, 0.15, 0.20, 0.30, 0.60, 0.75, 0.85, 0.90]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]

    scale, bias = calibrator.fit_platt_scaling(raw_u, labels, lr=0.5, epochs=400)
    assert scale > 0

    calibrated_confs = [calibrator.predict_confidence(u) for u in raw_u]
    ece = calibrator.expected_calibration_error(calibrated_confs, labels, n_bins=4)
    brier = calibrator.brier_score(calibrated_confs, labels)
    assert ece < 0.20
    assert brier < 0.15

    curve = calibrator.risk_coverage_curve(calibrated_confs, labels, thresholds=[0.0, 0.5, 0.8])
    assert len(curve) == 3
    assert curve[0]["coverage"] == 1.0
    assert curve[-1]["selective_risk"] <= curve[0]["selective_risk"]

