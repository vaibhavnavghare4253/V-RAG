from app.generation.citation_builder import build_claim_citations
from app.services.vector_store import RetrievedNode


def test_build_claim_citations_maps_claims_to_best_sources():
    nodes = [
        RetrievedNode("p1", 0.70, "d1", "paper.pdf", "c1", 1, "text", "AdaptiveDocAI introduces modular retrieval."),
        RetrievedNode("p2", 0.85, "d1", "paper.pdf", "c2", 6, "chart", "Figure 4 shows 94.2% accuracy on DocVQA.", asset_id="a2"),
    ]
    answer = "AdaptiveDocAI introduces modular retrieval. Figure 4 shows 94.2% accuracy on DocVQA. [Source: paper.pdf, Page 6]"

    citations, mappings = build_claim_citations(answer, nodes)
    assert len(citations) == 2
    assert len(mappings) == 2
    assert mappings[0]["page_number"] == 1
    assert mappings[1]["page_number"] == 6
    assert mappings[1]["modality"] == "chart"
    assert mappings[1]["asset_id"] == "a2"

