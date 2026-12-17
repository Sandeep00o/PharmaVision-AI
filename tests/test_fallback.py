"""Tests for KG fallback behavior when RAG retrieval returns no chunks."""

import sys
from pathlib import Path
from typing import Any, List

import networkx as nx

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from graph.build_graph import DrugInteractionGraph
from guardrails.integration import safe_explain_drug_interaction
from llm.reasoning import DDIExplanation


class MockEmptyVectorStore:
    """Mock vector store returning zero chunks from search()."""

    def search(self, query: str, k: int = 5, filter_metadata=None):
        return []


class MockLLMReasoner:
    """Mock LLM reasoner verifying fallback chunk delivery."""

    def explain_interaction(
        self,
        query: str,
        retrieved_chunks: List[Any],
        kg_severity: str = "Unknown",
        kg_interaction_type: str = "Unknown",
        symptoms: str = "None reported",
    ) -> DDIExplanation:
        fallback_chunk = next(
            (c for c in retrieved_chunks if c.metadata.get("source_id") == "kg_fallback"),
            None,
        )
        assert fallback_chunk is not None, "Expected synthetic KG fallback chunk"
        return DDIExplanation(
            interaction_type=kg_interaction_type,
            severity=kg_severity,
            mechanism="Inferred from graph",
            clinical_effect="Inferred from graph",
            recommendation="Monitor",
            explanation_text=f"Generated from fallback: {fallback_chunk.text}",
            source_trace={"num_sources": 1, "sources": [{"source": "Knowledge Graph (Fallback)"}]},
            drugs=["DRUG_A", "DRUG_B"],
        )


def test_fallback():
    """Verify safe_explain_drug_interaction falls back to KG edge data when RAG returns empty."""
    g = nx.Graph()
    g.add_node("DRUG_A", type="drug")
    g.add_node("DRUG_B", type="drug")
    g.add_edge(
        "DRUG_A",
        "DRUG_B",
        severity="MAJOR",
        interaction_type="PD",
        mechanism="Test Mechanism",
        clinical_effect="Test Effect",
        recommendation="Avoid",
    )

    graph = DrugInteractionGraph(g)
    vs = MockEmptyVectorStore()
    llm = MockLLMReasoner()

    explanation = safe_explain_drug_interaction(
        drug1="Drug_A",
        drug2="Drug_B",
        vector_store=vs,
        llm_reasoner=llm,
        graph=graph,
    )

    assert explanation.severity == "MAJOR"
    assert explanation.interaction_type == "PD"
    assert "Generated from fallback:" in explanation.explanation_text
    assert "Test Mechanism" in explanation.explanation_text
    assert "DISCLAIMER" in explanation.explanation_text
