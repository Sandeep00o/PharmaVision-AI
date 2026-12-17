"""Tests for FastAPI endpoints without triggering full dataset lifespan."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.main import app
from graph.build_graph import build_ddi_graph
from guardrails.safety import SafetyGuardrails
from ingestion.data_model import DrugInteraction, InteractionType, Severity
from llm.reasoning import DDIExplanation
from rag.chunking import TextChunk


def _setup_app_state():
    interactions = [
        DrugInteraction(
            drug1_name="ASPIRIN",
            drug2_name="WARFARIN",
            interaction_type=InteractionType.PHARMACODYNAMIC,
            severity=Severity.MAJOR,
            mechanism="Additive antiplatelet effect",
            clinical_effect="Increased bleeding risk",
            recommendation="Avoid concurrent use",
            source="test",
            source_id="0",
        ),
        DrugInteraction(
            drug1_name="WARFARIN",
            drug2_name="DIGOXIN",
            interaction_type=InteractionType.PHARMACOKINETIC,
            severity=Severity.MODERATE,
            mechanism="Displacement binding",
            clinical_effect="Elevated digoxin level",
            recommendation="Monitor digoxin",
            source="test",
            source_id="1",
        ),
    ]
    app.state.graph = build_ddi_graph(interactions)
    app.state.guardrails = SafetyGuardrails()

    chunk = TextChunk(
        text="ASPIRIN and WARFARIN have a MAJOR PHARMACODYNAMIC drug-drug interaction.",
        metadata={"severity": "major", "interaction_type": "pharmacodynamic", "source": "test", "source_id": "0"},
        chunk_id="c0",
        chunk_type="interaction",
    )
    mock_vs = MagicMock()
    mock_vs.search.return_value = [(chunk, 0.92)]
    app.state.vector_store = mock_vs

    mock_llm = MagicMock()
    mock_llm.explain_interaction.return_value = DDIExplanation(
        interaction_type="pharmacodynamic",
        severity="major",
        mechanism="Additive antiplatelet effect",
        clinical_effect="Increased bleeding risk",
        recommendation="Avoid concurrent use",
        estimated_duration="Effects persist for several days",
        explanation_text="Major pharmacodynamic interaction between aspirin and warfarin.",
        source_trace={"num_sources": 1, "sources": [{"source": "test", "source_id": "0"}]},
    )
    app.state.llm_reasoner = mock_llm


def test_health_endpoint():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_analyze_endpoint():
    _setup_app_state()
    client = TestClient(app)
    res = client.post(
        "/api/analyze",
        json={"drugs": ["Warfarin", "Aspirin", "Digoxin"], "symptoms": None},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["primary_alert"]["score"] == 4
    assert body["primary_alert"]["severity"] == "major"
    assert "DISCLAIMER" in body["primary_alert"]["explanation"]
    assert len(body["other_interactions"]) == 2


def test_ask_endpoint():
    _setup_app_state()
    client = TestClient(app)
    res = client.post("/api/ask", json={"query": "Does aspirin interact with warfarin?"})
    assert res.status_code == 200
    body = res.json()
    assert "Major pharmacodynamic interaction" in body["answer"]
    assert len(body["sources"]) == 1
