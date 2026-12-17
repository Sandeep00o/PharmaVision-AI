"""Tests for safety guardrails and safe orchestration wrappers."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from guardrails.integration import safe_explain_drug_interaction, safe_generate_ddi_explanation
from guardrails.safety import SafetyGuardrails
from llm.reasoning import DDIExplanation
from rag.chunking import TextChunk


def test_input_validation_and_sanitization():
    guardrails = SafetyGuardrails(max_query_length=50, max_drug_name_length=20)

    # Identical drugs rejected
    res = guardrails.validate_input(drug1="Aspirin", drug2="  aspirin ")
    assert not res.is_valid
    assert "cannot be the same" in res.error_message

    # XSS rejected and sanitized
    xss = "<script>alert(1)</script>warfarin"
    q_res = guardrails.validate_query(xss)
    assert not q_res.is_valid
    sanitized = guardrails.sanitize_query(xss)
    assert "<script" not in sanitized.lower()
    assert "warfarin" in sanitized.lower()


def test_validate_explanation_and_disclaimer():
    guardrails = SafetyGuardrails()
    exp = DDIExplanation(
        interaction_type="Pharmacodynamic",
        severity="Major",
        mechanism="Additive effect",
        clinical_effect="Bleeding",
        recommendation="Avoid",
        explanation_text="This combination is 100% effective and safe.",
        source_trace={"num_sources": 0, "sources": []},
    )
    res = guardrails.validate_explanation(exp)
    assert res.is_valid
    assert any("disclaimer" in w.lower() for w in res.warnings)
    assert any("misleading language" in w.lower() for w in res.warnings)
    assert any("no source trace" in w.lower() for w in res.warnings)

    with_disc = guardrails.add_safety_disclaimer(exp.explanation_text)
    assert "IMPORTANT MEDICAL DISCLAIMER" in with_disc


def test_safe_generate_ddi_explanation_searches_once():
    chunk = TextChunk(
        text="WARFARIN and ASPIRIN have a MAJOR interaction.",
        metadata={"severity": "major", "interaction_type": "pharmacodynamic", "source": "test", "source_id": "1"},
        chunk_id="c1",
        chunk_type="interaction",
    )
    mock_vs = MagicMock()
    mock_vs.search.return_value = [(chunk, 0.95)]

    mock_llm = MagicMock()
    mock_llm.explain_interaction.return_value = DDIExplanation(
        interaction_type="pharmacodynamic",
        severity="major",
        mechanism="Additive antiplatelet effect",
        clinical_effect="Bleeding",
        recommendation="Monitor closely",
        explanation_text="Major interaction detected.",
        source_trace={"num_sources": 1, "sources": [{"source": "test", "source_id": "1"}]},
    )

    result = safe_generate_ddi_explanation("What happens with warfarin and aspirin?", mock_vs, mock_llm)
    assert mock_vs.search.call_count == 1
    assert mock_llm.explain_interaction.call_count == 1
    assert "DISCLAIMER" in result.explanation_text


def test_safe_explain_normalizes_none_symptoms():
    chunk = TextChunk(
        text="WARFARIN and ASPIRIN interaction.",
        metadata={"severity": "major", "interaction_type": "pharmacodynamic"},
        chunk_id="c1",
        chunk_type="interaction",
    )
    mock_vs = MagicMock()
    mock_vs.search.return_value = [(chunk, 0.9)]
    mock_llm = MagicMock()
    mock_llm.explain_interaction.return_value = DDIExplanation(
        interaction_type="pharmacodynamic",
        severity="major",
        mechanism="Test",
        clinical_effect="Test",
        recommendation="Test",
        explanation_text="Test",
        source_trace={"num_sources": 1, "sources": []},
    )

    safe_explain_drug_interaction("Warfarin", "Aspirin", mock_vs, mock_llm, symptoms=None)
    assert mock_llm.explain_interaction.call_args.kwargs["symptoms"] == "None reported"
