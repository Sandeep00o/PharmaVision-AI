
import sys
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from llm.reasoning import LLMReasoner, DDIExplanation
from guardrails.integration import safe_explain_drug_interaction
from rag.chunking import TextChunk

class TestNewFeatures(unittest.TestCase):
    def setUp(self):
        # Mock Vector Store
        self.mock_vector_store = MagicMock()
        
        # Mock Graph
        self.mock_graph = MagicMock()
        self.mock_graph.is_neo4j = False
        # Mock internal graph structure for direct access
        self.mock_graph.graph.has_edge.return_value = True
        self.mock_graph.graph.get_edge_data.return_value = {
            "severity": "Major",
            "interaction_type": "Pharmacokinetic"
        }
        
        # Mock LLM Reasoner
        self.mock_llm_reasoner = MagicMock()
        self.mock_llm_reasoner.generate.return_value = """
        INTERACTION TYPE: Pharmacokinetic
        SEVERITY: Major
        MECHANISM: Drug A increases levels of Drug B.
        CLINICAL EFFECT: Increased risk of bleeding.
        RECOMMENDATION: Monitor INR.
        SOURCE TRACE: Source 1
        """
        self.mock_llm_reasoner.explain_interaction = MagicMock(side_effect=self._mock_explain_interaction)

        # Mock Guardrails
        self.mock_guardrails = MagicMock()
        self.mock_guardrails.validate_input.return_value.is_valid = True
        self.mock_guardrails.sanitize_query.side_effect = lambda x: x
        self.mock_guardrails.check_data_availability.return_value.is_valid = True
        self.mock_guardrails.validate_explanation.return_value.warnings = []
        self.mock_guardrails.add_safety_disclaimer.side_effect = lambda x: x + "\nDisclaimer"

    def _mock_explain_interaction(self, query, retrieved_chunks, kg_severity, kg_interaction_type, symptoms, k=5):
        # Return a DDIExplanation that reflects the inputs for verification
        return DDIExplanation(
            interaction_type=kg_interaction_type,
            severity=kg_severity,
            mechanism="Mock mechanism",
            clinical_effect=f"Mock effect considering symptoms: {symptoms}",
            recommendation="Mock recommendation",
            explanation_text=f"Severity: {kg_severity}. Symptoms: {symptoms}",
            source_trace={"num_sources": 1, "sources": []}
        )

    def test_conflict_handling_integration(self):
        """Test that KG data is correctly retrieved and passed to the reasoner."""
        print("\n--- Test Conflict Handling Data Flow ---")
        
        # Setup specific mock for this test
        self.mock_graph.graph.get_edge_data.return_value = {
            "severity": "CONTRAINDICATED",
            "interaction_type": "Pharmacodynamic"
        }
        
        # Call function
        explanation = safe_explain_drug_interaction(
            "DrugA", "DrugB", 
            self.mock_vector_store, 
            self.mock_llm_reasoner, 
            graph=self.mock_graph,
            symptoms="None"
        )
        
        # Check if reasoner received the KG data
        self.mock_llm_reasoner.explain_interaction.assert_called_once()
        call_args = self.mock_llm_reasoner.explain_interaction.call_args[1]
        
        self.assertEqual(call_args['kg_severity'], "CONTRAINDICATED")
        self.assertEqual(call_args['kg_interaction_type'], "Pharmacodynamic")
        
        print(f"Verified KG Severity passed: {call_args['kg_severity']}")

    def test_symptoms_integration(self):
        """Test that symptoms are correctly passed to the reasoner."""
        print("\n--- Test Symptoms Data Flow ---")
        
        symptoms = "Headache, Nausea"
        
        # Call function
        explanation = safe_explain_drug_interaction(
            "DrugA", "DrugB", 
            self.mock_vector_store, 
            self.mock_llm_reasoner, 
            graph=self.mock_graph,
            symptoms=symptoms
        )
        
        # Check if reasoner received symptoms
        call_args = self.mock_llm_reasoner.explain_interaction.call_args[1]
        self.assertEqual(call_args['symptoms'], symptoms)
        
        print(f"Verified Symptoms passed: {call_args['symptoms']}")

if __name__ == '__main__':
    unittest.main()
