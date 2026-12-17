"""
Integration of Guardrails with LLM Reasoning Pipeline.

This module provides safe wrappers around LLM reasoning that include
guardrails and safety checks.
"""

import logging
from typing import Optional, Any

from guardrails.safety import SafetyGuardrails
from llm.reasoning import LLMReasoner, DDIExplanation, explain_drug_interaction, generate_ddi_explanation
from rag.retrieval import VectorStore
from rag.chunking import TextChunk

logger = logging.getLogger(__name__)


def safe_explain_drug_interaction(
    drug1: str,
    drug2: str,
    vector_store: VectorStore,
    llm_reasoner: LLMReasoner,
    graph: Optional[Any] = None,
    symptoms: str = "None reported",
    guardrails: Optional[SafetyGuardrails] = None,
    k: int = 5,
) -> DDIExplanation:
    """
    Safely explain drug interaction with guardrails applied.
    
    This function:
    1. Validates input (drug names)
    2. Sanitizes input
    3. Retrieves Ground Truth from Knowledge Graph (if provided)
    4. Checks data availability
    5. Generates explanation with Conflict Handling
    6. Validates output
    7. Adds safety disclaimer
    
    Args:
        drug1: First drug name.
        drug2: Second drug name.
        vector_store: VectorStore with embedded chunks.
        llm_reasoner: LLMReasoner instance.
        graph: Knowledge Graph object (DrugInteractionGraph).
        symptoms: Patient reported symptoms.
        guardrails: Optional SafetyGuardrails instance (creates one if not provided).
        k: Number of chunks to retrieve.
        
    Returns:
        DDIExplanation with guardrails applied.
    """
    if guardrails is None:
        guardrails = SafetyGuardrails()
    
    # Step 1: Validate input
    validation_result = guardrails.validate_input(drug1=drug1, drug2=drug2)
    if not validation_result.is_valid:
        logger.warning(f"Input validation failed: {validation_result.error_message}")
        return guardrails.handle_missing_data(
            query=f"{drug1} + {drug2}",
            retrieved_chunks=[],
            drug1=drug1, 
            drug2=drug2,
        )
    
    # Log warnings if any
    if validation_result.warnings:
        for warning in validation_result.warnings:
            logger.warning(f"Input validation warning: {warning}")
    
    # Normalize symptoms so None or blank strings don't leak into prompts
    symptoms_text = symptoms.strip() if isinstance(symptoms, str) and symptoms.strip() else "None reported"
    
    # Step 2: Sanitize input
    drug1_sanitized = guardrails.sanitize_query(drug1)
    drug2_sanitized = guardrails.sanitize_query(drug2)
    
    # NEW Step: Get Ground Truth from Knowledge Graph
    kg_severity = "Unknown"
    kg_interaction_type = "Unknown"
    kg_mechanism = ""
    kg_clinical_effect = ""
    kg_recommendation = ""
    
    if graph:
        try:
            # We assume the graph has a method to get interaction details
            # If not, we fall back to safe defaults
            # Using find_drug_interactions or similar helper from the graph module
            # Direct edge lookup would be better, let's try to access edge data directly
            # if the graph object exposes networkx graph
            # CRITICAL FIX: Normalize keys to UpperCase because Graph nodes are stored as UpperCase
            d1_key = drug1_sanitized.upper().strip()
            d2_key = drug2_sanitized.upper().strip()
            
            # Check for Neo4j Backend or NetworkX
            is_neo4j = getattr(graph, 'is_neo4j', False)
            edge_data = None
            
            if is_neo4j:
                 edge_data = graph.get_interaction(d1_key, d2_key)
            elif hasattr(graph, 'graph') and graph.graph.has_edge(d1_key, d2_key):
                 edge_data = graph.graph.get_edge_data(d1_key, d2_key)
                 
            if edge_data:
                kg_severity = edge_data.get("severity", "Unknown")
                kg_interaction_type = edge_data.get("interaction_type", "Unknown")
                kg_mechanism = edge_data.get("mechanism", "")
                kg_clinical_effect = edge_data.get("clinical_effect", "")
                kg_recommendation = edge_data.get("recommendation", "")
                logger.info(f"Knowledge Graph Ground Truth: Severity={kg_severity}, Type={kg_interaction_type}")
        except Exception as e:
            logger.warning(f"Could not query Knowledge Graph: {e}")

    # Step 3: Retrieve chunks
    # Step 3: Retrieve chunks (Use specific query format that matches debug)
    debug_query = f"{drug1_sanitized} and {drug2_sanitized} drug interaction"
    try:
        # Use direct search instead of search_by_drugs to be absolutely sure
        results = vector_store.search(debug_query, k=k)
        retrieved_chunks = [chunk for chunk, _ in results]
        logger.info(f"Retrieved {len(retrieved_chunks)} chunks for query: '{debug_query}'")
    except Exception as e:
        logger.error(f"Error retrieving chunks with query '{debug_query}': {e}")
        retrieved_chunks = []

    # Step 3.5: Fallback to Graph Data if RAG retrieval returns nothing
    # This prevents "not available in source data" when we actually have the edge in the graph
    if not retrieved_chunks and kg_severity != "Unknown":
        logger.info(f"RAG retrieval failed/empty, but Graph has data (Severity: {kg_severity}). Creating synthetic chunk.")
        
        # Construct a natural language description from the graph data
        chunk_text = f"{drug1} and {drug2} have a {kg_severity} {kg_interaction_type} drug-drug interaction."
        if kg_mechanism:
            chunk_text += f" Mechanism: {kg_mechanism}."
        if kg_clinical_effect:
            chunk_text += f" Clinical Effect: {kg_clinical_effect}."
        if kg_recommendation:
            chunk_text += f" Recommendation: {kg_recommendation}."
            
        synthetic_metadata = {
            "drug1": drug1,
            "drug2": drug2,
            "severity": kg_severity,
            "interaction_type": kg_interaction_type,
            "source": "Knowledge Graph (Fallback)",
            "source_id": "kg_fallback"
        }
        
        synthetic_chunk = TextChunk(
            text=chunk_text,
            metadata=synthetic_metadata,
            chunk_id="kg_fallback_chunk",
            chunk_type="interaction"
        )
        retrieved_chunks.append(synthetic_chunk)
    
    # Step 4: Check data availability
    data_check = guardrails.check_data_availability(retrieved_chunks, min_chunks=1)
    
    if not data_check.is_valid:
        logger.warning(f"Data availability check failed: {data_check.error_message}")
        return guardrails.handle_missing_data(
            query=f"{drug1} + {drug2}",
            retrieved_chunks=retrieved_chunks,
            drug1=drug1,
            drug2=drug2,
        )
    
    # Step 5: Generate explanation
    try:
        # logic from generate_ddi_explanation to patch missing KG data from chunks
        if retrieved_chunks and (kg_severity == "Unknown" or kg_interaction_type == "Unknown"):
             top_chunk = retrieved_chunks[0]
             if kg_severity == "Unknown":
                 kg_severity = top_chunk.metadata.get("severity", "Unknown")
             if kg_interaction_type == "Unknown":
                 kg_interaction_type = top_chunk.metadata.get("interaction_type", "Unknown")

        # Directly call reasoner with our chunks (including potential fallback)
        # avoiding re-search which would lose the fallback chunk
        query = f"What happens if I take {drug1_sanitized} with {drug2_sanitized}? What is the interaction?"
        
        explanation = llm_reasoner.explain_interaction(
            query,
            retrieved_chunks,
            kg_severity=kg_severity,
            kg_interaction_type=kg_interaction_type,
            symptoms=symptoms_text,
        )
        explanation.drugs = [drug1_sanitized, drug2_sanitized]
        
    except Exception as e:
        logger.error(f"Error generating explanation: {e}")
        # DEBUG: Pass the actual error to the UI so the user can see it
        fallback = guardrails.handle_missing_data(
            query=f"{drug1} + {drug2}",
            retrieved_chunks=retrieved_chunks,
            drug1=drug1,
            drug2=drug2,
        )
        fallback.explanation_text += f"\n\n🛑 **SYSTEM ERROR:** {str(e)}"
        return fallback
    
    # Step 6: Validate output
    output_validation = guardrails.validate_explanation(explanation)
    if output_validation.warnings:
        for warning in output_validation.warnings:
            logger.warning(f"Output validation warning: {warning}")
    
    # Step 7: Add safety disclaimer
    explanation.explanation_text = guardrails.add_safety_disclaimer(explanation.explanation_text)
    
    logger.info(f"Successfully generated safe explanation for {drug1} + {drug2}")
    
    return explanation


def safe_generate_ddi_explanation(
    query: str,
    vector_store: VectorStore,
    llm_reasoner: LLMReasoner,
    guardrails: Optional[SafetyGuardrails] = None,
    k: int = 5,
) -> DDIExplanation:
    """
    Safely generate DDI explanation with guardrails applied.
    
    Args:
        query: User query.
        vector_store: VectorStore with embedded chunks.
        llm_reasoner: LLMReasoner instance.
        guardrails: Optional SafetyGuardrails instance.
        k: Number of chunks to retrieve.
        
    Returns:
        DDIExplanation with guardrails applied.
    """
    if guardrails is None:
        guardrails = SafetyGuardrails()
    
    # Step 1: Validate and sanitize query
    validation_result = guardrails.validate_query(query)
    if not validation_result.is_valid:
        logger.warning(f"Query validation failed: {validation_result.error_message}")
        return guardrails.handle_missing_data(query=query, retrieved_chunks=[])
    
    query_sanitized = guardrails.sanitize_query(query)
    
    # Step 2: Retrieve chunks
    try:
        results = vector_store.search(query_sanitized, k=k)
        retrieved_chunks = [chunk for chunk, _ in results]
    except Exception as e:
        logger.error(f"Error retrieving chunks: {e}")
        return guardrails.handle_missing_data(query=query, retrieved_chunks=[])
    
    # Step 3: Check data availability
    data_check = guardrails.check_data_availability(retrieved_chunks, min_chunks=1)
    if not data_check.is_valid:
        return guardrails.handle_missing_data(query=query, retrieved_chunks=retrieved_chunks)
    
    # Step 4: Generate explanation directly using already-retrieved chunks (avoid duplicate search)
    try:
        top_chunk = retrieved_chunks[0]
        kg_severity = top_chunk.metadata.get("severity", "Unknown")
        kg_interaction_type = top_chunk.metadata.get("interaction_type", "Unknown")
        explanation = llm_reasoner.explain_interaction(
            query_sanitized,
            retrieved_chunks,
            kg_severity=kg_severity,
            kg_interaction_type=kg_interaction_type,
        )
    except Exception as e:
        logger.error(f"Error generating explanation: {e}")
        return guardrails.handle_missing_data(query=query, retrieved_chunks=retrieved_chunks)
    
    # Step 5: Validate output
    output_validation = guardrails.validate_explanation(explanation)
    if output_validation.warnings:
        for warning in output_validation.warnings:
            logger.warning(f"Output validation warning: {warning}")
    
    # Step 6: Add safety disclaimer
    explanation.explanation_text = guardrails.add_safety_disclaimer(explanation.explanation_text)
    
    logger.info(f"Successfully generated safe explanation for query: {query[:50]}...")
    
    return explanation
