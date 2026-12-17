"""
Prompt Templates for LLM Reasoning.

This module defines structured prompts that ensure:
1. LLM only reasons on retrieved context (no generic knowledge)
2. Output includes all required fields (type, severity, mechanism, etc.)
3. Source traceability is maintained
4. Clear disclaimers are included
"""

from typing import List
from rag.chunking import TextChunk


# Base prompt template for DDI explanations
DDI_EXPLANATION_PROMPT = """You are a clinical pharmacist assistant helping to explain drug-drug interactions.

IMPORTANT CONSTRAINTS:
- You MUST ONLY use information from the provided context below
- DO NOT use any general medical knowledge not in the context
- If information is missing from the context, explicitly state "Information not available in source data"
- Always cite which source chunk(s) you used

KNOWN KNOWLEDGE GRAPH DATA (Ground Truth):
Severity: {kg_severity}
Interaction Type: {kg_interaction_type}

PATIENT SYMPTOMS:
{symptoms}

CONTEXT (Retrieved from knowledge base):
{context}

USER QUERY:
{query}

Based ONLY on the context above, provide a structured explanation of the drug-drug interaction. Include:

1. INTERACTION TYPE: Pharmacokinetic, Pharmacodynamic, Pharmaceutical, or Unknown
   (Note: Prioritize the KNOWN KNOWLEDGE GRAPH DATA for this field if available)
2. SEVERITY: Major, Moderate, Minor, or Unknown
   (CRITICAL: The KNOWN KNOWLEDGE GRAPH DATA is the safety authority. If Context is unclear or suggests low risk but Graph says "{kg_severity}", you MUST report "{kg_severity}" and explicitly state: "Warning: While clinical text is limited, the knowledge graph indicates this is a {kg_severity} interaction. Caution is advised.")
3. MECHANISM: How the interaction occurs (from context only)
4. CLINICAL EFFECT: What happens clinically.
   (CRITICAL: Check the PATIENT SYMPTOMS provided above. If any symptom matches the known side effects of this interaction, explicitly highlight this link as a "Potential Interaction Match".)
5. RECOMMENDATION: Clinical recommendation (from context only)
6. ESTIMATED DURATION: Estimated time to therapeutic effect, typical treatment duration, or time until interaction resolves (based on general medical knowledge if not in context).
7. SOURCE TRACE: Which source chunk(s) this information came from

If the context does not contain information about a specific aspect, explicitly state "Not available in source data" for that aspect.

Format your response clearly and professionally, suitable for a pharmacist or healthcare provider.
"""


# Prompt for general DDI queries
DDI_QUERY_PROMPT = """You are a clinical pharmacist assistant answering questions about drug-drug interactions.

IMPORTANT CONSTRAINTS:
- You MUST ONLY use information from the provided context below
- DO NOT use any general medical knowledge not in the context
- If the context doesn't answer the question, say "I don't have information about this in my knowledge base"
- Always cite which source chunk(s) you used

CONTEXT (Retrieved from knowledge base):
{context}

USER QUERY:
{query}

Based ONLY on the context above, answer the user's question. If the context doesn't contain relevant information, explicitly state that.

Include a SOURCE TRACE at the end indicating which chunk(s) provided the information.
"""


# Safety disclaimer that should be included in all outputs
SAFETY_DISCLAIMER = """
---
⚠️ DISCLAIMER: This information is for educational purposes only and is not a substitute for professional medical advice. 
Always consult with a qualified healthcare provider before making any medication decisions. 
This system provides information based on available data sources and should be verified with authoritative medical references.
"""


def format_ddi_explanation_prompt(
    query: str,
    retrieved_chunks: List[TextChunk],
    kg_severity: str = "Unknown",
    kg_interaction_type: str = "Unknown",
    symptoms: str = "None reported",
    include_disclaimer: bool = True,
) -> str:
    """
    Format a prompt for DDI explanation with retrieved context.
    
    Args:
        query: User query (e.g., "What happens if I take aspirin with warfarin?")
        retrieved_chunks: List of TextChunk objects retrieved from RAG.
        kg_severity: Severity from Knowledge Graph.
        kg_interaction_type: Interaction type from Knowledge Graph.
        symptoms: Patient reported symptoms.
        include_disclaimer: Whether to include safety disclaimer.
        
    Returns:
        Formatted prompt string ready for LLM.
    """
    if not retrieved_chunks:
        return f"""No relevant information found in knowledge base for query: "{query}"

KNOWN KNOWLEDGE GRAPH DATA:
Severity: {kg_severity}
Interaction Type: {kg_interaction_type}

{SAFETY_DISCLAIMER if include_disclaimer else ""}"""
    
    # Format context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        context_parts.append(
            f"[Source {i}]\n"
            f"Text: {chunk.text}\n"
            f"Metadata: {chunk.metadata}\n"
        )
    
    context = "\n\n".join(context_parts)
    
    # Format the prompt
    prompt = DDI_EXPLANATION_PROMPT.format(
        context=context,
        query=query,
        kg_severity=kg_severity,
        kg_interaction_type=kg_interaction_type,
        symptoms=symptoms,
    )
    
    if include_disclaimer:
        prompt += SAFETY_DISCLAIMER
    
    return prompt


def format_ddi_query_prompt(
    query: str,
    retrieved_chunks: List[TextChunk],
    include_disclaimer: bool = True,
) -> str:
    """
    Format a prompt for general DDI queries with retrieved context.
    
    Args:
        query: User query.
        retrieved_chunks: List of TextChunk objects retrieved from RAG.
        include_disclaimer: Whether to include safety disclaimer.
        
    Returns:
        Formatted prompt string ready for LLM.
    """
    if not retrieved_chunks:
        return f"""No relevant information found in knowledge base for query: "{query}"

{SAFETY_DISCLAIMER if include_disclaimer else ""}"""
    
    # Format context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        context_parts.append(
            f"[Source {i}]\n"
            f"Text: {chunk.text}\n"
            f"Metadata: {chunk.metadata}\n"
        )
    
    context = "\n\n".join(context_parts)
    
    # Format the prompt
    prompt = DDI_QUERY_PROMPT.format(
        context=context,
        query=query,
    )
    
    if include_disclaimer:
        prompt += SAFETY_DISCLAIMER
    
    return prompt


def extract_source_trace(chunks: List[TextChunk]) -> dict:
    """
    Extract source traceability information from chunks.
    
    Args:
        chunks: List of TextChunk objects.
        
    Returns:
        Dictionary with source trace information.
    """
    sources = []
    for chunk in chunks:
        source_info = {
            "chunk_id": chunk.chunk_id,
            "source": chunk.metadata.get("source", "unknown"),
            "source_id": chunk.metadata.get("source_id", "unknown"),
            "drugs": [
                chunk.metadata.get("drug1"),
                chunk.metadata.get("drug2"),
            ],
        }
        sources.append(source_info)
    
    return {
        "num_sources": len(sources),
        "sources": sources,
    }

