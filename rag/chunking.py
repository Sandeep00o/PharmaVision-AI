"""
Text Chunking Module for RAG.

This module converts graph facts (drug nodes, interaction edges) into
text chunks that can be embedded and retrieved. All chunks are strictly
grounded to source data - no generic medical knowledge.
"""

import logging
from typing import List, Dict, Optional, Generator
from dataclasses import dataclass

from graph.build_graph import DrugInteractionGraph

# Safe import
try:
    from graph.neo4j_client import Neo4jClient
except ImportError:
    Neo4jClient = None

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """
    A text chunk representing a grounded fact from the DDI graph.
    
    Attributes:
        text: The chunk text (what gets embedded).
        metadata: Dictionary with source information (drugs, severity, etc.).
        chunk_id: Unique identifier for this chunk.
        chunk_type: Type of chunk (e.g., "interaction", "drug_summary").
    """
    
    text: str
    metadata: Dict
    chunk_id: str
    chunk_type: str
    
    def __repr__(self) -> str:
        preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return f"TextChunk(id={self.chunk_id}, type={self.chunk_type}, text='{preview}')"


def format_interaction_chunk(
    drug1: str,
    drug2: str,
    interaction_data: Dict,
) -> str:
    """
    Format an interaction edge into a natural language text chunk.
    
    This creates a grounded, searchable text representation of a drug-drug
    interaction that can be embedded and retrieved.
    
    Args:
        drug1: First drug name.
        drug2: Second drug name.
        interaction_data: Edge data dictionary with interaction attributes.
        
    Returns:
        Formatted text chunk describing the interaction.
    """
    severity = interaction_data.get("severity", "unknown").upper()
    interaction_type = interaction_data.get("interaction_type", "unknown").upper()
    mechanism = interaction_data.get("mechanism", "")
    clinical_effect = interaction_data.get("clinical_effect", "")
    recommendation = interaction_data.get("recommendation", "")
    
    # Build the chunk text
    parts = [
        f"{drug1} and {drug2} have a {severity} {interaction_type} drug-drug interaction."
    ]
    
    if mechanism:
        parts.append(f"Mechanism: {mechanism}")
    
    if clinical_effect:
        parts.append(f"Clinical effect: {clinical_effect}")
    
    if recommendation:
        parts.append(f"Recommendation: {recommendation}")
    
    return " ".join(parts)



def create_chunks_from_graph(
    graph: DrugInteractionGraph,
    include_drug_summaries: bool = False,
) -> List[TextChunk]:
    """
    Convert a DDI graph into text chunks for RAG.
    
    This function creates grounded text chunks from graph facts:
    - Each interaction edge becomes a chunk
    - Optionally, each drug node can become a summary chunk
    
    All chunks are strictly grounded to source data - no hallucinations.
    
    Args:
        graph: DrugInteractionGraph to convert.
        include_drug_summaries: If True, also create summary chunks for each drug
                               listing all its interactions.
        
    Returns:
        List of TextChunk objects ready for embedding.
    """
    logger.info(f"Creating text chunks from graph ({graph.num_interactions} interactions)")
    
    chunks: List[TextChunk] = []
    chunk_counter = 0
    
    # Check for Neo4j backend
    is_neo4j = getattr(graph, 'is_neo4j', False)
    
    if is_neo4j:
        logger.info("Fetching interactions from Neo4j...")
        # For Neo4j, we query all edges
        query = """
        MATCH (d1:Drug)-[r:INTERACTS_WITH]->(d2:Drug)
        RETURN d1.name as drug1, d2.name as drug2, properties(r) as edge_data
        """
        records = graph.graph.query(query)
        
        for rec in records:
            chunk_text = format_interaction_chunk(rec["drug1"], rec["drug2"], rec["edge_data"])
            
            metadata = {
                "drug1": rec["drug1"],
                "drug2": rec["drug2"],
                "severity": rec["edge_data"].get("severity", ""),
                "interaction_type": rec["edge_data"].get("interaction_type", ""),
                "source": rec["edge_data"].get("source", ""),
                "source_id": rec["edge_data"].get("source_id", ""),
            }
            
            chunk = TextChunk(
                text=chunk_text,
                metadata=metadata,
                chunk_id=f"interaction_{chunk_counter}",
                chunk_type="interaction",
            )
            chunks.append(chunk)
            chunk_counter += 1
            
    else:
        # Create chunks from interaction edges (NetworkX)
        for edge in graph.graph.edges(data=True):
            drug1, drug2, edge_data = edge
            
            # Format the interaction as text
            chunk_text = format_interaction_chunk(drug1, drug2, edge_data)
            
            # Create metadata
            metadata = {
                "drug1": drug1,
                "drug2": drug2,
                "severity": edge_data.get("severity", ""),
                "interaction_type": edge_data.get("interaction_type", ""),
                "source": edge_data.get("source", ""),
                "source_id": edge_data.get("source_id", ""),
            }
            
            # Create chunk
            chunk = TextChunk(
                text=chunk_text,
                metadata=metadata,
                chunk_id=f"interaction_{chunk_counter}",
                chunk_type="interaction",
            )
            
            chunks.append(chunk)
            chunk_counter += 1
    
    logger.info(f"Created {len(chunks)} interaction chunks")
    
    # Optionally create drug summary chunks
    if include_drug_summaries:
        for drug in graph.get_drugs():
            interactions = graph.get_interactions_for_drug(drug)
            
            if not interactions:
                continue
            
            # Count interactions by severity
            severity_counts = {}
            for interaction in interactions:
                severity = interaction.get("severity", "unknown")
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
            
            # Build summary text
            total_interactions = len(interactions)
            severity_summary = ", ".join([
                f"{count} {severity}" for severity, count in sorted(severity_counts.items())
            ])
            
            # For summary text, we use list slicing which is safe for lists
            first_five = interactions[:5]
            
            summary_text = (
                f"{drug} has {total_interactions} known drug-drug interaction(s): "
                f"{severity_summary}. "
                f"Interactions include: {', '.join([i['drug2'] if i['drug1'] == drug else i['drug1'] for i in first_five])}"
            )
            
            metadata = {
                "drug": drug,
                "total_interactions": total_interactions,
                "severity_breakdown": severity_counts,
            }
            
            chunk = TextChunk(
                text=summary_text,
                metadata=metadata,
                chunk_id=f"drug_summary_{drug}",
                chunk_type="drug_summary",
            )
            
            chunks.append(chunk)
            chunk_counter += 1
    
    logger.info(f"Total chunks created: {len(chunks)}")
    
    return chunks


def create_chunks_from_interactions(
    interactions: List,
    source_name: Optional[str] = None,
) -> List[TextChunk]:
    """
    Create chunks directly from DrugInteraction objects (alternative to graph-based).
    
    This is useful if you want to chunk interactions without building a graph first.
    
    Args:
        interactions: List of DrugInteraction objects.
        source_name: Optional source name for metadata.
        
    Returns:
        List of TextChunk objects.
    """
    chunks: List[TextChunk] = []
    
    for idx, interaction in enumerate(interactions):
        chunk_text = format_interaction_chunk(
            interaction.drug1_name,
            interaction.drug2_name,
            {
                "severity": str(interaction.severity),
                "interaction_type": str(interaction.interaction_type),
                "mechanism": interaction.mechanism or "",
                "clinical_effect": interaction.clinical_effect or "",
                "recommendation": interaction.recommendation or "",
            },
        )
        
        metadata = {
            "drug1": interaction.drug1_name,
            "drug2": interaction.drug2_name,
            "severity": str(interaction.severity),
            "interaction_type": str(interaction.interaction_type),
            "source": interaction.source or source_name or "",
            "source_id": interaction.source_id or str(idx),
        }
        
        chunk = TextChunk(
            text=chunk_text,
            metadata=metadata,
            chunk_id=f"interaction_{idx}",
            chunk_type="interaction",
        )
        
        chunks.append(chunk)
    
    return chunks

