"""
Knowledge Graph Construction Module.

This module builds a NetworkX graph from DrugInteraction objects,
where drugs are nodes and interactions are edges with attributes.
"""

import logging

from typing import List, Optional, Union
import networkx as nx
# Try import neo4j client, strictly it should be there but safe import
try:
    from graph.neo4j_client import Neo4jClient
except ImportError:
    Neo4jClient = None

from ingestion.data_model import DrugInteraction

logger = logging.getLogger(__name__)


class DrugInteractionGraph:
    """
    Wrapper around NetworkX graph or Neo4j Client for Drug-Drug Interactions.
    
    This class provides a clean interface for working with DDI graphs,
    abstracting the backend details while maintaining full access to graph operations.
    """
    
    def __init__(self, graph: Union[nx.Graph, "Neo4jClient"]):
        """
        Initialize a DrugInteractionGraph.
        
        Args:
            graph: NetworkX graph object OR Neo4jClient instance.
        """
        self.graph = graph
        self._validate_graph()
        self.is_neo4j = Neo4jClient and isinstance(self.graph, Neo4jClient)
    
    def _validate_graph(self) -> None:
        """Validate that the graph has the expected structure."""
        valid = isinstance(self.graph, nx.Graph)
        if Neo4jClient:
            valid = valid or isinstance(self.graph, Neo4jClient)
            
        if not valid:
            raise ValueError("Graph must be a NetworkX Graph or Neo4jClient")
    
    @property
    def num_drugs(self) -> int:
        """Number of unique drugs (nodes) in the graph."""
        if self.is_neo4j:
            return self.graph.count_nodes()
        return self.graph.number_of_nodes()
    
    @property
    def num_interactions(self) -> int:
        """Number of interactions (edges) in the graph."""
        if self.is_neo4j:
            return self.graph.count_edges()
        return self.graph.number_of_edges()
    
    def get_drugs(self) -> List[str]:
        """
        Get list of all drug names in the graph.
        """
        if self.is_neo4j:
             # In Neo4j this might be expensive, usually avoided in full list
             # but we implement for compatibility
             records = self.graph.query("MATCH (n:Drug) RETURN n.name as name")
             return [r["name"] for r in records]
        return list(self.graph.nodes())
    
    def has_drug(self, drug_name: str) -> bool:
        """Check if a drug exists in the graph."""
        normalized = drug_name.upper().strip()
        if self.is_neo4j:
            records = self.graph.query(
                "MATCH (d:Drug {name: $name}) RETURN count(d) > 0 as exists",
                {"name": normalized}
            )
            return records[0]["exists"]
        return normalized in self.graph
    
    def get_interactions_for_drug(self, drug_name: str) -> List[dict]:
        """Get all interactions for a specific drug."""
        if self.is_neo4j:
            return self.graph.get_neighbors(drug_name)
            
        normalized = drug_name.upper().strip()
        if normalized not in self.graph:
            return []
        
        interactions = []
        for neighbor in self.graph.neighbors(normalized):
            edge_data = self.graph.get_edge_data(normalized, neighbor)
            interactions.append({
                "drug1": normalized,
                "drug2": neighbor,
                **edge_data
            })
        return interactions
    
    def get_interaction(self, drug1: str, drug2: str) -> Optional[dict]:
        """Get interaction data between two specific drugs."""
        if self.is_neo4j:
            return self.graph.get_interaction(drug1, drug2)
            
        d1 = drug1.upper().strip()
        d2 = drug2.upper().strip()
        
        if not self.graph.has_edge(d1, d2):
            return None
        
        edge_data = self.graph.get_edge_data(d1, d2)
        return {
            "drug1": d1,
            "drug2": d2,
            **edge_data
        }


def build_ddi_graph(
    interactions: List[DrugInteraction],
    allow_duplicate_edges: bool = False,
    neo4j_client: Optional["Neo4jClient"] = None, 
) -> DrugInteractionGraph:
    """
    Build a Graph from a list of DrugInteraction objects.
    
    If neo4j_client is provided, data is ingested into Neo4j.
    Otherwise, an in-memory NetworkX graph is built.
    """
    if neo4j_client:
        logger.info("Building graph in Neo4j (Ingesting data)...")
        neo4j_client.bulk_ingest_interactions(interactions)
        return DrugInteractionGraph(neo4j_client)

    logger.info(f"Building in-memory NetworkX graph from {len(interactions)} interactions")
    
    # Choose graph type based on whether we allow duplicates
    if allow_duplicate_edges:
        graph = nx.MultiGraph()
    else:
        graph = nx.Graph()
    
    # Track statistics
    drugs_added = set()
    edges_added = 0
    
    for interaction in interactions:
        drug1 = interaction.drug1_name
        drug2 = interaction.drug2_name
        
        if drug1 not in drugs_added:
            graph.add_node(drug1, type="drug")
            drugs_added.add(drug1)
        if drug2 not in drugs_added:
            graph.add_node(drug2, type="drug")
            drugs_added.add(drug2)
        
        edge_attributes = {
            "interaction_type": str(interaction.interaction_type),
            "severity": str(interaction.severity),
            "mechanism": interaction.mechanism or "",
            "clinical_effect": interaction.clinical_effect or "",
            "recommendation": interaction.recommendation or "",
            "evidence_level": interaction.evidence_level or "",
            "source": interaction.source or "",
            "source_id": interaction.source_id or "",
        }
        
        if not allow_duplicate_edges and graph.has_edge(drug1, drug2):
             # Check if we should overwrite (e.g., if existing severity is Unknown and new is known)
             existing_data = graph.get_edge_data(drug1, drug2)
             existing_sev = existing_data.get("severity", "unknown").lower()
             new_sev = str(interaction.severity).lower()
             
             should_update = False
             if existing_sev == "unknown" and new_sev != "unknown":
                 should_update = True
             elif existing_sev == "minor" and new_sev in ["moderate", "major", "severe", "contraindicated"]:
                 should_update = True
             elif existing_sev == "moderate" and new_sev in ["major", "severe", "contraindicated"]:
                 should_update = True
                 
             if not should_update:
                 continue
        
        graph.add_edge(drug1, drug2, **edge_attributes)
        if graph.has_edge(drug1, drug2): # If we updated, count it (or we just overwrote)
             pass # edges_added logic is simple count, maybe strictly strictly increment only on new
        edges_added += 1
    
    return DrugInteractionGraph(graph)


def load_graph_from_file(file_path: str) -> DrugInteractionGraph:
    """
    Load a graph from a saved NetworkX file (for later use).
    
    Args:
        file_path: Path to saved graph file (GraphML, GML, etc.).
        
    Returns:
        DrugInteractionGraph object.
    """
    # This will be implemented if needed for graph persistence
    raise NotImplementedError("Graph persistence not yet implemented")


def save_graph_to_file(graph: DrugInteractionGraph, file_path: str) -> None:
    """
    Save a graph to a file for later loading (for later use).
    
    Args:
        graph: DrugInteractionGraph to save.
        file_path: Path where to save the graph.
    """
    # This will be implemented if needed for graph persistence
    raise NotImplementedError("Graph persistence not yet implemented")

