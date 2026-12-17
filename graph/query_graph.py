"""
Graph Query and Traversal Module.

This module provides utilities for querying and traversing the DDI graph,
enabling complex queries like finding related drugs, interaction paths, etc.
"""

import logging
from typing import List, Optional, Dict, Set

import networkx as nx

from graph.build_graph import DrugInteractionGraph
from ingestion.data_model import Severity, InteractionType

logger = logging.getLogger(__name__)


def find_drug_interactions(
    graph: DrugInteractionGraph,
    drug_name: str,
    severity_filter: Optional[Severity] = None,
    interaction_type_filter: Optional[InteractionType] = None,
) -> List[Dict]:
    """
    Find all interactions for a specific drug with optional filtering.
    
    Args:
        graph: DrugInteractionGraph to query.
        drug_name: Normalized drug name to find interactions for.
        severity_filter: Optional severity filter (e.g., only MAJOR interactions).
        interaction_type_filter: Optional interaction type filter (e.g., only PHARMACOKINETIC).
        
    Returns:
        List of interaction dictionaries with neighbor drug and edge attributes.
        
    Example:
        >>> # Find all major interactions for aspirin
        >>> major_interactions = find_drug_interactions(
        ...     graph, "ASPIRIN", severity_filter=Severity.MAJOR
        ... )
    """
    normalized = drug_name.upper().strip()
    
    if normalized not in graph.graph:
        logger.warning(f"Drug '{drug_name}' not found in graph")
        return []
    
    interactions = graph.get_interactions_for_drug(normalized)
    
    # Apply filters
    filtered_interactions = []
    for interaction in interactions:
        # Severity filter
        if severity_filter:
            edge_severity = interaction.get("severity", "").lower() if interaction.get("severity") else ""
            # Get the enum value (e.g., "major" not "Severity.MAJOR")
            filter_severity = severity_filter.value.lower() if hasattr(severity_filter, 'value') else str(severity_filter).lower()
            if edge_severity != filter_severity:
                continue
        
        # Interaction type filter
        if interaction_type_filter:
            edge_type = interaction.get("interaction_type", "").lower() if interaction.get("interaction_type") else ""
            # Get the enum value
            filter_type = interaction_type_filter.value.lower() if hasattr(interaction_type_filter, 'value') else str(interaction_type_filter).lower()
            if edge_type != filter_type:
                continue
        
        filtered_interactions.append(interaction)
    
    logger.info(
        f"Found {len(filtered_interactions)} interactions for '{drug_name}' "
        f"(filtered from {len(interactions)} total)"
    )
    
    return filtered_interactions


def find_related_drugs(
    graph: DrugInteractionGraph,
    drug_name: str,
    max_hops: int = 1,
    min_severity: Optional[Severity] = None,
) -> Set[str]:
    """
    Find drugs related to a given drug within N hops (degrees of separation).
    
    This is useful for finding drugs that share interactions or are connected
    through a chain of interactions.
    
    Args:
        graph: DrugInteractionGraph to query.
        drug_name: Starting drug name.
        max_hops: Maximum number of hops (degrees of separation). 
                 1 = direct interactions only, 2 = interactions of interactions, etc.
        min_severity: Optional minimum severity filter (only traverse edges with this severity or higher).
        
    Returns:
        Set of related drug names (normalized).
        
    Example:
        >>> # Find drugs within 2 hops of aspirin (direct + indirect connections)
        >>> related = find_related_drugs(graph, "ASPIRIN", max_hops=2)
    """
    normalized = drug_name.upper().strip()
    
    if normalized not in graph.graph:
        logger.warning(f"Drug '{drug_name}' not found in graph")
        return set()
    
    # Use BFS to find all nodes within max_hops
    visited = {normalized}
    current_level = {normalized}
    
    for hop in range(max_hops):
        next_level = set()
        
        for current_drug in current_level:
            for neighbor in graph.graph.neighbors(current_drug):
                # Check severity filter if provided
                if min_severity:
                    edge_data = graph.graph.get_edge_data(current_drug, neighbor)
                    edge_severity = edge_data.get("severity", "")
                    
                    # Skip if severity is lower than minimum
                    severity_order = {
                        "minor": 1,
                        "moderate": 2,
                        "major": 3,
                        "contraindicated": 4,
                        "unknown": 0,
                    }
                    
                    edge_severity_lower = edge_severity.lower() if edge_severity else "unknown"
                    min_severity_str = str(min_severity).lower()
                    
                    if severity_order.get(edge_severity_lower, 0) < severity_order.get(min_severity_str, 0):
                        continue
                
                if neighbor not in visited:
                    visited.add(neighbor)
                    next_level.add(neighbor)
        
        current_level = next_level
        
        if not current_level:
            break  # No more nodes to explore
    
    # Remove the starting drug itself
    visited.discard(normalized)
    
    logger.info(
        f"Found {len(visited)} related drugs for '{drug_name}' within {max_hops} hops"
    )
    
    return visited


def find_interaction_path(
    graph: DrugInteractionGraph,
    drug1: str,
    drug2: str,
    max_path_length: int = 5,
) -> Optional[List[str]]:
    """
    Find the shortest path between two drugs in the interaction graph.
    
    This can reveal indirect interaction chains (e.g., Drug A interacts with Drug B,
    Drug B interacts with Drug C, so A-C have an indirect relationship).
    
    Args:
        graph: DrugInteractionGraph to query.
        drug1: First drug name.
        drug2: Second drug name.
        max_path_length: Maximum path length to consider.
        
    Returns:
        List of drug names representing the path, or None if no path exists.
        
    Example:
        >>> # Find path from aspirin to warfarin (if indirect)
        >>> path = find_interaction_path(graph, "ASPIRIN", "WARFARIN")
        >>> # Might return: ["ASPIRIN", "DRUG_X", "WARFARIN"]
    """
    d1 = drug1.upper().strip()
    d2 = drug2.upper().strip()
    
    if d1 not in graph.graph:
        logger.warning(f"Drug '{drug1}' not found in graph")
        return None
    
    if d2 not in graph.graph:
        logger.warning(f"Drug '{drug2}' not found in graph")
        return None
    
    if d1 == d2:
        return [d1]  # Same drug, trivial path
    
    try:
        # Use NetworkX shortest path
        path = nx.shortest_path(graph.graph, d1, d2)
        
        if len(path) > max_path_length:
            logger.warning(
                f"Path exists but exceeds max_length ({len(path)} > {max_path_length})"
            )
            return None
        
        logger.info(f"Found path from '{drug1}' to '{drug2}': {' -> '.join(path)}")
        return path
        
    except nx.NetworkXNoPath:
        logger.info(f"No path found from '{drug1}' to '{drug2}'")
        return None


def get_graph_statistics(graph: DrugInteractionGraph) -> Dict:
    """
    Get comprehensive statistics about the DDI graph.
    
    This provides insights into graph structure, which is useful for:
    - Understanding data distribution
    - Identifying highly connected drugs
    - Analyzing interaction patterns
    
    Args:
        graph: DrugInteractionGraph to analyze.
        
    Returns:
        Dictionary with graph statistics including:
        - num_drugs: Total number of drugs (nodes)
        - num_interactions: Total number of interactions (edges)
        - density: Graph density (how connected the graph is)
        - most_connected_drugs: Drugs with most interactions
        - severity_distribution: Count of interactions by severity
        - type_distribution: Count of interactions by type
    """
    stats = {
        "num_drugs": graph.num_drugs,
        "num_interactions": graph.num_interactions,
        "density": 0.0,
        "avg_degree": 0.0,
        "most_connected_drugs": [],
        "severity_distribution": {},
        "type_distribution": {},
        "connected_components": 0,
    }
    
    if graph.num_drugs == 0:
        return stats
    
    # Graph density (for undirected graph)
    max_edges = graph.num_drugs * (graph.num_drugs - 1) / 2
    if max_edges > 0:
        stats["density"] = graph.num_interactions / max_edges
    
    # Average degree (average number of interactions per drug)
    degrees = dict(graph.graph.degree())
    if degrees:
        stats["avg_degree"] = sum(degrees.values()) / len(degrees)
        
        # Most connected drugs (top 5)
        sorted_drugs = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        stats["most_connected_drugs"] = [
            {"drug": drug, "interactions": degree}
            for drug, degree in sorted_drugs[:5]
        ]
    
    # Severity distribution
    for edge in graph.graph.edges(data=True):
        severity = edge[2].get("severity", "unknown")
        stats["severity_distribution"][severity] = (
            stats["severity_distribution"].get(severity, 0) + 1
        )
    
    # Interaction type distribution
    for edge in graph.graph.edges(data=True):
        interaction_type = edge[2].get("interaction_type", "unknown")
        stats["type_distribution"][interaction_type] = (
            stats["type_distribution"].get(interaction_type, 0) + 1
        )
    
    # Connected components (groups of drugs that form disconnected subgraphs)
    stats["connected_components"] = nx.number_connected_components(graph.graph)
    
    logger.info(f"Graph statistics computed: {stats['num_drugs']} drugs, "
                f"{stats['num_interactions']} interactions")
    
    return stats


def find_drugs_by_severity(
    graph: DrugInteractionGraph,
    severity: Severity,
) -> List[str]:
    """
    Find all drugs that have at least one interaction of the specified severity.
    
    Args:
        graph: DrugInteractionGraph to query.
        severity: Severity level to filter by.
        
    Returns:
        List of drug names that have interactions with the specified severity.
    """
    drugs_with_severity = set()
    
    severity_str = str(severity)
    
    for edge in graph.graph.edges(data=True):
        edge_severity = edge[2].get("severity", "")
        if edge_severity == severity_str:
            drugs_with_severity.add(edge[0])
            drugs_with_severity.add(edge[1])
    
    return sorted(list(drugs_with_severity))

