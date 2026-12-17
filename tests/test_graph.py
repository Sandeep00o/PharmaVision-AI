"""Tests for graph construction and querying functionality."""

import pytest
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ingestion.data_model import DrugInteraction, InteractionType, Severity
from ingestion.load_data import load_ddi_dataset
from graph.build_graph import build_ddi_graph, DrugInteractionGraph
from graph.query_graph import (
    find_drug_interactions,
    find_related_drugs,
    find_interaction_path,
    get_graph_statistics,
)


def create_sample_interactions():
    """Create sample DrugInteraction objects for testing."""
    return [
        DrugInteraction(
            drug1_name="ASPIRIN",
            drug2_name="WARFARIN",
            interaction_type=InteractionType.PHARMACODYNAMIC,
            severity=Severity.MAJOR,
            mechanism="Increased bleeding risk",
            source="test",
        ),
        DrugInteraction(
            drug1_name="SIMVASTATIN",
            drug2_name="CLARITHROMYCIN",
            interaction_type=InteractionType.PHARMACOKINETIC,
            severity=Severity.MAJOR,
            mechanism="CYP3A4 inhibition",
            source="test",
        ),
        DrugInteraction(
            drug1_name="WARFARIN",
            drug2_name="DIGOXIN",
            interaction_type=InteractionType.PHARMACOKINETIC,
            severity=Severity.MODERATE,
            mechanism="Warfarin increases digoxin levels",
            source="test",
        ),
    ]


def test_build_graph():
    """Test building a graph from interactions."""
    interactions = create_sample_interactions()
    graph = build_ddi_graph(interactions)
    
    # Verify graph structure
    assert graph.num_drugs == 5  # ASPIRIN, WARFARIN, SIMVASTATIN, CLARITHROMYCIN, DIGOXIN
    assert graph.num_interactions == 3
    
    # Verify drugs exist
    assert graph.has_drug("ASPIRIN")
    assert graph.has_drug("WARFARIN")
    assert graph.has_drug("SIMVASTATIN")
    assert not graph.has_drug("NONEXISTENT_DRUG")


def test_get_interactions_for_drug():
    """Test retrieving interactions for a specific drug."""
    interactions = create_sample_interactions()
    graph = build_ddi_graph(interactions)
    
    # Get interactions for WARFARIN
    warfarin_interactions = graph.get_interactions_for_drug("WARFARIN")
    assert len(warfarin_interactions) == 2  # ASPIRIN and DIGOXIN
    
    # Verify interaction details
    drug_names = {interaction["drug2"] if interaction["drug1"] == "WARFARIN" 
                  else interaction["drug1"] 
                  for interaction in warfarin_interactions}
    assert "ASPIRIN" in drug_names
    assert "DIGOXIN" in drug_names


def test_find_drug_interactions():
    """Test finding interactions with filters."""
    interactions = create_sample_interactions()
    graph = build_ddi_graph(interactions)
    
    # Find all interactions for WARFARIN
    all_interactions = find_drug_interactions(graph, "WARFARIN")
    assert len(all_interactions) == 2
    
    # Find only MAJOR interactions
    major_interactions = find_drug_interactions(
        graph, "WARFARIN", severity_filter=Severity.MAJOR
    )
    assert len(major_interactions) == 1
    assert major_interactions[0]["drug2"] == "ASPIRIN" or major_interactions[0]["drug1"] == "ASPIRIN"
    
    # Find only PHARMACOKINETIC interactions
    pk_interactions = find_drug_interactions(
        graph, "WARFARIN", interaction_type_filter=InteractionType.PHARMACOKINETIC
    )
    assert len(pk_interactions) == 1
    assert pk_interactions[0]["drug2"] == "DIGOXIN" or pk_interactions[0]["drug1"] == "DIGOXIN"


def test_find_related_drugs():
    """Test finding related drugs within N hops."""
    interactions = create_sample_interactions()
    graph = build_ddi_graph(interactions)
    
    # Find drugs within 1 hop of WARFARIN (direct interactions only)
    related_1_hop = find_related_drugs(graph, "WARFARIN", max_hops=1)
    assert len(related_1_hop) == 2
    assert "ASPIRIN" in related_1_hop
    assert "DIGOXIN" in related_1_hop
    
    # Find drugs within 2 hops of ASPIRIN
    # ASPIRIN -> WARFARIN -> DIGOXIN (2 hops to DIGOXIN)
    related_2_hops = find_related_drugs(graph, "ASPIRIN", max_hops=2)
    assert len(related_2_hops) >= 2
    assert "WARFARIN" in related_2_hops
    assert "DIGOXIN" in related_2_hops  # Reached via WARFARIN


def test_find_interaction_path():
    """Test finding paths between drugs."""
    interactions = create_sample_interactions()
    graph = build_ddi_graph(interactions)
    
    # Direct interaction path
    direct_path = find_interaction_path(graph, "ASPIRIN", "WARFARIN")
    assert direct_path is not None
    assert len(direct_path) == 2
    assert direct_path[0] == "ASPIRIN"
    assert direct_path[1] == "WARFARIN"
    
    # Indirect path (ASPIRIN -> WARFARIN -> DIGOXIN)
    indirect_path = find_interaction_path(graph, "ASPIRIN", "DIGOXIN")
    assert indirect_path is not None
    assert len(indirect_path) == 3
    assert indirect_path[0] == "ASPIRIN"
    assert indirect_path[1] == "WARFARIN"
    assert indirect_path[2] == "DIGOXIN"
    
    # No path exists
    no_path = find_interaction_path(graph, "ASPIRIN", "SIMVASTATIN")
    assert no_path is None


def test_get_graph_statistics():
    """Test graph statistics computation."""
    interactions = create_sample_interactions()
    graph = build_ddi_graph(interactions)
    
    stats = get_graph_statistics(graph)
    
    assert stats["num_drugs"] == 5
    assert stats["num_interactions"] == 3
    assert stats["density"] > 0
    assert stats["avg_degree"] > 0
    assert len(stats["most_connected_drugs"]) > 0
    assert "severity_distribution" in stats
    assert "type_distribution" in stats
    assert stats["severity_distribution"]["major"] == 2
    assert stats["severity_distribution"]["moderate"] == 1


def test_get_interaction():
    """Test getting interaction between two specific drugs."""
    interactions = create_sample_interactions()
    graph = build_ddi_graph(interactions)
    
    # Get existing interaction
    interaction = graph.get_interaction("ASPIRIN", "WARFARIN")
    assert interaction is not None
    assert interaction["severity"] == "major"
    assert interaction["interaction_type"] == "pharmacodynamic"
    
    # Get non-existing interaction
    no_interaction = graph.get_interaction("ASPIRIN", "SIMVASTATIN")
    assert no_interaction is None


def test_graph_with_sample_dataset():
    """Test graph building with actual sample dataset."""
    sample_file = project_root / "data" / "raw" / "sample_ddi_dataset.csv"
    
    if not sample_file.exists():
        pytest.skip("Sample dataset not found")
    
    # Load dataset
    interactions = load_ddi_dataset(sample_file, source_name="test")
    
    # Build graph
    graph = build_ddi_graph(interactions)
    
    # Verify graph has content
    assert graph.num_drugs > 0
    assert graph.num_interactions > 0
    
    # Test queries
    stats = get_graph_statistics(graph)
    assert stats["num_drugs"] == graph.num_drugs
    assert stats["num_interactions"] == graph.num_interactions


def test_drug_name_normalization_in_graph():
    """Test that drug names are normalized in the graph."""
    interactions = [
        DrugInteraction(
            drug1_name="  aspirin  ",
            drug2_name="WARFARIN",
            interaction_type=InteractionType.PHARMACODYNAMIC,
            severity=Severity.MAJOR,
            source="test",
        )
    ]
    
    graph = build_ddi_graph(interactions)
    
    # Should be able to find with normalized names
    assert graph.has_drug("ASPIRIN")
    assert graph.has_drug("aspirin")
    assert graph.has_drug("  ASPIRIN  ")
    
    # Check interactions work with normalized names
    interactions_found = find_drug_interactions(graph, "aspirin")
    assert len(interactions_found) == 1

