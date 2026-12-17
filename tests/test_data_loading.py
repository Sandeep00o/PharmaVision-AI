"""Tests for data loading functionality."""

import pytest
from pathlib import Path

from ingestion.data_model import DrugInteraction, InteractionType, Severity
from ingestion.load_data import load_ddi_dataset


def create_sample_dataset(tmp_path: Path) -> Path:
    """
    Create a sample DDI dataset for testing.
    
    Args:
        tmp_path: Temporary directory path.
        
    Returns:
        Path to the created sample dataset file.
    """
    sample_data = """drug1,drug2,interaction_type,severity,mechanism,clinical_effect,recommendation
WARFARIN,ASPIRIN,pharmacodynamic,major,Increased bleeding risk,Increased risk of hemorrhage,Avoid concurrent use or monitor closely
SIMVASTATIN,CLARITHROMYCIN,pharmacokinetic,major,CYP3A4 inhibition,Increased statin levels and risk of myopathy,Reduce statin dose or avoid combination
METFORMIN,ALCOHOL,pharmacodynamic,moderate,Increased risk of lactic acidosis,Risk of lactic acidosis,Avoid excessive alcohol consumption
"""
    file_path = tmp_path / "sample_ddi_dataset.csv"
    file_path.write_text(sample_data)
    return file_path


def test_load_sample_dataset(tmp_path):
    """Test loading a sample DDI dataset."""
    # Create sample dataset
    sample_file = create_sample_dataset(tmp_path)
    
    # Load dataset
    interactions = load_ddi_dataset(sample_file, source_name="test_dataset")
    
    # Verify results
    assert len(interactions) == 3
    
    # Check first interaction (WARFARIN + ASPIRIN)
    first = interactions[0]
    assert first.drug1_name == "ASPIRIN"  # Alphabetically ordered
    assert first.drug2_name == "WARFARIN"
    assert first.interaction_type == InteractionType.PHARMACODYNAMIC
    assert first.severity == Severity.MAJOR
    assert "bleeding" in first.mechanism.lower()
    
    # Check drug name ordering
    for interaction in interactions:
        assert interaction.drug1_name < interaction.drug2_name


def test_drug_name_normalization():
    """Test that drug names are normalized correctly."""
    interaction = DrugInteraction(
        drug1_name="  aspirin  ",
        drug2_name="warfarin",
        source="test"
    )
    
    assert interaction.drug1_name == "ASPIRIN"
    assert interaction.drug2_name == "WARFARIN"


def test_severity_mapping():
    """Test severity mapping from various formats."""
    from ingestion.load_data import map_severity
    
    assert map_severity("major") == Severity.MAJOR
    assert map_severity("severe") == Severity.MAJOR
    assert map_severity("moderate") == Severity.MODERATE
    assert map_severity("minor") == Severity.MINOR
    assert map_severity("unknown") == Severity.UNKNOWN
    assert map_severity("") == Severity.UNKNOWN
    assert map_severity(None) == Severity.UNKNOWN


def test_interaction_type_mapping():
    """Test interaction type mapping."""
    from ingestion.load_data import map_interaction_type
    
    assert map_interaction_type("pharmacokinetic") == InteractionType.PHARMACOKINETIC
    assert map_interaction_type("pk") == InteractionType.PHARMACOKINETIC
    assert map_interaction_type("pharmacodynamic") == InteractionType.PHARMACODYNAMIC
    assert map_interaction_type("pd") == InteractionType.PHARMACODYNAMIC
    assert map_interaction_type("unknown") == InteractionType.UNKNOWN

