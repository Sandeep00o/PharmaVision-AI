"""
Data loading module for Drug-Drug Interaction datasets.

This module handles ingestion of DDI datasets from various formats
(CSV, TSV) and transforms them into the canonical DrugInteraction model.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from ingestion.data_model import DrugInteraction, InteractionType, Severity
from utils.helpers import get_project_root, normalize_drug_name

logger = logging.getLogger(__name__)


class DatasetSchema:
    """
    Schema mapping for different DDI dataset formats.
    
    This class defines column mappings for various DDI datasets.
    Each mapping specifies how raw dataset columns map to our canonical model.
    """
    
    # Common column name variations
    DRUG1_COLUMNS = ["drug1", "drug1_name", "drug_1", "drug_a", "drugname1", "drugname_1"]
    DRUG2_COLUMNS = ["drug2", "drug2_name", "drug_2", "drug_b", "drugname2", "drugname_2"]
    INTERACTION_TYPE_COLUMNS = ["interaction_type", "type", "interaction", "ddi_type"]
    SEVERITY_COLUMNS = ["severity", "severity_level", "level", "risk_level"]
    MECHANISM_COLUMNS = ["mechanism", "mechanism_description", "how", "mode"]
    CLINICAL_EFFECT_COLUMNS = ["clinical_effect", "effect", "outcome", "clinical_outcome"]
    RECOMMENDATION_COLUMNS = ["recommendation", "advice", "suggestion", "management"]
    
    @classmethod
    def find_column(cls, df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        """
        Find the first matching column in a DataFrame.
        
        Args:
            df: DataFrame to search.
            candidates: List of possible column names.
            
        Returns:
            First matching column name, or None if not found.
        """
        for col in candidates:
            if col in df.columns:
                return col
        return None


def map_severity(raw_severity: str) -> Severity:
    """
    Map raw severity strings to canonical Severity enum.
    
    Handles various severity representations from different datasets.
    
    Args:
        raw_severity: Raw severity string from dataset.
        
    Returns:
        Mapped Severity enum value.
    """
    if not raw_severity or pd.isna(raw_severity):
        return Severity.UNKNOWN
    
    severity_lower = str(raw_severity).lower().strip()
    
    # Map common variations
    severity_mapping = {
        "major": Severity.MAJOR,
        "severe": Severity.MAJOR,
        "serious": Severity.MAJOR,
        "critical": Severity.MAJOR,
        "high": Severity.MAJOR,
        "moderate": Severity.MODERATE,
        "medium": Severity.MODERATE,
        "minor": Severity.MINOR,
        "low": Severity.MINOR,
        "mild": Severity.MINOR,
        "contraindicated": Severity.CONTRAINDICATED,
        "contraindication": Severity.CONTRAINDICATED,
        "unknown": Severity.UNKNOWN,
        "n/a": Severity.UNKNOWN,
        "": Severity.UNKNOWN,
    }
    
    return severity_mapping.get(severity_lower, Severity.UNKNOWN)


def map_interaction_type(raw_type: str) -> InteractionType:
    """
    Map raw interaction type strings to canonical InteractionType enum.
    
    Args:
        raw_type: Raw interaction type string from dataset.
        
    Returns:
        Mapped InteractionType enum value.
    """
    if not raw_type or pd.isna(raw_type):
        return InteractionType.UNKNOWN
    
    type_lower = str(raw_type).lower().strip()
    
    # Map common variations
    type_mapping = {
        "pharmacokinetic": InteractionType.PHARMACOKINETIC,
        "pk": InteractionType.PHARMACOKINETIC,
        "pharmacodynamic": InteractionType.PHARMACODYNAMIC,
        "pd": InteractionType.PHARMACODYNAMIC,
        "pharmaceutical": InteractionType.PHARMACEUTICAL,
        "physical": InteractionType.PHARMACEUTICAL,
        "unknown": InteractionType.UNKNOWN,
        "other": InteractionType.OTHER,
    }
    
    # Check for keywords if direct match fails
    if type_lower in type_mapping:
        return type_mapping[type_lower]
        
    # Keyword based mapping
    if any(x in type_lower for x in ["serum concentration", "metabolism", "absorption", "excretion", "clearance", "level"]):
        return InteractionType.PHARMACOKINETIC
    
    if any(x in type_lower for x in ["risk", "severity", "efficacy", "activity", "activities", "effect", "response", "qtc"]):
        return InteractionType.PHARMACODYNAMIC
        
    return InteractionType.UNKNOWN


def load_ddi_dataset(
    file_path: Path,
    source_name: Optional[str] = None,
    delimiter: Optional[str] = None,
    encoding: str = "utf-8",
) -> List[DrugInteraction]:
    """
    Load a DDI dataset from a file and convert to canonical DrugInteraction format.
    
    This function handles CSV/TSV files and automatically detects column mappings.
    
    Args:
        file_path: Path to the dataset file (CSV or TSV).
        source_name: Name of the source dataset (e.g., "DDInter", "DrugBank").
        delimiter: File delimiter (auto-detected if None).
        encoding: File encoding (default: utf-8).
        
    Returns:
        List of DrugInteraction objects in canonical format.
        
    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If required columns (drug1, drug2) are missing.
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    # Auto-detect delimiter if not provided
    if delimiter is None:
        if file_path.suffix.lower() == ".tsv":
            delimiter = "\t"
        else:
            delimiter = ","
    
    logger.info(f"Loading dataset from: {file_path}")
    
    try:
        # Read the dataset
        df = pd.read_csv(file_path, delimiter=delimiter, encoding=encoding, low_memory=False)
        
        logger.info(f"Loaded {len(df)} rows from dataset")
        logger.info(f"Columns: {list(df.columns)}")
        
    except Exception as e:
        raise ValueError(f"Failed to read dataset file: {e}")
    
    # Find required columns
    drug1_col = DatasetSchema.find_column(df, DatasetSchema.DRUG1_COLUMNS)
    drug2_col = DatasetSchema.find_column(df, DatasetSchema.DRUG2_COLUMNS)
    
    if drug1_col is None or drug2_col is None:
        raise ValueError(
            f"Required columns (drug1, drug2) not found. "
            f"Available columns: {list(df.columns)}"
        )
    
    # Find optional columns
    type_col = DatasetSchema.find_column(df, DatasetSchema.INTERACTION_TYPE_COLUMNS)
    severity_col = DatasetSchema.find_column(df, DatasetSchema.SEVERITY_COLUMNS)
    mechanism_col = DatasetSchema.find_column(df, DatasetSchema.MECHANISM_COLUMNS)
    effect_col = DatasetSchema.find_column(df, DatasetSchema.CLINICAL_EFFECT_COLUMNS)
    recommendation_col = DatasetSchema.find_column(df, DatasetSchema.RECOMMENDATION_COLUMNS)
    
    logger.info(f"Mapped columns - drug1: {drug1_col}, drug2: {drug2_col}")
    if type_col:
        logger.info(f"  interaction_type: {type_col}")
    if severity_col:
        logger.info(f"  severity: {severity_col}")
    if mechanism_col:
        logger.info(f"  mechanism: {mechanism_col}")
    
    # Convert to canonical format
    interactions: List[DrugInteraction] = []
    
    for idx, row in df.iterrows():
        try:
            # Extract required fields
            drug1 = normalize_drug_name(str(row[drug1_col]))
            drug2 = normalize_drug_name(str(row[drug2_col]))
            
            # Skip if either drug name is missing or invalid
            if not drug1 or not drug2 or drug1 == drug2:
                continue
            
            # Extract optional fields
            interaction_type = InteractionType.UNKNOWN
            if type_col:
                interaction_type = map_interaction_type(row.get(type_col))
            
            severity = Severity.UNKNOWN
            if severity_col:
                severity = map_severity(row.get(severity_col))
            
            mechanism = None
            if mechanism_col:
                mechanism_val = row.get(mechanism_col)
                if mechanism_val and pd.notna(mechanism_val):
                    mechanism = str(mechanism_val).strip()
            elif type_col and not mechanism:
                 # Fallback: Use interaction type description as mechanism if explicit mechanism is missing
                 # This captures "risk or severity of bleeding" from mendeley_ddi.csv
                 mech_val = row.get(type_col)
                 if mech_val and pd.notna(mech_val):
                     mechanism = str(mech_val).strip()
            
            clinical_effect = None
            if effect_col:
                effect_val = row.get(effect_col)
                if effect_val and pd.notna(effect_val):
                    clinical_effect = str(effect_val).strip()
            
            recommendation = None
            if recommendation_col:
                rec_val = row.get(recommendation_col)
                if rec_val and pd.notna(rec_val):
                    recommendation = str(rec_val).strip()
            
            # Create DrugInteraction object
            interaction = DrugInteraction(
                drug1_name=drug1,
                drug2_name=drug2,
                interaction_type=interaction_type,
                severity=severity,
                mechanism=mechanism,
                clinical_effect=clinical_effect,
                recommendation=recommendation,
                source=source_name or file_path.stem,
                source_id=str(idx) if idx is not None else None,
            )
            
            interactions.append(interaction)
            
        except Exception as e:
            logger.warning(f"Failed to process row {idx}: {e}")
            continue
    
    logger.info(f"Successfully converted {len(interactions)} interactions to canonical format")
    
    return interactions


def save_cleaned_dataset(
    interactions: List[DrugInteraction],
    output_path: Path,
) -> None:
    """
    Save cleaned interactions to a CSV file.
    
    Args:
        interactions: List of DrugInteraction objects.
        output_path: Path where to save the cleaned dataset.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to DataFrame
    data = []
    for interaction in interactions:
        data.append({
            "drug1_name": interaction.drug1_name,
            "drug2_name": interaction.drug2_name,
            "interaction_type": str(interaction.interaction_type),
            "severity": str(interaction.severity),
            "mechanism": interaction.mechanism or "",
            "clinical_effect": interaction.clinical_effect or "",
            "recommendation": interaction.recommendation or "",
            "evidence_level": interaction.evidence_level or "",
            "source": interaction.source or "",
            "source_id": interaction.source_id or "",
        })
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False, encoding="utf-8")
    
    logger.info(f"Saved {len(interactions)} cleaned interactions to: {output_path}")

