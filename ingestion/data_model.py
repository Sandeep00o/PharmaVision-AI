"""
Canonical Data Model for Drug-Drug Interactions.

This module defines the standardized data structure that all layers of
PharmaVision AI will use. It ensures consistency and type safety across
the entire pipeline.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class InteractionType(str, Enum):
    """Types of drug-drug interactions."""
    
    PHARMACOKINETIC = "pharmacokinetic"  # PK: affects drug absorption/metabolism
    PHARMACODYNAMIC = "pharmacodynamic"   # PD: affects drug action/response
    PHARMACEUTICAL = "pharmaceutical"     # Physical/chemical incompatibility
    UNKNOWN = "unknown"
    OTHER = "other"


class Severity(str, Enum):
    """Severity levels for drug-drug interactions."""
    
    MAJOR = "major"           # Life-threatening or requires immediate medical attention
    MODERATE = "moderate"     # May cause significant clinical effects
    MINOR = "minor"           # Usually mild, manageable effects
    UNKNOWN = "unknown"       # Severity not specified
    CONTRAINDICATED = "contraindicated"  # Should not be used together


class DrugInteraction(BaseModel):
    """
    Canonical representation of a Drug-Drug Interaction.
    
    This is the single source of truth for DDI data in PharmaVision AI.
    All ingestion pipelines must transform raw data into this format.
    
    Attributes:
        drug1_name: Name of the first drug (normalized).
        drug2_name: Name of the second drug (normalized).
        interaction_type: Type of interaction (PK, PD, etc.).
        severity: Severity level of the interaction.
        mechanism: Description of how the interaction occurs.
        clinical_effect: Clinical consequences of the interaction.
        recommendation: Clinical recommendation for handling this interaction.
        evidence_level: Level of evidence (e.g., "strong", "moderate", "weak").
        source: Original source of this interaction record.
        source_id: Unique identifier in the source dataset.
    """
    
    drug1_name: str = Field(..., description="Name of the first drug")
    drug2_name: str = Field(..., description="Name of the second drug")
    
    interaction_type: InteractionType = Field(
        default=InteractionType.UNKNOWN,
        description="Type of drug-drug interaction"
    )
    
    severity: Severity = Field(
        default=Severity.UNKNOWN,
        description="Severity level of the interaction"
    )
    
    mechanism: Optional[str] = Field(
        default=None,
        description="Mechanism of interaction (how it occurs)"
    )
    
    clinical_effect: Optional[str] = Field(
        default=None,
        description="Clinical consequences of the interaction"
    )
    
    recommendation: Optional[str] = Field(
        default=None,
        description="Clinical recommendation for managing this interaction"
    )
    
    evidence_level: Optional[str] = Field(
        default=None,
        description="Level of evidence supporting this interaction"
    )
    
    source: Optional[str] = Field(
        default=None,
        description="Source dataset or database name"
    )
    
    source_id: Optional[str] = Field(
        default=None,
        description="Unique identifier in the source dataset"
    )
    
    @field_validator("drug1_name", "drug2_name")
    @classmethod
    def normalize_drug_names(cls, v: str) -> str:
        """Normalize drug names to uppercase, trimmed format."""
        if not v or not isinstance(v, str):
            raise ValueError("Drug name must be a non-empty string")
        return " ".join(v.upper().strip().split())
    
    @field_validator("drug1_name", "drug2_name", mode="before")
    @classmethod
    def ensure_drug_names_ordered(cls, v: str, info) -> str:
        """Ensure drug names are in canonical order (alphabetical) for consistency."""
        # This is a pre-validator, actual ordering happens in __init__
        return v
    
    def __init__(self, **data):
        """Ensure drug names are in canonical alphabetical order."""
        # Swap if needed to maintain canonical order
        if "drug1_name" in data and "drug2_name" in data:
            drug1 = data.get("drug1_name", "").upper().strip()
            drug2 = data.get("drug2_name", "").upper().strip()
            if drug1 and drug2 and drug1 > drug2:
                # Swap to maintain alphabetical order
                data["drug1_name"], data["drug2_name"] = drug2, drug1
        
        super().__init__(**data)
    
    def __hash__(self) -> int:
        """Make DrugInteraction hashable for use in sets/dicts."""
        return hash((self.drug1_name, self.drug2_name, self.interaction_type, self.severity))
    
    model_config = ConfigDict(frozen=True, use_enum_values=True)

