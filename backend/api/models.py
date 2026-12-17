from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class DrugInteractionRequest(BaseModel):
    drugs: List[str] = Field(..., min_length=2, description="List of drug names to check")
    symptoms: Optional[str] = Field(None, description="Patient's current symptoms")
    
class InteractionResult(BaseModel):
    drug1: str
    drug2: str
    severity: str
    interaction_type: str
    score: int
    mechanism: Optional[str] = None
    recommendation: Optional[str] = None
    clinical_effect: Optional[str] = None
    explanation: Optional[str] = None
    estimated_duration: Optional[str] = None
    
class AnalysisResponse(BaseModel):
    primary_alert: Optional[InteractionResult] = None
    other_interactions: List[InteractionResult] = []
    status: str = "success"
    message: Optional[str] = None

class ClinicalQueryRequest(BaseModel):
    query: str = Field(..., description="Clinical question")

class ClinicalQueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]] = []
