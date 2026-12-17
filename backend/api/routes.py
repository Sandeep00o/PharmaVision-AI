from fastapi import APIRouter, HTTPException, Request, Depends
import itertools
import logging
from backend.api.models import (
    DrugInteractionRequest, 
    AnalysisResponse, 
    InteractionResult,
    ClinicalQueryRequest, 
    ClinicalQueryResponse
)
from guardrails.integration import safe_explain_drug_interaction, safe_generate_ddi_explanation
from utils.helpers import normalize_drug_name

logger = logging.getLogger(__name__)
router = APIRouter()

def get_state(request: Request):
    return request.app.state

@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_interactions(payload: DrugInteractionRequest, request: Request):
    state = request.app.state
    
    if not hasattr(state, "graph") or not state.graph:
        raise HTTPException(status_code=503, detail="System not initialized")

    drugs_list = [d.strip() for d in payload.drugs if d.strip()]
    if len(drugs_list) < 2:
        raise HTTPException(status_code=400, detail="At least two drugs are required")

    pairs = list(itertools.combinations(drugs_list, 2))
    ranked_results = []

    # 1. Fast Graph Scan
    for d1, d2 in pairs:
        severity = "Unknown"
        interaction_type = "Potential"
        mechanism = None
        clinical_effect = None
        recommendation = None
        
        d1_san, d2_san = normalize_drug_name(d1), normalize_drug_name(d2)
        
        # Check graph
        if state.graph.graph.has_edge(d1_san, d2_san):
            edge = state.graph.graph.get_edge_data(d1_san, d2_san)
            severity = edge.get("severity", "Unknown")
            interaction_type = edge.get("interaction_type", "Unknown")
            mechanism = edge.get("mechanism") or None
            clinical_effect = edge.get("clinical_effect") or None
            recommendation = edge.get("recommendation") or None

        # Priority Score
        score = 0
        sev_upper = str(severity).upper()
        if sev_upper == "CONTRAINDICATED": score = 5
        elif sev_upper == "MAJOR": score = 4
        elif sev_upper == "MODERATE": score = 3
        elif sev_upper == "MINOR": score = 2
        
        ranked_results.append(InteractionResult(
            drug1=d1,
            drug2=d2,
            severity=str(severity),
            interaction_type=str(interaction_type),
            score=score,
            mechanism=mechanism,
            clinical_effect=clinical_effect,
            recommendation=recommendation,
        ))

    # Sort by risk
    ranked_results.sort(key=lambda x: x.score, reverse=True)

    if not ranked_results:
        return AnalysisResponse(message="No interactions found")

    primary = ranked_results[0]
    
    # AI Explanation for top result
    if hasattr(state, "llm_reasoner") and state.llm_reasoner:
        try:
            symptoms_text = payload.symptoms.strip() if payload.symptoms and payload.symptoms.strip() else "None reported"
            explanation_obj = safe_explain_drug_interaction(
                primary.drug1, 
                primary.drug2,
                state.vector_store,
                state.llm_reasoner,
                graph=state.graph,
                symptoms=symptoms_text,
                guardrails=state.guardrails
            )
            
            if explanation_obj:
                primary.explanation = explanation_obj.explanation_text
                primary.recommendation = explanation_obj.recommendation
                primary.clinical_effect = explanation_obj.clinical_effect
                primary.estimated_duration = explanation_obj.estimated_duration
        except Exception:
            logger.exception("Error generating AI explanation for %s + %s", primary.drug1, primary.drug2)

    return AnalysisResponse(
        primary_alert=primary,
        other_interactions=ranked_results[1:]
    )

@router.post("/ask", response_model=ClinicalQueryResponse)
async def ask_question(payload: ClinicalQueryRequest, request: Request):
    state = request.app.state
    
    if not hasattr(state, "llm_reasoner") or not state.llm_reasoner:
         raise HTTPException(status_code=503, detail="LLM service not available")

    try:
        res = safe_generate_ddi_explanation(
            payload.query,
            state.vector_store,
            state.llm_reasoner,
            state.guardrails
        )
        
        sources = []
        if res.source_trace and "sources" in res.source_trace:
             sources = res.source_trace["sources"]

        return ClinicalQueryResponse(
            answer=res.explanation_text,
            sources=sources
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
